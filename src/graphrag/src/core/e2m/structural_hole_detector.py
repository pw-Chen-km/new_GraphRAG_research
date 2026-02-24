"""
Structural Hole Detector.
Identifies nodes that are semantically similar but topologically distant.
"""

import numpy as np
import asyncio
from typing import Dict, List, Any, Tuple, Optional
from src.core.common.logger import logger
from src.core.graph.storage import NetworkXStorage
from src.core.retrieval.vector_store import SimpleVectorStore

class StructuralHoleDetector:
    def __init__(self, graph_storage: Any):
        """
        Args:
            graph_storage: Storage interface (e.g. NetworkXStorage) to fetch node details.
        """
        self.graph_storage = graph_storage
        self.node_depths = {}
        self.node_parents = {}
        self.max_height = 0

    async def detect(
        self, 
        mrse_tree: Dict[str, str], 
        node_heights: Dict[str, int],
        node_embeddings: Dict[str, List[float]], 
        target_nodes: Optional[List[str]] = None,
        sim_threshold: Optional[float] = None, 
        tree_dist_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect structural holes.
        """
        # 1. Build Index
        self._build_tree_index(mrse_tree, node_heights)
        
        # 2. Adaptive Thresholds
        if sim_threshold is None:
            # Heuristic: 85th percentile of similarities or just 0.85
            sim_threshold = 0.85
            
        if tree_dist_threshold is None:
            # Heuristic: 50% of max height, at least 1
            tree_dist_threshold = max(1.0, self.max_height * 0.5)
            logger.info(f"Using adaptive tree_dist_threshold: {tree_dist_threshold}")

        # 3. Setup Vector Search
        vector_store = SimpleVectorStore()
        vectors = []
        metadata = []
        valid_nodes = []
        
        for nid, vec in node_embeddings.items():
            vectors.append(vec)
            metadata.append({"id": nid})
            valid_nodes.append(nid)
            
        if not vectors:
            logger.warning("No embeddings provided for diagnosis.")
            return []
            
        vector_store.add_documents(vectors, metadata)
        
        targets = target_nodes if target_nodes else valid_nodes
        holes = []
        
        logger.info(f"Scanning {len(targets)} nodes for structural holes...")
        
        for u in targets:
            if u not in node_embeddings: continue
            
            u_vec = node_embeddings[u]
            results = vector_store.similarity_search(u_vec, k=20)
            
            # 3.1 Adaptive Threshold Calculation
            # Get all scores for distribution analysis
            scores = [s for _, s in results]
            if not scores: continue
            
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            
            # Logic from SSEC: sim > mean + 1.0 * std
            # But keep a sanity floor (e.g. 0.60) to avoid low-quality matches
            dynamic_threshold = max(0.60, mean_score + 1.0 * std_score)
            
            # If user provided a manual threshold, use max of both? Or override?
            # User asked to "match SSEC adaptive", so we prioritize dynamic unless manual is very high.
            # Here we use the dynamic one if sim_threshold was None originally (handled by logic below)
            
            effective_threshold = dynamic_threshold
            if sim_threshold is not None and sim_threshold > 0.9: 
                    # If user explicitly set a very high manual threshold, respect it
                    effective_threshold = max(effective_threshold, sim_threshold)

            # logger.debug(f"Node {u}: Mean={mean_score:.3f}, Std={std_score:.3f}, Threshold={effective_threshold:.3f}")

            for meta, score in results:
                    v = meta["id"]
                    if u == v: continue
                    
                    # Apply Adaptive Threshold
                    if score < effective_threshold: continue
                    
                    if u not in self.node_parents or v not in self.node_parents:
                        continue
    
                    # Topological estrangement = Height of LCA
                    dist = self._get_lca_height(u, v)
                    
                    if dist > tree_dist_threshold:
                        # Found a Hole!
                        if u > v: continue 
                        
                        hole_record = await self._hydrate_hole(u, v, score, dist)
                        # Add stats to diagnosis
                        hole_record["diagnosis"]["threshold_stats"] = {
                            "mean": mean_score,
                            "std": std_score,
                            "threshold": effective_threshold
                        }
                        holes.append(hole_record)
        
        # 3. Ranking
        # Higher similarity and higher tree distance (estrangement) mean more significant hole
        holes.sort(key=lambda x: x["diagnosis"]["semantic_similarity"] * x["diagnosis"]["tree_distance"], reverse=True)
        
        return holes

    def _build_tree_index(self, tree: Dict[str, str], heights: Dict[str, int]):
        """
        Pre-compute depths and parents.
        """
        self.node_parents = tree
        self.node_heights = heights
        self.node_depths = {}
        self.max_height = max(heights.values()) if heights else 0
        
        computed = set()
        for node in tree:
            if node in computed: continue
            path = []
            curr = node
            path_visited = set()
            while curr is not None and curr not in computed:
                if curr in path_visited:
                    logger.warning(f"Cycle detected in MrSE tree at node {curr}. Breaking.")
                    break
                path_visited.add(curr)
                path.append(curr)
                curr = self.node_parents.get(curr)
            
            if curr is None or curr in path_visited:
                base_depth = -1
            else:
                base_depth = self.node_depths[curr]
                
            for i, p_node in enumerate(reversed(path)):
                d = base_depth + 1 + i
                self.node_depths[p_node] = d
                computed.add(p_node)

    def _get_lca_height(self, u: str, v: str) -> int:
        """
        Find height of Lowest Common Ancestor.
        """
        d_u = self.node_depths.get(u, 0)
        d_v = self.node_depths.get(v, 0)
        
        curr_u, curr_v = u, v
        
        # Align depths
        while d_u > d_v:
            curr_u = self.node_parents.get(curr_u)
            d_u -= 1
        while d_v > d_u:
            curr_v = self.node_parents.get(curr_v)
            d_v -= 1
            
        # Move up together
        while curr_u != curr_v:
            curr_u = self.node_parents.get(curr_u)
            curr_v = self.node_parents.get(curr_v)
            if curr_u is None or curr_v is None: 
                return self.max_height + 1 # Disconnected
                
        # LCA is curr_u (== curr_v)
        lca = curr_u
        return self.node_heights.get(lca, 0)

    async def _hydrate_hole(self, u: str, v: str, score: float, dist: int) -> Dict[str, Any]:
        """Fetch details for the report."""
        # Support multiple graph/storage interfaces:
        # - If graph_storage exposes an async/sync `get_node` method, call it.
        # - If graph_storage is a networkx.Graph (or mapping), access .nodes[u].
        u_data = {}
        v_data = {}

        if hasattr(self.graph_storage, 'get_node'):
            try:
                res = self.graph_storage.get_node(u)
                if asyncio.iscoroutine(res):
                    u_data = await res or {}
                else:
                    u_data = res or {}
            except Exception:
                u_data = {}

            try:
                res = self.graph_storage.get_node(v)
                if asyncio.iscoroutine(res):
                    v_data = await res or {}
                else:
                    v_data = res or {}
            except Exception:
                v_data = {}
        else:
            # Fallback for plain networkx.Graph or dict-like storage
            try:
                if hasattr(self.graph_storage, 'nodes'):
                    node = self.graph_storage.nodes.get(u) if u in self.graph_storage.nodes else None
                    u_data = dict(node) if node is not None else {}
                    node = self.graph_storage.nodes.get(v) if v in self.graph_storage.nodes else None
                    v_data = dict(node) if node is not None else {}
                else:
                    # treat as mapping
                    u_data = dict(self.graph_storage.get(u, {})) if hasattr(self.graph_storage, 'get') else {}
                    v_data = dict(self.graph_storage.get(v, {})) if hasattr(self.graph_storage, 'get') else {}
            except Exception:
                u_data = {}
                v_data = {}
        
        def get_sources(data):
            s_ids = data.get("source_ids", [])
            if not s_ids and "source_id" in data:
                s_ids = [data["source_id"]]
            return s_ids

        return {
            "node_a": {
                "id": u,
                "name": u_data.get("entity_name", u),
                "type": u_data.get("entity_type", "unknown"),
                "description": u_data.get("description", ""),
                "source_ids": get_sources(u_data)
            },
            "node_b": {
                "id": v,
                "name": v_data.get("entity_name", v),
                "type": v_data.get("entity_type", "unknown"),
                "description": v_data.get("description", ""),
                "source_ids": get_sources(v_data)
            },
            "diagnosis": {
                "semantic_similarity": float(score),
                "tree_distance": int(dist),
                "max_tree_height": int(self.max_height),
                "reason": f"Semantic similarity {score:.2f} but separated in tree (LCA height {dist})."
            },
            "type": "structural_hole"
        }
