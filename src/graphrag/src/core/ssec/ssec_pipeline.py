import asyncio
import networkx as nx
import numpy as np
import os
from typing import List, Dict, Set, Tuple, Any, Optional
from dataclasses import dataclass
import logging
from tqdm import tqdm

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except ImportError:
    # Fallback or error handling if dependencies are missing during initial setup checks
    faiss = None
    SentenceTransformer = None

from src.config.ssec_config import ssec_config
from src.core.common.logger import logger

@dataclass
class SSECNode:
    """Internal wrapper for optimization."""
    id: str
    name: str
    description: str
    name_emb: Optional[np.ndarray] = None
    desc_emb: Optional[np.ndarray] = None
    neighbors: Set[str] = None # Set of "relation:neighbor_id"

class SSECPipeline:
    def __init__(self, llm_client=None):
        """
        Initialize SSEC Pipeline.
        Args:
            llm_client: Client for making LLM calls (GeminiLLM).
        """
        self.config = ssec_config
        self.llm = llm_client
        
        if SentenceTransformer is None:
            logger.warning("sentence-transformers not installed. SSEC will fail.")
        else:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading SSEC embedding model: {self.config.embedding_model_name} on {device}")
            self.model = SentenceTransformer(self.config.embedding_model_name, device=device)
            
        self.dimension = 384 # all-MiniLM-L6-v2 dimension
        
        # Reporting
        self.report = {
            "summary": {},
            "decisions": [],
            "merges": [] # Tracks final canonicalization mappings
        }
        
        # Adaptive Thresholds (stateful per run)
        self.dyn_thresholds = {
            "merge": 0.85,
            "llm": 0.60
        }

    async def run(self, graph: nx.Graph) -> nx.Graph:
        """
        Main entry point for SSEC.
        1. Preprocess & Embed
        2. Coarse Grouping (FAISS)
        3. Structural Check (Jaccard)
        4. Decision Cascade & LLM
        5. Canonicalization
        """
        logger.info(f"Starting SSEC on graph with {graph.number_of_nodes()} nodes.")
        
        # Capture Baseline
        self.report["summary"]["nodes_before"] = graph.number_of_nodes()
        self.report["summary"]["edges_before"] = graph.number_of_edges()
        self.report["decisions"] = [] 
        self.report["merges"] = []
        
        # 0. Preprocess: Wrap nodes
        nodes = self._wrap_nodes(graph)
        if not nodes:
            return graph, nodes
            
        # 1. Embeddings
        self._generate_embeddings(nodes)
        
        # 2. Coarse Grouping
        candidates = self._coarse_grouping(nodes)
        logger.info(f"Found {len(candidates)} candidate pairs for analysis.")
        
        # 2.5 Calculate Adaptive Thresholds
        self._calculate_adaptive_thresholds(candidates)
        
        # 3. & 4. Evaluate Candidates
        merge_pairs = []
        # Use the LLM's max_concurrent if available, otherwise fallback to config or default 1
        max_concurrent = 1
        if self.llm and hasattr(self.llm, 'config'):
            max_concurrent = getattr(self.llm.config, 'max_concurrent', 1)
        
        sem = asyncio.Semaphore(max_concurrent)

        completed_count = 0

        async def eval_candidate(id_a, id_b, name_sim, desc_sim):
            nonlocal completed_count
            async with sem:
                # 3. Structural Check
                node_a = nodes[id_a]
                node_b = nodes[id_b]
                
                # Log progress
                if os.path.exists("debug_progress.txt"):
                    from datetime import datetime
                    with open("debug_progress.txt", "a") as logf:
                        logf.write(f"    [SSEC] [{datetime.now().strftime('%H:%M:%S')}] Analyzing pair: {node_a.name} <-> {node_b.name}\n")
                struct_sim = self._compute_structural_score(node_a, node_b)
                
                # 4. Decision Cascade
                decision, reason, llm_info = await self._decide_merge(node_a, node_b, name_sim, desc_sim, struct_sim)
                
                return {
                    "node_a": {"id": id_a, "name": node_a.name},
                    "node_b": {"id": id_b, "name": node_b.name},
                    "similarities": {
                        "name": round(float(name_sim), 4),
                        "desc": round(float(desc_sim), 4),
                        "struct": round(float(struct_sim), 4)
                    },
                    "decision": decision,
                    "reason": reason,
                    "llm_info": llm_info
                }
                
                completed_count += 1
                if completed_count % 10 == 0 or completed_count == len(candidates):
                     logger.info(f"SSEC Progress: {completed_count}/{len(candidates)} pairs analyzed.")
                     if os.path.exists("debug_progress.txt"):
                        with open("debug_progress.txt", "a") as logf:
                            logf.write(f"  [SSEC] Progress: {completed_count}/{len(candidates)} pairs analyzed.\n")
                
                return res_payload

        tasks = [eval_candidate(id_a, id_b, n_sim, d_sim) for id_a, id_b, n_sim, d_sim in candidates]
        results = await asyncio.gather(*tasks)
        
        for res in results:
            self.report["decisions"].append(res)
            if res["decision"] == "MERGE":
                merge_pairs.append((res["node_a"]["id"], res["node_b"]["id"]))
            
        # 5. Canonicalization
        if merge_pairs:
            logger.info(f"Executing merge for {len(merge_pairs)} pairs.")
            self._canonicalize(graph, merge_pairs)
        else:
            logger.info("No merges required.")
            
        # Capture Final Stats
        self.report["summary"]["nodes_after"] = graph.number_of_nodes()
        self.report["summary"]["edges_after"] = graph.number_of_edges()
        self.report["summary"]["merge_count"] = len(self.report["merges"])
        self.report["summary"]["llm_call_count"] = sum(1 for d in self.report["decisions"] if d["llm_info"] is not None)
            
        return graph, nodes

    def _wrap_nodes(self, graph: nx.Graph) -> Dict[str, SSECNode]:
        wrapped = {}
        for node_id, data in graph.nodes(data=True):
            if not isinstance(data, dict):
                logger.warning(f"Node {node_id} has invalid data type: {type(data)}. Using empty dict.")
                data = {}
            # Extract basic info
            name = data.get("entity_name", node_id) # Fallback to ID if no name
            desc = data.get("description", "")
            
            # Build neighbor signature
            neighbors = set()
            for n_id in graph.neighbors(node_id):
                edge_data = graph.get_edge_data(node_id, n_id)
                if not isinstance(edge_data, dict):
                    edge_data = {}
                relation = edge_data.get("relation_name", "related")
                neighbors.add(f"{relation}:{n_id}")
            
            wrapped[node_id] = SSECNode(
                id=node_id,
                name=name,
                description=desc,
                neighbors=neighbors
            )
        return wrapped

    def _generate_embeddings(self, nodes: Dict[str, SSECNode]):
        """Batch generation of embeddings."""
        import os
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        node_list = list(nodes.values())
        names = [n.name for n in node_list]
        descs = [n.description if n.description else " " for n in node_list] # Handle refresh emptiness
        
        logger.info("Encoding names...")
        name_embs = self.model.encode(names, convert_to_numpy=True, batch_size=4, show_progress_bar=True)
        
        logger.info("Encoding descriptions...")
        desc_embs = self.model.encode(descs, convert_to_numpy=True, batch_size=4, show_progress_bar=True)
        
        for i, node in enumerate(node_list):
            node.name_emb = name_embs[i]
            node.desc_emb = desc_embs[i]

    def _coarse_grouping(self, nodes: Dict[str, SSECNode]) -> List[Tuple[str, str, float, float]]:
        """
        Dual-channel retrieval using FAISS.
        Returns unique pairs (id_a, id_b, name_sim, desc_sim).
        """
        node_ids = list(nodes.keys())
        name_matrix = np.vstack([nodes[nid].name_emb for nid in node_ids]).astype('float32')
        desc_matrix = np.vstack([nodes[nid].desc_emb for nid in node_ids]).astype('float32')
        
        # Normalize for Cosine Similarity (FAISS uses L2 by default, or Inner Product for normalized)
        faiss.normalize_L2(name_matrix)
        faiss.normalize_L2(desc_matrix)
        
        index_name = faiss.IndexFlatIP(self.dimension)
        index_desc = faiss.IndexFlatIP(self.dimension)
        
        # Move to GPU if requested and available
        # Note: For small N (like SSEC), CPU is often faster than host-device transfer.
        # But we enable it for heavy runs.
        try:
            res = faiss.StandardGpuResources()
            index_name = faiss.index_cpu_to_gpu(res, 0, index_name)
            index_desc = faiss.index_cpu_to_gpu(res, 0, index_desc)
            logger.info("FAISS indices moved to GPU.")
        except Exception as e:
            logger.debug(f"FAISS GPU failed or not available, using CPU: {e}")

        index_name.add(name_matrix)
        index_desc.add(desc_matrix)
        
        k = self.config.top_k_candidates
        
        # Search
        # We search for every node's nearest neighbors.
        # This is O(N*K) roughly.
        D_name, I_name = index_name.search(name_matrix, k)
        D_desc, I_desc = index_desc.search(desc_matrix, k)
        
        candidates = {} # Key: tuple(sorted(id_a, id_b)), Value: (name_sim, desc_sim)
        
        alpha = self.config.alpha
        
        # Process Name Channel
        for i in range(len(node_ids)):
            src_id = node_ids[i]
            for j in range(k):
                tgt_idx = I_name[i][j]
                if tgt_idx == -1 or tgt_idx == i: continue # Skip self or invalid
                
                tgt_id = node_ids[tgt_idx]
                sim = float(D_name[i][j])
                
                # Check hybrid threshold implicitly? No, just gather for now.
                # Use a combined storage
                pair = tuple(sorted((src_id, tgt_id)))
                if pair not in candidates:
                    # We need both similarities.
                    # We have name_sim. Desc sim might be unknown yet.
                    # Let's compute exact pair logic later or lookup?
                    # Since we have all vectors, we can compute the missing one cheaply.
                    candidates[pair] = {"name": sim, "desc": None}
                else:
                    candidates[pair]["name"] = max(candidates[pair]["name"] or 0, sim)

        # Process Description Channel
        for i in range(len(node_ids)):
            src_id = node_ids[i]
            for j in range(k):
                tgt_idx = I_desc[i][j]
                if tgt_idx == -1 or tgt_idx == i: continue
                
                tgt_id = node_ids[tgt_idx]
                sim = float(D_desc[i][j])
                
                pair = tuple(sorted((src_id, tgt_id)))
                if pair not in candidates:
                    candidates[pair] = {"name": None, "desc": sim}
                else:
                    candidates[pair]["desc"] = max(candidates[pair].get("desc") or 0, sim)
                    
        # Finalize list
        results = []
        for pair, scores in candidates.items():
            id_a, id_b = pair
            
            # Fill missing scores by exact computation if one triggered
            v_name_a = nodes[id_a].name_emb
            v_name_b = nodes[id_b].name_emb
            v_desc_a = nodes[id_a].desc_emb
            v_desc_b = nodes[id_b].desc_emb
            
            if scores["name"] is None:
                # Compute Cosine
                scores["name"] = float(np.dot(v_name_a, v_name_b) / (np.linalg.norm(v_name_a) * np.linalg.norm(v_name_b) + 1e-9))
                
            if scores["desc"] is None:
                scores["desc"] = float(np.dot(v_desc_a, v_desc_b) / (np.linalg.norm(v_desc_a) * np.linalg.norm(v_desc_b) + 1e-9))
            
            # Optimization: If both are very low, drop.
            if scores["name"] < 0.3 and scores["desc"] < 0.6: # Heuristic prune
                continue
                
            results.append((id_a, id_b, scores["name"], scores["desc"]))
            
        return results

    def _calculate_adaptive_thresholds(self, candidates: List[Tuple[str, str, float, float]]):
        """Calculates dynamic thresholds based on the distribution of candidate scores."""
        if not candidates:
            return

        name_scores = [c[2] for c in candidates]
        desc_scores = [c[3] for c in candidates if c[3] is not None] # Desc score might be None theoretically but usually filled
        
        mu_n = np.mean(name_scores)
        sigma_n = np.std(name_scores)
        
        mu_d = np.mean(desc_scores)
        sigma_d = np.std(desc_scores)
        
        cfg = self.config
        
        # Name Threshold (Entry Ticket)
        self.dyn_thresholds["name_high"] = max(cfg.base_merge_threshold, mu_n + cfg.dynamic_merge_k * sigma_n)
        
        # Description Thresholds
        self.dyn_thresholds["desc_high"] = max(cfg.green_zone_desc_threshold if hasattr(cfg, 'green_zone_desc_threshold') else 0.8, mu_d + cfg.dynamic_desc_k * sigma_d)
        
        # For Lower Bound, we don't necessarily enforce a base floor like 0.40 because user wants "mu - 1sigma".
        # But let's keep a sane floor of 0.1 to avoid negatives.
        self.dyn_thresholds["desc_low"] = max(0.1, mu_d - cfg.dynamic_desc_k * sigma_d)
        
        logger.info(f"Dual-Adaptive SSEC Thresholds -> Name High: {self.dyn_thresholds['name_high']:.3f} (Mean: {mu_n:.3f}), Desc High: {self.dyn_thresholds['desc_high']:.3f}, Desc Low: {self.dyn_thresholds['desc_low']:.3f} (Mean: {mu_d:.3f})")
        
        # Store in report for audit
        self.report["summary"]["adaptive_thresholds"] = self.dyn_thresholds.copy()

    def _compute_structural_score(self, node_a: SSECNode, node_b: SSECNode) -> float:
        set_a = node_a.neighbors
        set_b = node_b.neighbors
        
        if not set_a or not set_b:
            return 0.0
            
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        
        return intersection / union if union > 0 else 0.0

    async def _decide_merge(self, node_a: SSECNode, node_b: SSECNode, 
                      name_sim: float, desc_sim: float, struct_sim: float) -> Tuple[str, str, Any]:
        """Returns (decision, reason, llm_info) using user-defined Description-Dominant logic."""
        cfg = self.config
        
        t_name_high = self.dyn_thresholds["name_high"]
        t_desc_high = self.dyn_thresholds["desc_high"]
        t_desc_low = self.dyn_thresholds["desc_low"]

        # 0. Empty Description Optimization (CRITICAL FIX)
        # If either node has no meaningful description, we cannot rely on description similarity.
        # Force a REJECT or rely purely on Name (if it was very high).
        # In this dataset, empty descriptions cause Sim=1.0 which triggers LLM checks for everything.
        if not node_a.description.strip() or not node_b.description.strip():
             # User requested: If no description, it should be rejected.
             return "REJECT", "Red Zone - Empty Description (Insufficient semantic evidence for merge)", None
        
        # Priority 1: Red Zone (Reject) - Strictly based on Description
        if desc_sim <= t_desc_low:
             return "REJECT", f"Red Zone - Desc {desc_sim:.3f} <= Low Threshold {t_desc_low:.3f} (Divergence Guard)", None

        # Priority 2: Yellow Zone (Ambiguous Description) - Strictly based on Description
        if t_desc_low < desc_sim < t_desc_high:
            if self.llm:
                llm_merged, llm_reason = await self._llm_resolve(node_a, node_b)
                decision = "MERGE" if llm_merged else "REJECT"
                return decision, "LLM Resolution (Ambiguous Description)", {"result": llm_merged, "reason": llm_reason}
            else:
                return "REJECT", "Yellow Zone (Ambiguous Desc) but no LLM client available", None

        # Priority 3: High Description Case - Check for Green or Yellow
        # (Reached here if desc_sim >= t_desc_high)
        if name_sim >= t_name_high:
            # Case 1: Green Zone (Auto-Merge) - Both Name and Desc are High
            return "MERGE", f"Green Zone - Name {name_sim:.3f} & Desc {desc_sim:.3f} >= High Thresholds", None
        else:
            # Case 2: Yellow Zone (Identity Inconsistency) - High Desc but inconsistent Name
            if self.llm:
                llm_merged, llm_reason = await self._llm_resolve(node_a, node_b)
                decision = "MERGE" if llm_merged else "REJECT"
                return decision, "LLM Resolution (Identity Inconsistency)", {"result": llm_merged, "reason": llm_reason}
            else:
                return "REJECT", "Yellow Zone (Identity Inconsistency) but no LLM client available", None

    async def _llm_resolve(self, node_a: SSECNode, node_b: SSECNode) -> Tuple[bool, str]:
        """Ask LLM if A and B are the same."""
        system_prompt = "You are a graph topology and entity resolution expert."
        user_prompt = f"""Decide if these two entities should be merged into a single canonical node.
They represent the same real-world entity if their descriptions and context (neighbors) align, even if their names differ slightly.

CRITICAL RULES:
1. DO NOT merge distinct functional modules, components, or pipeline stages even if they belong to the same framework or are complementary (e.g., "Analyst" vs "Curator", "Input" vs "Output").
2. DO NOT merge different versions or specific instances unless they are clearly redundant mentions.
3. If there is ANY ambiguity or functional distinction, prefer 'merge: false'.

Entity A: "{node_a.name}"
Description: {node_a.description}
Neighbors: {list(node_a.neighbors)[:10]}

Entity B: "{node_b.name}"
Description: {node_b.description}
Neighbors: {list(node_b.neighbors)[:10]}

Constraint: Answer in JSON format ONLY: {{"merge": boolean, "reason": "concise explanation"}}"""

        try:
            # Assume self.llm.aask works like standard prompt 
            response = await self.llm.aask(user_prompt) 
            
            import json
            import re
            
            # Extract JSON
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data.get("merge", False), data.get("reason", "No reason provided")
                else:
                    return False, "LLM returned non-dictionary JSON"
            
            # Minimal fallback
            if "true" in response.lower() and "merge" in response.lower():
                 return True, "Literal keyword match in LLM response"
            return False, "Failed to parse LLM JSON"
        except Exception as e:
            logger.error(f"LLM SSEC repair failed: {e}")
            return False, str(e)

    def _canonicalize(self, graph: nx.Graph, merge_pairs: List[Tuple[str, str]]):
        """
        Execute merges on the graph.
        Note: merge_pairs might have transitive chains (A-B, B-C).
        We should use Disjoint Set (Union-Find) to find connected components of merges.
        """
        # Union-Find
        parent = {node: node for node in graph.nodes()}
        
        def find(n):
            if parent[n] != n:
                parent[n] = find(parent[n])
            return parent[n]
            
        def union(n1, n2):
            root1 = find(n1)
            root2 = find(n2)
            if root1 != root2:
                parent[root2] = root1
                
        for id_a, id_b in merge_pairs:
            if graph.has_node(id_a) and graph.has_node(id_b):
                union(id_a, id_b)
            
        # Group by root
        groups = {}
        for node in graph.nodes():
            root = find(node)
            if root != node:
                if root not in groups:
                    groups[root] = []
                groups[root].append(node)
                
        # Execute Merge for each group
        # Group contains children. The root is the target (or we create a new one).
        # Strategy: Merge all children into root.
        
        for root, children in groups.items():
            self._merge_nodes(graph, root, children)
            self.report["merges"].append({
                "canonical_node": root,
                "merged_nodes": children
            })
            
    def _merge_nodes(self, graph: nx.Graph, keep_node: str, drop_nodes: List[str]):
        """
        Merge drop_nodes into keep_node.
        """
        # 1. Update Attributes (Longest Name, Longest Desc)
        try:
            master_data = graph.nodes[keep_node]
            if not isinstance(master_data, dict):
                logger.error(f"Master node {keep_node} data is not a dict: {type(master_data)}")
                return

            for child in drop_nodes:
                if not graph.has_node(child): continue
                child_data = graph.nodes[child]
                if not isinstance(child_data, dict):
                    logger.warning(f"Child node {child} data is not a dict: {type(child_data)}")
                    continue
                
                # Update Name
                child_name = child_data.get("entity_name", "")
                master_name = master_data.get("entity_name", "")
                if len(child_name) > len(master_name):
                    master_data["entity_name"] = child_name
                    
                # Update Desc
                child_desc = child_data.get("description", "")
                master_desc = master_data.get("description", "")
                if len(child_desc) > len(master_desc):
                    master_data["description"] = child_desc
                    
                # Merge Sources
                import ast
                def get_list(val):
                    if isinstance(val, list): return val
                    if isinstance(val, str) and val.startswith("["):
                        try: return ast.literal_eval(val)
                        except: pass
                    return [val] if val else []

                child_sources = get_list(child_data.get("source_ids", []))
                master_sources = get_list(master_data.get("source_ids", []))
                
                for s in child_sources:
                    if s not in master_sources:
                        master_sources.append(s)
                master_data["source_ids"] = master_sources
                    
                # 2. Redirect Edges
                if graph.is_directed():
                    # In-edges
                    for u, _, edge_data in list(graph.in_edges(child, data=True)):
                        if u != keep_node: 
                            if not graph.has_edge(u, keep_node):
                                graph.add_edge(u, keep_node, **edge_data)
                    
                    # Out-edges
                    for _, v, edge_data in list(graph.out_edges(child, data=True)):
                         if v != keep_node:
                            if not graph.has_edge(keep_node, v):
                                graph.add_edge(keep_node, v, **edge_data)
                else:
                    # Undirected
                    for neighbor in list(graph.neighbors(child)):
                         if neighbor != keep_node:
                             if not graph.has_edge(keep_node, neighbor):
                                 edge_data = graph.get_edge_data(child, neighbor)
                                 graph.add_edge(keep_node, neighbor, **edge_data)

                # 3. Delete Child
                graph.remove_node(child)
                
        except Exception as e:
            logger.error(f"Error merging nodes into {keep_node}: {e}")

    def save_report(self, file_path: str = "ssec_report.json"):
        """Save the convergence report to a JSON file."""
        import json
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.report, f, indent=2, ensure_ascii=False)
            logger.info(f"SSEC report saved to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save SSEC report: {e}")
            
    def get_summary_markdown(self) -> str:
        """Generate a human-readable summary of the report."""
        s = self.report["summary"]
        md = f"""# SSEC Convergence Summary
- **Nodes**: {s.get('nodes_before')} -> {s.get('nodes_after')} (Merged {s.get('nodes_before', 0) - s.get('nodes_after', 0)})
- **Edges**: {s.get('edges_before')} -> {s.get('edges_after')}
- **LLM Calls**: {s.get('llm_call_count')}

## Detailed Merges
"""
        for m in self.report["merges"]:
            md += f"- **{m['canonical_node']}** ← {', '.join(m['merged_nodes'])}\n"
            
        return md
