"""
Multi-Relational Structural Entropy (MrSE) Partitioner.
Constructs an optimal encoding tree by minimizing structural entropy.
"""

import math
import heapq
import networkx as nx
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

from src.core.common.logger import logger

class UnionFind:
    """Helper for tracking community merges."""
    def __init__(self, elements):
        self.parent = {e: e for e in elements}
        self.history = [] # Track merges for tree building (child -> parent)

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rootX = self.find(x)
        rootY = self.find(y)
        if rootX != rootY:
            # Arbitrary linkage, say rootY absorbs rootX, or create new virtual root
            # For partitioning tree, usually we create a new parent node representing {X, Y}
            # But here we are just maintaining sets. The hierarchy comes from the order of merges.
            # actually, usually we want to return a NEW ID representing the merged block.
            # But standard UF keeps one of the existing roots.
            # Let's verify standard MrSE impl.
            # For simple UF, we pick one.
            self.parent[rootX] = rootY
            return rootY
        return rootX

class MrSEPartitioner:
    def __init__(self):
        self.tree_structure = {} # child_id -> parent_id
        self.node_heights = {} # node_id -> height (0 for leaves)
        self.node_volumes = {}
        self.partition_tree = None

    def fit(self, graph: nx.Graph, relation_weights: Optional[Dict[str, float]] = None) -> Dict[str, str]:
        """
        Main entry point.
        Returns a dict mapping original_node_id -> community_id (at root level usually, or full hierarchy)
        For Structural Hole detection, we need the full tree structure (parent pointers).
        """
        logger.info(f"Starting MrSE Partitioning on graph with {graph.number_of_nodes()} nodes.")
        
        # 1. Initialize Volumes
        self.node_volumes = self._calculate_node_volumes(graph, relation_weights)
        total_vol = sum(self.node_volumes.values())
        if total_vol == 0:
            logger.warning("Total graph volume is 0. Returning flat partition.")
            return {n: n for n in graph.nodes()}

        # 2. Build Meta-Graph
        # meta_nodes: {comm_id: volume}
        # meta_edges: {comm_id: {neighbor_id: weight}}
        meta_volumes = self.node_volumes.copy()
        meta_edges = defaultdict(lambda: defaultdict(float))
        
        # Default Weights
        if relation_weights is None:
            # Check edge attributes. If 'type' is missing, assume single relation
            rel_types = set()
            for _, _, data in graph.edges(data=True):
                rel_types.add(data.get('type', 'default'))
            relation_weights = {r: 1.0 / max(1, len(rel_types)) for r in rel_types}

        # Populate Meta Edges
        for u, v, data in graph.edges(data=True):
            if u == v: continue # Ignore self-loops for structural entropy? Usually yes.
            w = relation_weights.get(data.get('type', 'default'), 1.0)
            meta_edges[u][v] += w
            meta_edges[v][u] += w # Undirected assumption for MrSE usually

        # 3. Initialize Heap
        # Heap elements: (-gain, u, v). We use max-heap for gain, so store negative.
        # Track valid edges to avoid processing stale heap entries
        # Use a validity token or check existence in meta_edges
        merge_heap = []
        
        # Only add edges that exist
        seen_edges = set()
        for u in meta_edges:
            for v, w in meta_edges[u].items():
                if u < v: # process each pair once
                    edge_tuple = (u, v)
                    if edge_tuple in seen_edges: continue
                    seen_edges.add(edge_tuple)
                    
                    gain = self._calc_merge_gain(
                        meta_volumes[u], meta_volumes[v], w, total_vol
                    )
                    heapq.heappush(merge_heap, (-gain, u, v))

        # 4. Greedy Merge Loop
        # We track active communities.
        active_communities = set(meta_volumes.keys())
        
        self.tree_structure = {n: None for n in graph.nodes()} # Initialize parents as None
        self.node_heights = {n: 0 for n in graph.nodes()} # Leaves have height 0
        
        # Generate new IDs for merged communities to avoid name collision with nodes
        # Use simple counter or string prefix
        next_comm_id = 0
        
        while len(active_communities) > 1 and merge_heap:
            neg_gain, c_a, c_b = heapq.heappop(merge_heap)
            gain = -neg_gain
            
            # Validity Check
            if c_a not in active_communities or c_b not in active_communities:
                continue
                
            # Check if they are still connected (legacy edge might be stale if one node merged away? 
            # No, we generate new ID for new node, so old IDs are removed. 
            # So if c_a or c_b is not active, it was already merged.)
            
            # Execute Merge
            new_id = f"merged_{next_comm_id}"
            next_comm_id += 1
            
            # A. Update Volumes
            vol_a = meta_volumes[c_a]
            vol_b = meta_volumes[c_b]
            vol_new = vol_a + vol_b
            meta_volumes[new_id] = vol_new
            
            # B. Update Tree
            self.tree_structure[c_a] = new_id
            self.tree_structure[c_b] = new_id
            self.tree_structure[new_id] = None # Root for now
            self.node_heights[new_id] = max(self.node_heights[c_a], self.node_heights[c_b]) + 1
            
            # C. Update Meta-Graph Edges (Merge Neighbors)
            neighbors_a = meta_edges[c_a]
            neighbors_b = meta_edges[c_b]
            
            new_neighbors = defaultdict(float)
            
            # Combine neighbors
            all_neighbors = set(neighbors_a.keys()) | set(neighbors_b.keys())
            
            for n in all_neighbors:
                if n == c_a or n == c_b: continue # Don't self-loop to components
                
                w_a = neighbors_a.get(n, 0.0)
                w_b = neighbors_b.get(n, 0.0)
                w_total = w_a + w_b
                
                new_neighbors[n] = w_total
                # And update the neighbor's connection to the new node
                # We need to add the new edge to heap later
                # But we can't update the neighbor's local list easily without iteration
                # So we have to allow lazy updates or symmetric update.
                
                # Update symmetric
                meta_edges[n][new_id] = w_total
                if c_a in meta_edges[n]:
                    del meta_edges[n][c_a] # Remove old connections
                if c_b in meta_edges[n]:
                    del meta_edges[n][c_b]
                
            meta_edges[new_id] = new_neighbors
            
            # Cleanup old nodes
            del meta_volumes[c_a]
            del meta_volumes[c_b]
            del meta_edges[c_a]
            del meta_edges[c_b]
            
            active_communities.remove(c_a)
            active_communities.remove(c_b)
            active_communities.add(new_id)
            
            # D. Push New Candidates to Heap
            # Calculate gain for all new edges
            for n, w in new_neighbors.items():
                new_gain = self._calc_merge_gain(
                    vol_new, meta_volumes[n], w, total_vol
                )
                heapq.heappush(merge_heap, (-new_gain, new_id, n))
                
        logger.info(f"MrSE Partitioning complete. Root communities: {len(active_communities)}")
        return self.tree_structure

    def _calculate_node_volumes(self, graph: nx.Graph, relation_weights: Optional[Dict[str, float]]) -> Dict[str, float]:
        """
        V_u = sum(weight_of_relation_r * degree_of_u_in_relation_r)
        """
        if relation_weights is None:
             # Default: Equal weights (1 / num_relations)
            # Scan graph again or handle gracefully
            rel_types = set()
            for _, _, data in graph.edges(data=True):
                rel_types.add(data.get('type', 'default'))
            relation_weights = {r: 1.0 / max(1, len(rel_types)) for r in rel_types}

        node_volumes = defaultdict(float)
        for u, v, data in graph.edges(data=True):
            r_type = data.get('type', 'default')
            w = relation_weights.get(r_type, 0.0)
            node_volumes[u] += w
            node_volumes[v] += w  # Undirected
            
        # Ensure isolated nodes have small epsilon volume or 0? 
        # If 0, log2(0) error.
        # Add epsilon smoothing usually.
        for node in graph.nodes():
            if node_volumes[node] == 0:
                node_volumes[node] = 1e-6
                
        return dict(node_volumes)

    def _calc_merge_gain(self, vol_a: float, vol_b: float, w_ab: float, vol_total: float) -> float:
        """
        Calculates Delta H for merging two communities.
        Formula:
        Delta H = (W_ab / V_total) - [ ((Va+Vb)/Vt)*log2(Va+Vb) - (Va/Vt)*log2(Va) - (Vb/Vt)*log2(Vb) ]
        Note: The formula provided in doc:
        Delta H = W_ab/Vt - ( ... )
        Wait, let's normalize terms carefully.
        p_a = Va / Vt
        p_b = Vb / Vt
        p_ab = (Va+Vb) / Vt
        Term 2 (Structural Entropy Delta component) = p_ab * log2(Va+Vb) - p_a * log2(Va) - p_b * log2(Vb)
        
        Is it log2(p_a) or log2(Va)? 
        Standard SE def uses probability: - sum p log p.
        The user provided formula: - ( ... log2(Va+Vb) ... log2(Va) ... )
        Let's stick to the User's formula exactly.
        
        Delta H = (W_ab / V_total) - ( 
            ((vol_a + vol_b) / vol_total) * math.log2(vol_a + vol_b) 
            - (vol_a / vol_total) * math.log2(vol_a) 
            - (vol_b / vol_total) * math.log2(vol_b) 
        )
        """
        if vol_total <= 0: return 0.0
        
        term1 = w_ab / vol_total
        
        # Avoid log domain errors
        va = max(vol_a, 1e-9)
        vb = max(vol_b, 1e-9)
        vab = max(vol_a + vol_b, 1e-9)
        
        term2 = (
            ((vol_a + vol_b) / vol_total) * math.log2(vab)
             - (vol_a / vol_total) * math.log2(va)
             - (vol_b / vol_total) * math.log2(vb)
        )
        
        return term1 - term2

    def get_max_height(self) -> int:
        """Calculates the max height of the tree."""
        if not self.tree_structure: return 0
        
        max_h = 0
        cache = {}
        
        for node in self.tree_structure:
            h = 0
            curr = node
            while curr in self.tree_structure and self.tree_structure[curr] is not None:
                if curr in cache: 
                    h += cache[curr]
                    break
                curr = self.tree_structure[curr]
                h += 1
            
            max_h = max(max_h, h)
            
        return max_h

    def export_hierarchical_tree(self, node_metadata: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """
        Exports the tree as a nested dictionary structure.
        Args:
            node_metadata: Optional mapping from node_id to additional info (name, type, etc.)
        """
        if not self.tree_structure:
            return []

        # 1. Build parent -> children map
        children_map = defaultdict(list)
        all_nodes = set(self.tree_structure.keys())
        roots = []

        for child, parent in self.tree_structure.items():
            if parent is not None:
                children_map[parent].append(child)
            else:
                roots.append(child)

        # 2. Recursive function to build the nested dict
        def build_node(node_id):
            node_info = {
                "id": node_id
            }
            # Hydrate with metadata if available
            if node_metadata and node_id in node_metadata:
                node_info.update(node_metadata[node_id])
            
            # Add children if any
            children = children_map.get(node_id, [])
            if children:
                node_info["children"] = [build_node(c) for c in children]
            
            return node_info

        # 3. Build tree starting from all roots
        return [build_node(r) for r in roots]
