"""
Multi-Relational Structural Entropy (MrSE) Partitioner.
Constructs an optimal encoding tree by minimizing structural entropy.
"""

import math
import heapq
import networkx as nx
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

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
        
        logger.info(f"Starting MrSE Partitioning on graph with {graph.number_of_nodes()} nodes.")
        
        # 1. Initialize Volumes (Legacy removed)
        # We proceed to Random Surfing directly which sets node_volumes.
        total_vol = 0 # Placeholder, will be set by random surfing block

        
        # 2. Random Surfing (P1)
        # Calculate x_prime (node probs) and y (relation probs)
        # If relation_weights passed explicitly, might override? 
        # User says: "Not your current relation_weights... but naturally learned y"
        # We will use _multirank_stationary
        x_prime, y_probs = self._multirank_stationary(graph)
        
        # Use x_prime as node "volumes" (probability mass)
        # Note: These sum to 1.0. 
        self.node_volumes = x_prime
        total_vol = 1.0 # By definition
        
        # Update relation weights with learned y
        # We need to map back to relation names. _multirank returns dict or array?
        # Let's assume it returns dict.
        relation_weights = y_probs

        # 3. Build Meta-Graph (P2: Probability Flows)
        # We replace simple edge weights with "Probability Flow" p'_to_alpha
        # Flow_uv = sum_r [ y_r * (x_u * P_uv^r + x_v * P_vu^r) / 2 ] (Symmetrized)
        # where P_uv^r = w_uv / deg_u^r
        
        # 3a. Recompute Degrees per Relation (needed for Transition Prob)
        # We need this to normalize weights
        rel_deg = defaultdict(lambda: defaultdict(float))
        for u, v, data in graph.edges(data=True):
            r_type = data.get('type', 'default')
            w = data.get('weight', 1.0)
            rel_deg[r_type][u] += w
            rel_deg[r_type][v] += w

        meta_volumes = self.node_volumes.copy()
        meta_edges = defaultdict(lambda: defaultdict(float))
        
        # 3b. Populate Meta Edges with Flows
        # Improve performance by iterating edges once
        for u, v, data in graph.edges(data=True):
            if u == v: continue 
            
            r_type = data.get('type', 'default')
            w_uv = data.get('weight', 1.0)
            y_r = relation_weights.get(r_type, 0.0) # This is y[r]
            
            if y_r <= 1e-12: continue
            
            # Get degrees
            d_u = rel_deg[r_type].get(u, 0.0)
            d_v = rel_deg[r_type].get(v, 0.0)
            
            flow = 0.0
            x_u = x_prime.get(u, 0.0)
            x_v = x_prime.get(v, 0.0)
            
            # Transition u->v: x_u * (w_uv / d_u)
            if d_u > 0:
                flow += x_u * (w_uv / d_u)
            
            # Transition v->u: x_v * (w_uv / d_v)
            if d_v > 0:
                flow += x_v * (w_uv / d_v)
                
            # Weighted by relation importance and averaged (or sum depending on definition)
            # Flow is usually sum of probability mass moving.
            # prompt: "p'_to_alpha ... entering flow"
            # We use the total flow contribution of this edge.
            # flow contribution = y_r * flow_term
            # We treat undirected, so total flow across edge is sum of both directions? 
            # Or average to represent "strength"? Merge gain usually sums up connection strengths.
            # Let's sum them.
            
            weighted_flow = y_r * flow
            
            # We assume symmetric meta_edges for merging
            meta_edges[u][v] += weighted_flow
            meta_edges[v][u] += weighted_flow 

        # 4. Initialize Heap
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

            # P0-1 Stopping Rule: If gain is not positive, stop merging.
            # We want to maintain multiple communities if further merging increases entropy (gain <= 0).
            if gain <= 0:
                logger.info(f"Stopping merge due to non-positive gain: {gain}")
                # Use break to stop exactly when no more beneficial merges exist
                # But wait, heap might have other edges? 
                # Yes, but this is the BEST edge. If best edge is bad, all others are bad.
                break
                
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
        
        # P3: Enforce Height=2 (Root -> Communities -> Nodes) (REMOVED TO PRESERVE DEPTH)
        # self._flatten_tree(active_communities)
        
        # P0-2: Return node -> community mapping
        self.active_communities = list(active_communities)
        partition_map = self._get_node_to_community_map()
        return partition_map

    def _flatten_tree(self, active_communities: set):
        """Flattens the internal merge tree to a 2-level structure (Nodes -> Community)."""
        # All original graph nodes should point to their active community root.
        # Intermediate merge nodes can be discarded from the final structure implicitly 
        # by just resetting parents of leaves.
        
        # Identify leaves (original nodes)
        # In our case, original nodes are those in node_heights with height 0 (initially)
        # Or keys in tree_structure that are not in active_communities?
        # A safer way: iterate all keys. If it was a leaf (height 0 originally), point to root.
        
        # We need to preserve the mapping. 
        # `_get_node_to_community_map` effectively computes the flat map.
        # We should just update self.tree_structure to REFLECT this flat map.
        
        flat_map = {}
        active_set = set(active_communities)
        
        # Re-build tree structure
        new_tree_structure = {}
        
        # We need to know which nodes are original graph nodes.
        # We can assume they are the keys in node_volumes that are NOT generated (no "merged_").
        # Or we can track them.
        # But wait, self.node_volumes keys might include merged nodes if we updated it?
        # We deleted merged nodes from meta_volumes but self.node_volumes was initialized with graph nodes.
        # Actually self.node_volumes was replaced by x_prime (all graph nodes).
        
        for node in self.node_volumes:
             # Find root
            curr = node
            while curr not in active_set and self.tree_structure.get(curr) is not None:
                curr = self.tree_structure[curr]
            
            if curr in active_set:
                new_tree_structure[node] = curr
                
        # Register roots
        for root in active_set:
            new_tree_structure[root] = None
            
        self.tree_structure = new_tree_structure
        
        # Update heights
        self.node_heights = {n: 0 for n in self.node_volumes}
        for root in active_set:
            self.node_heights[root] = 1

    def get_top_level_communities(self) -> List[str]:
        """Returns the list of top-level community IDs (roots)."""
        return getattr(self, "active_communities", [])

    def _get_node_to_community_map(self) -> Dict[str, str]:
        """Maps every original node to its top-level community."""
        mapping = {}
        # We need to trace up from every leaf to a root in active_communities
        # Optimally, just check what 'active_communities' they belong to via Find or Tree Traversal
        # Since we have self.tree_structure, let's use it.
        
        active_set = set(self.active_communities)
        
        for node in self.tree_structure:
            # We only care about original nodes (leaves), but self.tree_structure has all.
            # Assuming original nodes are those in self.node_heights with height 0? 
            # Or just check if it's a leaf?
            # self.tree_structure initializes with all graph nodes. merges add new nodes.
            # Best way: iterate all keys in tree_structure that correspond to graph nodes.
            
            # Optimization: Path compression or just simple traversal
            curr = node
            while curr not in active_set and self.tree_structure.get(curr) is not None:
                curr = self.tree_structure[curr]
            
            if curr in active_set:
                if node == curr:
                    mapping[node] = None # Root points to None to avoid self-loop in tree traversal
                else:
                    mapping[node] = curr
                
        return mapping

    def _multirank_stationary(self, graph: nx.Graph, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Calculates stationary distributions for Nodes (x) and Relations (y) using Multi-Relationship Random Surfing.
        Auto-detects GPU (PyTorch) for acceleration.
        
        Returns:
            x_prime: Dict[node_id, probability]
            y_probs: Dict[relation_type, probability]
        """
        # Try importing torch
        use_gpu = False
        try:
            import torch
            if torch.cuda.is_available():
                use_gpu = True
                device = torch.device('cuda')
                logger.info("GPU Detected. Using PyTorch for MrSE Random Surfing.")
            else:
                logger.info("PyTorch available but no GPU. Falling back to NumPy.")
        except ImportError:
            logger.info("PyTorch not found. Falling back to NumPy.")
            pass

        # 1. Prepare Data Structures
        nodes = list(graph.nodes())
        n = len(nodes)
        node_idx = {node: i for i, node in enumerate(nodes)}
        
        # Identify relations
        rel_types = set()
        for _, _, data in graph.edges(data=True):
            rel_types.add(data.get('type', 'default'))
        relations = list(rel_types)
        r = len(relations)
        
        if n == 0: return {}, {}
        if r == 0: return {node: 1.0/n for node in nodes}, {}
        
        rel_idx = {rel: i for i, rel in enumerate(relations)}
        
        if use_gpu:
            return self._multirank_stationary_gpu(graph, nodes, relations, n, r, node_idx, rel_idx, damping, max_iter, tol, device, torch)
        else:
            return self._multirank_stationary_cpu(graph, nodes, relations, n, r, node_idx, rel_idx, damping, max_iter, tol)

    def _multirank_stationary_gpu(self, graph, nodes, relations, n, r, node_idx, rel_idx, damping, max_iter, tol, device, torch):
        """GPU Implementation using PyTorch Sparse Tensors"""
        
        # Build Adjacency List for Sparse Tensor Construction
        # A_r is n x n sparse matrix for each r
        # We need indices and values for each relation
        
        adj_indices = [([], []) for _ in range(r)] # (rows, cols)
        adj_values = [[] for _ in range(r)]
        deg_vec = torch.zeros((r, n), device=device, dtype=torch.float32)

        for u, v, data in graph.edges(data=True):
            rtype = data.get('type', 'default')
            w = float(data.get('weight', 1.0))
            rid = rel_idx[rtype]
            uid, vid = node_idx[u], node_idx[v]
            
            # Undirected - Add both directions
            adj_indices[rid][0].extend([uid, vid])
            adj_indices[rid][1].extend([vid, uid])
            adj_values[rid].extend([w, w])
            
            deg_vec[rid, uid] += w
            deg_vec[rid, vid] += w
            
        # Create Sparse Tensors P_r (Transition Matrices)
        # P_r[u, v] = w_uv / deg_u
        # We can normalize values upfront
        
        P_matrices = []
        for rid in range(r):
            indices = torch.tensor(adj_indices[rid], dtype=torch.long, device=device)
            values = torch.tensor(adj_values[rid], dtype=torch.float32, device=device)
            
            # Row normalization: val / deg[row]
            rows = indices[0]
            degs = deg_vec[rid][rows]
            
            # Avoid div by zero
            degs = torch.where(degs > 0, degs, torch.ones_like(degs))
            norm_values = values / degs
            
            # Sparse Tensor n x n
            P_matrices.append(torch.sparse_coo_tensor(indices, norm_values, (n, n)))
            
        # Also need A_r (unnormalized) for Energy calc?
        # Energy = sum_{u,v} x_u * x_v * A_uv
        # Can be computed as x^T (A x)
        A_matrices = []
        for rid in range(r):
             indices = torch.tensor(adj_indices[rid], dtype=torch.long, device=device)
             values = torch.tensor(adj_values[rid], dtype=torch.float32, device=device)
             A_matrices.append(torch.sparse_coo_tensor(indices, values, (n, n)))

        # Initialize x, y
        x = torch.ones(n, device=device, dtype=torch.float32) / n
        y = torch.ones(r, device=device, dtype=torch.float32) / r
        
        teleport = (1.0 - damping) / n
        
        for it in range(max_iter):
            last_x = x.clone()
            last_y = y.clone()
            
            # Update X
            # x_new = damping * (sum_r y_r * P_r^T x) + teleport ??
            # Wait, usually x is row vector: x P.
            # If x is column vector: P^T x.
            # Our P_matrices are P[u,v] (from u to v).
            # If x is P(visiting u), next step is x P? No, P^T x if P is row-stochastic.
            # Let's assume x is column vector of shape (n, 1) or (n).
            # x_{t+1} = M x_t.
            # M = sum_r y_r * P_r^T.
            
            Mx = torch.zeros(n, device=device, dtype=torch.float32)
            
            for rid in range(r):
                if y[rid] < 1e-9: continue
                # Sparse MatMul: P^T @ x
                # torch.mv(adj, vec) -> adj @ vec
                # We need P_r transposed. Or construct it transposed.
                # Since undirected, A is symmetric. P is almost symmetric (D^-1 A).
                # P^T = (D^-1 A)^T = A D^-1.
                # Let's just use the P constructed. P_r corresponding to transition matrix.
                # x_new[v] = sum_u x[u] * P[u->v]
                # P_semantically[row=u, col=v] = prob u->v
                # We need vector-matrix multiply: x^T P.
                # In torch: torch.mv(P.t(), x)
                
                # Using sparse transpose might be slow?
                # Actually, adjacency is symmetric (undirected).
                # P[u,v] = w/deg[u]. P[v,u] = w/deg[v].
                # We want sum_u x[u] * P[u,v].
                # This is (P^T x)_v.
                
                prod = torch.sparse.mm(P_matrices[rid].t(), x.unsqueeze(1)).squeeze()
                Mx += y[rid] * prod
                
            x = damping * Mx + teleport
            
            # Normalize X
            x = x / torch.sum(x)
            
            # Update Y
            # y_r = Energy_r = x^T A_r x
            new_y = torch.zeros(r, device=device, dtype=torch.float32)
            for rid in range(r):
                # A_r x
                Ax = torch.sparse.mm(A_matrices[rid], x.unsqueeze(1)).squeeze()
                # x^T (Ax)
                val = torch.dot(x, Ax)
                new_y[rid] = val
                
            y = new_y / torch.sum(new_y)
            
            # Check convergence
            diff = torch.norm(x - last_x) + torch.norm(y - last_y)
            if diff < tol:
                break
                
        # To CPU
        x_cpu = x.cpu().numpy()
        y_cpu = y.cpu().numpy()
        
        x_dict = {nodes[i]: float(x_cpu[i]) for i in range(n)}
        y_dict = {relations[i]: float(y_cpu[i]) for i in range(r)}
        return x_dict, y_dict

    def _multirank_stationary_cpu(self, graph, nodes, relations, n, r, node_idx, rel_idx, damping, max_iter, tol):
        """Original NumPy Implementation"""
        # 1a. Build Adjacency tensors
        adj_mat = [defaultdict(lambda: defaultdict(float)) for _ in range(r)]
        deg_mat = [defaultdict(float) for _ in range(r)]
        
        for u, v, data in graph.edges(data=True):
            rtype = data.get('type', 'default')
            w = data.get('weight', 1.0)
            rid = rel_idx[rtype]
            uid, vid = node_idx[u], node_idx[v]
            
            # Undirected
            adj_mat[rid][uid][vid] = w
            adj_mat[rid][vid][uid] = w
            deg_mat[rid][uid] += w
            deg_mat[rid][vid] += w
            
        # 2. Iterate
        # Initialize uniform
        x = np.ones(n) / n
        y = np.ones(r) / r
        
        for it in range(max_iter):
            last_x = x.copy()
            last_y = y.copy()
            
            new_x = np.zeros(n)
            
            # Contribution from each relation
            for rid in range(r):
                y_weight = y[rid]
                if y_weight < 1e-9: continue
                
                for uid in range(n):
                    if uid not in adj_mat[rid]: continue
                    d_u = deg_mat[rid][uid]
                    if d_u == 0: continue
                    
                    val = x[uid] * y_weight
                    
                    # Distribute to neighbors
                    for vid, w_uv in adj_mat[rid][uid].items():
                        trans_prob = w_uv / d_u
                        new_x[vid] += val * trans_prob
                        
            # Damping / Teleportation
            new_x = damping * new_x + (1.0 - damping) / n
            
            # Normalize just in case
            sum_x = np.sum(new_x)
            if sum_x > 0: new_x /= sum_x
            x = new_x
            
            # Update Y
            new_y = np.zeros(r)
            for rid in range(r):
                energy = 0.0
                for uid in range(n):
                    if uid in adj_mat[rid]:
                         for vid, w in adj_mat[rid][uid].items():
                            energy += x[uid] * x[vid] * w
                new_y[rid] = energy
                
            # Normalize Y
            sum_y = np.sum(new_y)
            if sum_y > 0:
                y = new_y / sum_y
            else:
                y = np.ones(r) / r # Fallback
                
            # Check convergence
            diff = np.linalg.norm(x - last_x) + np.linalg.norm(y - last_y)
            if diff < tol:
                break
                
        # 3. Format Output
        x_dict = {nodes[i]: float(x[i]) for i in range(n)}
        y_dict = {relations[i]: float(y[i]) for i in range(r)}
        
        return x_dict, y_dict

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
        
        :param vol_total: Typically 1.0 if using probabilities.
        """
        # P2: Updated formula interpretation
        # Term 1: Flow / Total (Inter-cluster flow density)
        # Term 2: Entropy Delta (Information loss from merging volumes)
        # If inputs are probabilities, vol_total = 1.0
        
        if vol_total <= 0: return 0.0
        
        term1 = w_ab / vol_total
        
        # Avoid log domain errors
        va = max(vol_a, 1e-12)
        vb = max(vol_b, 1e-12)
        vab = max(vol_a + vol_b, 1e-12)
        
        # Entropy calculation
        # If volumes are probabilities:
        # H(V) = - sum v log v
        # Delta H_vol = - vab log vab - (- va log va - vb log vb)
        #             = - vab log vab + va log va + vb log vb
        # My existing code:
        # term2 = (vab/Vt)*log(vab) - (va/Vt)*log(va) - (vb/Vt)*log(vb)
        # This matches -Delta H_vol (sign flipped).
        # We want Gain = Delta_Quality.
        # SE Minimization: We want Delta SE < 0.
        # Gain = - Delta SE.
        # Delta SE = Change in Cut Term + Change in Vol Term.
        # Usually merging REDUCES Cut Term component of Entropy (removes cut), but INCREASES Vol Term (coarser).
        # Wait, SE = Cut Info + Vol Info?
        # Actually, let's stick to the prompt's explicit formula structure but ensure inputs are flows.
        # "Term 1 = w_ab/Vt" -> Correct.
        # "Term 2 = ... log terms" -> Correct approx.
        
        term2 = (
            ((vol_a + vol_b) / vol_total) * math.log2(vab / vol_total) # Normalized log
             - (vol_a / vol_total) * math.log2(va / vol_total)
             - (vol_b / vol_total) * math.log2(vb / vol_total)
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
