import networkx as nx
from typing import List, Set, Dict, Any
from src.core.graph.storage import NetworkXStorage
from src.core.common.schema import TextChunk

class KGExpansion:
    """
    Implements Knowledge Graph-Guided Chunk Expansion.
    Replicates the logic of finding anchor entities in initial chunks
    and retrieving 1-hop neighbor chunks.
    """
    def __init__(self, storage: NetworkXStorage):
        self.storage = storage

    def expand_context(self, initial_chunk_ids: List[str], depth: int = 1) -> Set[str]:
        """
        Expand the set of chunks using the Knowledge Graph.
        
        Args:
            initial_chunk_ids: List of chunk IDs retrieved from vector search.
            depth: Number of hops to traverse in the graph (default 1).
            
        Returns:
            Set of additional chunk IDs found via graph connections.
        """
        # 1. Identify Anchor Entities (entities linked to initial chunks)
        anchor_entities = set()
        for chunk_id in initial_chunk_ids:
            entities = self.storage.get_entities_by_chunk(chunk_id)
            anchor_entities.update(entities)
            
        if not anchor_entities:
            return set()
            
        # 2. Graph Traversal (BFS)
        visited_nodes = set(anchor_entities)
        current_frontier = set(anchor_entities)
        
        # We want to find *new* chunks associated with neighbors
        expanded_chunk_ids = set()
        
        for _ in range(depth):
            next_frontier = set()
            for node_id in current_frontier:
                if not self.storage.graph.has_node(node_id):
                    continue
                    
                # Get neighbors
                neighbors = list(self.storage.graph.neighbors(node_id))
                
                for neighbor in neighbors:
                    if neighbor not in visited_nodes:
                        visited_nodes.add(neighbor)
                        next_frontier.add(neighbor)
                        
                        # 3. Retrieve chunks for this neighbor
                        node_data = self.storage.graph.nodes[neighbor]
                        source_ids = node_data.get("source_ids", [])
                        expanded_chunk_ids.update(source_ids)
                        
            current_frontier = next_frontier
            
        # Remove initial chunks to return only *new* ones, or keep all?
        # Usually we want the union. Let's return the union of expanded + initial, 
        # but the method signature implies "expansion".
        # Let's return just the expanded set (which might overlap).
        
        # Filter out IDs that were in the input if we want purely "additional"
        # But usually downstream re-ranking wants everything.
        # I'll return the full set of relevant chunk IDs (initial + expanded)
        
        all_chunks = set(initial_chunk_ids) | expanded_chunk_ids
        return all_chunks

    def get_subgraph_context(self, chunk_ids: List[str]) -> str:
        """
        Optional: Return a textual representation of the subgraph connecting these chunks.
        Used for "KG-Augmented" prompts.
        """
        # ... implementation if needed ...
        pass
