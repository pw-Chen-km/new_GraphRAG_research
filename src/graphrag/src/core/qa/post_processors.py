
import string
import networkx as nx
from typing import List, Dict, Optional, Set, Any
from llama_index.core.schema import TextNode, NodeWithScore, QueryBundle
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.bridge.pydantic import Field
from src.core.graph.storage import NetworkXStorage
from llama_index.core.vector_stores.types import VectorStore

def ngram_overlap(span, sent, n=3):
    while (len(span) < n) or (len(sent) < n):
        n -= 1
    if n <= 0:
        return 0.0
    span = span.lower()
    sent = sent.lower()
    span_tokens = [token for token in span.split() if token not in string.punctuation]
    span_tokens = "".join(span_tokens)
    sent_tokens = [token for token in sent.split() if token not in string.punctuation]
    sent_tokens = "".join(sent_tokens)
    span_tokens = set([span_tokens[i : i + n] for i in range(len(span_tokens) - n + 1)])
    sent_tokens = set([sent_tokens[i : i + n] for i in range(len(sent_tokens) - n + 1)])
    overlap = span_tokens.intersection(sent_tokens)
    return float((len(overlap) + 0.01) / (len(span_tokens) + 0.01))

class KGRetrievePostProcessor(BaseNodePostprocessor):
    """
    KnowledgeGraph-based Node processor.
    Adapted for NetworkXStorage and generic TextChunk integration.
    """
    storage: NetworkXStorage = Field(description="NetworkX storage for graph traversal")
    initial_chunks: Dict[str, str] = Field(description="Map of chunk_id to text content for retrieval")

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        top_k = len(nodes)
        
        # 1. Identify Anchor Entities from Retrieved Nodes
        retrieved_ids = set()
        retrieved_ents = set() # Titles
        
        ent_count = {}
        ent_score = {}
        
        # We need to map Chunk ID -> Entity Name (Title)
        # Our Chunk ID: "{title}##{idx}"
        
        for i, node in enumerate(nodes):
            node_id = node.node.id_
            retrieved_ids.add(node_id)
            
            # Simple parsing: assume title is before "##"
            parts = node_id.split("##")
            entity = parts[0]
            
            if i < (top_k // 2):
                # prioritize top ranked
                pass
                
            retrieved_ents.add(entity)
            
            if entity not in ent_count:
                ent_count[entity] = 0
                ent_score[entity] = 0.0
            
            ent_count[entity] += 1
            ent_score[entity] += node.score

        # 2. Expand: Find Neighbors in NetworkX Graph
        additional_ents = set()
        
        G = self.storage.graph
        
        # Find neighbors of retrieved entities
        for ent in retrieved_ents:
            # Need to map Entity Name -> Node ID in Graph
            # This is tricky if Node ID != Entity Name. 
            # In our factory, we use Node ID, but graph stores "entity_name" in data.
            # Assuming for now Node ID == Entity Name (Title) for Doc Nodes?
            # Or we iterate all nodes? That's slow.
            # Ideally storage has get_node_by_name.
            
            # For now, let's assume we can lookup by title if we built it that way.
            # If not, we might need a reverse map.
            
            # Let's iterate neighbors if node exists
            # We need to find the node ID that corresponds to this entity title
            # This is a robust lookup needed.
            
            if G.has_node(ent):
                 neighbors = G.neighbors(ent)
                 for nb in neighbors:
                     # Check connection strength/relevance if needed
                     # For now, simplistic generic expansion
                     additional_ents.add(nb)

        # 3. Retrieve Text for Expanded Entities
        # We need to fetch chunks associated with these additional entities.
        # The storage graph nodes should ideally store "source_ids".
        
        added_nodes = []
        
        ids_to_fetch = set()
        
        for ent in additional_ents:
            if ent in retrieved_ents: continue
            
            if G.has_node(ent):
                node_data = G.nodes[ent]
                source_ids = node_data.get("source_ids", [])
                for sid in source_ids:
                    if sid not in retrieved_ids:
                        ids_to_fetch.add(sid)
        
        # Fetch content
        for sid in ids_to_fetch:
            if sid in self.initial_chunks:
                text = self.initial_chunks[sid]
                # Assign a score (heuristic: derived from anchor score)
                # Simplified: give it a base score or average
                score = 0.5 # Placeholder
                
                new_node = NodeWithScore(node=TextNode(id_=sid, text=text), score=score)
                added_nodes.append(new_node)
        
        # Combine
        return nodes + added_nodes

class GraphFilterPostProcessor(BaseNodePostprocessor):
    """
    Filters nodes based on MST on the subgraph.
    """
    storage: NetworkXStorage = Field(description="NetworkX storage")
    reranker: Any = Field(description="Reranker model", default=None)
    
    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        
        # Build Subgraph from Nodes
        # For every node (chunk), identified entities -> build graph
        
        # Identify entities in candidate nodes
        candidate_entities = set()
        for node in nodes:
            parts = node.node.id_.split("##")
            title = parts[0]
            candidate_entities.add(title)

        # Induce Subgraph
        G = self.storage.graph
        subgraph_nodes = []
        for ent in candidate_entities:
            if G.has_node(ent):
                subgraph_nodes.append(ent)
                
        subG = G.subgraph(subgraph_nodes)
        
        # Compute MST / Pruning (Simplified for demo)
        # If we have a reranker, use it on the text.
        
        # Rerank Logic
        if self.reranker:
             # Logic to rerank
             pass
             
        # Return sorted nodes
        return sorted(nodes, key=lambda x: x.score, reverse=True)
