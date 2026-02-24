
import logging
from typing import List, Optional
from llama_index.core import VectorStoreIndex, Settings, QueryBundle
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from src.core.graph.storage import NetworkXStorage
from src.core.qa.post_processors import KGRetrievePostProcessor, GraphFilterPostProcessor
from src.core.common.schema import TextChunk

logger = logging.getLogger(__name__)

class DualAnchorRetriever(BaseRetriever):
    """
    Retriever that uses both Text Chunks and Entity Embeddings as anchors.
    """
    def __init__(self, text_retriever, entity_retriever=None):
        self.text_retriever = text_retriever
        self.entity_retriever = entity_retriever

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        # 1. Text Search
        text_nodes = self.text_retriever.retrieve(query_bundle)
        
        # 2. Entity Search (if available)
        entity_nodes = []
        if self.entity_retriever:
            entity_nodes = self.entity_retriever.retrieve(query_bundle)
            
        # Merge (Deduplicate by ID)
        seen_ids = set()
        final_nodes = []
        
        for node in text_nodes + entity_nodes:
            if node.node.id_ not in seen_ids:
                final_nodes.append(node)
                seen_ids.add(node.node.id_)
                
        return final_nodes

class KG2RAGQueryEngine:
    def __init__(self, storage: NetworkXStorage, chunks: List[TextChunk]):
        self.storage = storage
        self.chunks_map = {c.chunk_id: c.content for c in chunks}
        
        # 1. Build In-Memory Vector Store for Text Chunks
        # In a real app, we might use the existing FAISS store directly.
        # For the demo, we'll wrap chunk list into a lightweight VectorStoreIndex
        # This re-embeds unless we pass embeddings. 
        # For efficiency in this demo, let's assume we build it fresh or leverage existing.
        # Simplification: Build Index from TextNodes
        
        self.nodes = [
            TextNode(text=c.content, id_=c.chunk_id) for c in chunks
        ]
        
        # Assuming Settings.embed_model is configured globally in app.py or config
        self.index = VectorStoreIndex(self.nodes)
        
        # 2. Setup Retrievers
        self.text_retriever = self.index.as_retriever(similarity_top_k=5)
        # TODO: wire up pure entity retriever if we have separate entity embeddings access
        
        self.dual_retriever = DualAnchorRetriever(self.text_retriever)
        
        # 3. Setup PostProcessors
        self.kg_post = KGRetrievePostProcessor(
            storage=storage,
            initial_chunks=self.chunks_map
        )
        # self.filter_post = GraphFilterPostProcessor(storage=storage) # Optional reranker
        
        # 4. Synthesizer
        self.synthesizer = get_response_synthesizer(response_mode="compact")
        
    def query(self, question: str):
        # Assemble Engine
        engine = RetrieverQueryEngine(
            retriever=self.dual_retriever,
            response_synthesizer=self.synthesizer,
            node_postprocessors=[self.kg_post]
        )
        
        response = engine.query(question)
        return {
            "answer": str(response),
            "source_nodes": [n.node.id_ for n in response.source_nodes]
        }
