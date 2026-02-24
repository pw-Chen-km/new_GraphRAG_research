import asyncio
import networkx as nx
from typing import List, Dict, Any, Optional
import os

from src.core.chunk.chunk_factory import create_chunk_method
from src.core.graph.graph_factory import GraphBuilderFactory
from src.core.ssec import SSECPipeline
from src.core.e2m.mrse_partitioner import MrSEPartitioner
from src.core.e2m.structural_hole_detector import StructuralHoleDetector
from src.core.e2m.graph_repairer import GraphRepairer
from src.core.common.schema import TextChunk
from src.core.common.logger import logger
from src.core.ssec.ssec_pipeline import SSECNode

class OptimizedGraphPipeline:
    def __init__(self, llm_client: Any):
        """
        Initialize the optimized graph pipeline.
        Args:
            llm_client: Client for making LLM calls (e.g. GeminiLLM).
        """
        self.llm = llm_client
        self.chunking_method = create_chunk_method("chunking_by_token_size")
        
    async def run(self, document_text: str, doc_id: str = "doc_0", chunk_token_size: int = 1200) -> Dict[str, nx.Graph]:
        """
        Run the full graph optimization pipeline:
        1. Chunking
        2. Naive Graph Construction
        3. SSEC Optimization (Entity Resolution)
        4. Structural Entropy Partitioning (MrSE)
        5. Structural Hole Detection
        6. Graph Repair
        
        Args:
            document_text: The raw text content of the document.
            doc_id: Identifier for the document.
            chunk_token_size: Token size for chunking.
            
        Returns:
            A dictionary containing:
            - "naive": The initial NetworkX graph before optimization.
            - "optimized": The final optimized NetworkX graph.
        """
        logger.info(f"Starting optimized graph pipeline for document: {doc_id}")
        
        # 1. Chunking
        logger.info("Step 1: Chunking...")
        chunks: List[TextChunk] = self.chunking_method(document_text, chunk_token_size=chunk_token_size)
        # Fixup chunks doc_id and title if needed (factory default might be generic)
        for i, chunk in enumerate(chunks):
            chunk.doc_id = doc_id
            chunk.chunk_id = f"{doc_id}##{i}"
            chunk.title = doc_id
            
        logger.info(f"Generated {len(chunks)} chunks.")

        # 2. Naive Graph Construction
        logger.info("Step 2: Building Initial (Naive) Graph...")
        factory = GraphBuilderFactory(self.llm.config, self.llm)
        graph_obj = await factory.create_graph(chunks)
        await graph_obj._build_graph(chunks)
        
        initial_graph = graph_obj._graph.graph
        logger.info(f"Initial graph has {initial_graph.number_of_nodes()} nodes and {initial_graph.number_of_edges()} edges.")
        
        # Keep a copy of the naive graph
        naive_graph = initial_graph.copy()
        
        # 3. SSEC Optimization
        logger.info("Step 3: SSEC Optimization...")
        ssec = SSECPipeline(llm_client=self.llm)
        await ssec.run(initial_graph)
        logger.info(f"Post-SSEC graph has {initial_graph.number_of_nodes()} nodes and {initial_graph.number_of_edges()} edges.")
        
        # 4. Prepare Embeddings for Diagnosis (needed for Structural Hole)
        logger.info("Step 4: Preparing Embedding Context...")
        ssec_nodes = {}
        # Re-wrap nodes to generate embeddings (or reuse if SSEC cached them? SSEC doesn't return the wrapper objs effectively)
        # SSEC modifies the graph in-place, merging nodes. 
        # We need fresh embeddings for the *current* state of the graph.
        for n, data in initial_graph.nodes(data=True):
             ssec_nodes[n] = SSECNode(
                 id=n,
                 name=data.get("entity_name", n),
                 description=data.get("description", ""),
                 neighbors=set()
             )
        ssec._generate_embeddings(ssec_nodes)
        
        node_embeddings = {}
        for nid, node in ssec_nodes.items():
            if node.desc_emb is not None:
                node_embeddings[nid] = node.desc_emb.tolist()
            elif node.name_emb is not None:
                 node_embeddings[nid] = node.name_emb.tolist()
        
        # 5. Structural Entropy Partitioning (MrSE)
        logger.info("Step 5: Structural Entropy Partitioning (MrSE)...")
        partitioner = MrSEPartitioner()
        mrse_tree = partitioner.fit(initial_graph)
        
        # 6. Structural Hole Detection
        logger.info("Step 6: Structural Hole Detection...")
        detector = StructuralHoleDetector(graph_obj._graph)
        holes = await detector.detect(
            mrse_tree, 
            partitioner.node_heights, 
            node_embeddings,
            sim_threshold=0.7 # Less restrictive for detection
        )
        
        if holes:
            logger.info(f"Detected {len(holes)} structural holes.")
            
            # 7. Graph Repair
            logger.info("Step 7: Repairing Graph...")
            chunk_map = {c.chunk_id: c.content for c in chunks}
            repairer = GraphRepairer(self.llm, graph_obj._graph, chunk_map)
            
            # Repair top K holes
            await repairer.repair(holes, top_k=10)
        else:
            logger.info("No structural holes detected.")
            
        logger.info(f"Final optimized graph has {initial_graph.number_of_nodes()} nodes and {initial_graph.number_of_edges()} edges.")
        
        return {
            "naive": naive_graph,
            "optimized": initial_graph
        }
