import asyncio
from typing import List, Dict, Any, Set
from src.core.common.logger import logger
from src.core.retrieval.vector_store import SimpleVectorStore
from src.core.graph.storage import NetworkXStorage
from src.core.provider.base_llm import BaseLLM

class KG2RAGRetriever:
    def __init__(
        self,
        llm: BaseLLM,
        vector_store: SimpleVectorStore,
        graph_storage: NetworkXStorage
    ):
        self.llm = llm
        self.vector_store = vector_store
        self.graph_storage = graph_storage

    async def retrieve(self, query: str, top_k: int = 5) -> str:
        """
        Retrieve context for the query using KG2RAG method (Optimized).
        1. Semantic Search -> Seed Chunks
        2. Fast Entity Lookup (O(1))
        3. Guided Expansion (Pruning)
        4. Context Reranking
        """
        # 1. Semantic Search
        query_embedding = await self.llm.embed(query)
        if not query_embedding:
            logger.warning("Failed to generate query embedding")
            return ""
            
        # Get more candidates initially for reranking later
        semantic_results = self.vector_store.similarity_search(query_embedding, k=top_k * 2)
        
        seed_chunk_ids = set()
        chunk_content_map = {} # Cache content
        seed_entities = set()
        
        for metadata, score in semantic_results:
            chunk_id = metadata.get("chunk_id")
            if chunk_id:
                seed_chunk_ids.add(chunk_id)
                chunk_content_map[chunk_id] = metadata.get("content", "")
                # 2. Fast Entity Lookup (O(1))
                ents = metadata.get("entities", [])
                seed_entities.update(ents)
                
        logger.info(f"Found {len(seed_chunk_ids)} seed chunks and {len(seed_entities)} seed entities")
        
        # 3. Guided Expansion & Pruning
        # Instead of getting all neighbors, we filter them.
        # Simple heuristic: prioritize neighbors that are also in seed_entities (clique)
        # or neighbors that have high degree (hubs) or specific relation types.
        # For this implementation, we'll use a simple "Top-K Neighbors" approach.
        # Ideally, we'd compute relevance score (Cosine(Query, Neighbor)).
        # Since we don't have neighbor embeddings pre-computed, we'll use a simpler heuristic:
        # Limit expansion to K neighbors per entity to prevent explosion.
        
        expanded_chunk_ids = set()
        MAX_NEIGHBORS = 5
        
        for entity in seed_entities:
            if not await self.graph_storage.has_node(entity):
                continue
                
            # Get neighbors
            neighbors = list(self.graph_storage.graph.neighbors(entity))
            
            # Pruning: If too many neighbors, how to select?
            # Random for now, or first K. 
            # Improvement: If we had edge weights, sort by weight.
            # Current schema has weight in Relationship, but graph edge data might just be dict.
            # Let's check if we can sort by weight if available.
            
            scored_neighbors = []
            for n in neighbors:
                edge_data = self.graph_storage.graph.get_edge_data(entity, n)
                weight = edge_data.get("weight", 1.0) if edge_data else 1.0
                scored_neighbors.append((n, weight))
            
            # Sort by weight descending
            scored_neighbors.sort(key=lambda x: x[1], reverse=True)
            
            selected_neighbors = [n for n, w in scored_neighbors[:MAX_NEIGHBORS]]
            
            for neighbor in selected_neighbors:
                neighbor_data = await self.graph_storage.get_node(neighbor)
                if neighbor_data:
                    neighbor_sources = neighbor_data.get("source_ids", [])
                    for src_id in neighbor_sources:
                        if src_id not in seed_chunk_ids:
                            expanded_chunk_ids.add(src_id)
                            
        logger.info(f"Expanded to {len(expanded_chunk_ids)} additional chunks via guided expansion")
        
        # 4. Context Reranking
        # We have seed_chunk_ids and expanded_chunk_ids.
        # We need to fetch content for expanded chunks.
        # In this simple vector store, we can't O(1) fetch by ID easily without a separate index.
        # But we can iterate metadata (fast enough for small scale) or rely on the fact 
        # that we might have missed them in top-k but they exist in store.
        
        # Let's gather all candidate chunks
        all_candidate_ids = seed_chunk_ids.union(expanded_chunk_ids)
        
        # Fetch content (inefficient scan, but acceptable for prototype)
        # Optimization: VectorStore could have a dict index.
        for meta in self.vector_store.metadata:
            cid = meta.get("chunk_id")
            if cid in expanded_chunk_ids and cid not in chunk_content_map:
                chunk_content_map[cid] = meta.get("content", "")
                
        candidate_chunks = []
        for cid in all_candidate_ids:
            if cid in chunk_content_map:
                candidate_chunks.append(chunk_content_map[cid])
                
        # Rerank candidates against query
        # We use the vector store's similarity logic (cosine)
        # We need embeddings for these chunks. 
        # They are in vector_store.vectors but mapped by index.
        # We need to map chunk_id -> embedding index.
        
        chunk_id_to_index = {m.get("chunk_id"): i for i, m in enumerate(self.vector_store.metadata)}
        
        candidate_indices = [chunk_id_to_index[cid] for cid in all_candidate_ids if cid in chunk_id_to_index]
        
        if not candidate_indices:
            return ""
            
        # Extract vectors for candidates
        candidate_vectors = [self.vector_store.vectors[i] for i in candidate_indices]
        
        # Compute similarity
        import numpy as np
        # Ensure matrix is built
        self.vector_store._build_matrix()
        
        # We can reuse the internal matrix but slicing it is easier logic
        # But wait, SimpleVectorStore already has normalized matrix.
        # Let's just use dot product with query_embedding (normalized)
        
        query_vec = np.array(query_embedding)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
            
        # Manual cosine sim for candidates
        # candidate_vectors might not be normalized if we just took them from list
        # But _build_matrix normalizes self._matrix. 
        # Let's use self._matrix rows.
        
        scores = []
        for idx in candidate_indices:
            vec = self.vector_store._matrix[idx]
            score = np.dot(vec, query_vec)
            scores.append((idx, score))
            
        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Take top K final chunks
        final_indices = [idx for idx, score in scores[:top_k]]
        
        final_context_chunks = [self.vector_store.metadata[idx].get("content") for idx in final_indices]
        
        return "\n\n".join(final_context_chunks)

    async def query(self, query: str) -> str:
        context = await self.retrieve(query)
        if not context:
            return "No relevant information found."
            
        prompt = f"""Answer the question based on the following context:
        
Context:
{context}

Question: {query}

Answer:"""
        
        response = await self.llm.aask(prompt)
        return response
