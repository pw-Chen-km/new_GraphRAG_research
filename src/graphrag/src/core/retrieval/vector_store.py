import numpy as np
from typing import List, Dict, Any, Tuple
from src.core.common.logger import logger

class SimpleVectorStore:
    """
    A simple in-memory vector store using numpy.
    Suitable for small to medium datasets (~10k chunks).
    """
    def __init__(self):
        self.vectors = []
        self.metadata = []
        self._matrix = None

    def add_documents(self, embeddings: List[List[float]], metadata: List[Dict[str, Any]]):
        """
        Add documents to the store.
        
        Args:
            embeddings: List of embedding vectors
            metadata: List of metadata dicts corresponding to embeddings
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata must have the same length")
            
        self.vectors.extend(embeddings)
        self.metadata.extend(metadata)
        
        # Invalidate cache
        self._matrix = None
        logger.info(f"Added {len(embeddings)} documents to vector store. Total: {len(self.vectors)}")

    def _build_matrix(self):
        if self._matrix is None and self.vectors:
            self._matrix = np.array(self.vectors)
            # Normalize for cosine similarity
            norm = np.linalg.norm(self._matrix, axis=1, keepdims=True)
            # Avoid division by zero
            norm[norm == 0] = 1e-10
            self._matrix = self._matrix / norm

    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            
        Returns:
            List of (metadata, score) tuples
        """
        if not self.vectors:
            return []
            
        self._build_matrix()
        
        # Prepare query
        query = np.array(query_embedding)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []
        query = query / query_norm
        
        # Calculate cosine similarity
        scores = np.dot(self._matrix, query)
        
        # Get top k
        if k >= len(scores):
            top_k_indices = np.argsort(scores)[::-1]
        else:
            # efficient top-k
            top_k_indices = np.argpartition(scores, -k)[-k:]
            # sort the top k
            top_k_indices = top_k_indices[np.argsort(scores[top_k_indices])[::-1]]
            
        results = []
        for idx in top_k_indices:
            results.append((self.metadata[idx], float(scores[idx])))
            
        return results
