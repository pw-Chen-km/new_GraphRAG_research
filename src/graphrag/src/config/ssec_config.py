from pydantic import BaseModel, Field

class SSECConfig(BaseModel):
    """Configuration for Semantic-Structural Entity Convergence."""
    
    # Embedding Models
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Retrieval
    top_k_candidates: int = 10
    
    # Hybrid Search Weights
    # weight for name similarity (alpha), (1-alpha) for description
    alpha: float = 0.4 
    
    # --- Adaptive Thresholding (New) ---
    # Merge if sim > mean + k_merge * std
    dynamic_merge_k: float = 1.0
    # LLM Call if sim > mean + k_llm * std
    dynamic_llm_k: float = 1.0
    
    # Description Adaptive Thresholds
    dynamic_desc_k: float = 1.0 
    
    # Base floors
    base_merge_threshold: float = 0.85
    base_llm_threshold: float = 0.40
    
    # Description floor for Auto-Merge (Green Zone) - DEPRECATED
    green_zone_desc_threshold: float = 0.80

    # Case 2: Reject (Apple Problem)
    reject_name_sim_threshold: float = 0.95
    reject_struct_sim_threshold: float = 0.05

ssec_config = SSECConfig()
