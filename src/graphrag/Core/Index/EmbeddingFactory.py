"""
RAG Embedding Factory Module

This module provides a factory for creating different types of embedding models
for RAG (Retrieval-Augmented Generation) systems. It supports various embedding
providers including OpenAI, Ollama, and HuggingFace models.

Reference: https://github.com/geekan/MetaGPT/blob/main/metagpt/rag/factories/embedding.py
"""

from __future__ import annotations

from typing import Any, Optional

from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding

try:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError:
    print("HuggingFaceEmbedding not found, please install it by `pip install huggingface_hub`")
    HuggingFaceEmbedding = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None
from Config.EmbConfig import EmbeddingType
from Config.LLMConfig import LLMType
from Core.Common.BaseFactory import GenericFactory
from Option.merged_config import MergedConfig as Config


class RAGEmbeddingFactory(GenericFactory):
    """
    Factory for creating LlamaIndex embedding models with MetaGPT's embedding configuration.
    
    This factory provides a centralized way to instantiate various embedding models
    based on configuration parameters, supporting different embedding providers
    and model types.
    """

    def __init__(self):
        """
        Initialize the embedding factory with supported embedding types.
        """
        creators = {
            EmbeddingType.OPENAI: self._create_openai,
            EmbeddingType.OLLAMA: self._create_ollama,
            EmbeddingType.HF: self._create_hf,
            EmbeddingType.GEMINI: self._create_gemini,
        }
        super().__init__(creators)

    def get_rag_embedding(self, key: Optional[EmbeddingType] = None, config: Optional[Config] = None) -> BaseEmbedding:
        """
        Get an embedding model instance based on configuration.
        
        Args:
            key: Embedding type identifier
            config: Configuration object containing embedding parameters
            
        Returns:
            BaseEmbedding instance of the specified type
            
        Raises:
            ValueError: If the embedding type is not supported
        """
        embedding_type = key or self._resolve_embedding_type(config)
        return super().get_instance(embedding_type, config=config)

    @staticmethod
    def _resolve_embedding_type(config: Config) -> EmbeddingType | LLMType:
        """
        Resolve the embedding type from configuration.
        
        If the embedding type is not specified, for backward compatibility,
        it checks if the LLM API type is either OPENAI or AZURE.
        
        Args:
            config: Configuration object
            
        Returns:
            Resolved embedding type
            
        Raises:
            TypeError: If embedding type cannot be resolved
        """
        if config.embedding.api_type:
            return config.embedding.api_type

        raise TypeError("To use RAG, please set your embedding in merged_config.yaml.")

    def _create_openai(self, config: Config) -> OpenAIEmbedding:
        """
        Create an OpenAI embedding model instance.
        
        Args:
            config: Configuration object containing OpenAI parameters
            
        Returns:
            OpenAIEmbedding instance
        """
        params = dict(
            api_key=config.embedding.api_key or config.llm.api_key,
            api_base=config.embedding.base_url or config.llm.base_url,
        )

        self._try_set_model_and_batch_size(params, config)
        return OpenAIEmbedding(**params)

    def _create_ollama(self, config: Config) -> OllamaEmbedding:
        """
        Create an Ollama embedding model instance.
        
        Args:
            config: Configuration object containing Ollama parameters
            
        Returns:
            OllamaEmbedding instance
        """
        params = dict(
            base_url=config.embedding.base_url,
        )

        self._try_set_model_and_batch_size(params, config)
        return OllamaEmbedding(**params)

    def _create_hf(self, config: Config) -> HuggingFaceEmbedding:
        """
        Create a HuggingFace embedding model instance.
        
        Args:
            config: Configuration object containing HuggingFace parameters
            
        Returns:
            HuggingFaceEmbedding instance
            
        Raises:
            ImportError: If HuggingFaceEmbedding is not available
        """
        if HuggingFaceEmbedding is None:
            raise ImportError("HuggingFaceEmbedding not available. Please install huggingface_hub.")
        
        # For huggingface-hub embedding model, we only need to set the model_name
        params = dict(
            model_name=config.embedding.model,
            cache_folder=config.embedding.cache_folder,
            device="cuda:1",  # 使用第二個 GPU
            # Use available GPU devices
            embed_batch_size=config.embedding.embed_batch_size if hasattr(config.embedding, 'embed_batch_size') else 128,
            trust_remote_code=True,
            model_kwargs={"use_safetensors": True},
        )
        
        if config.embedding.cache_folder == "":
            del params["cache_folder"]
            
        return HuggingFaceEmbedding(**params)

    def _create_gemini(self, config: Config) -> BaseEmbedding:
        """Create a Gemini embedding model instance."""
        if genai is None:
            raise ImportError("google-generativeai is not installed. Please install it to use gemini embeddings.")

        class GeminiEmbedding(BaseEmbedding):
            def __init__(self, model: str, api_key: str, task_type: str = "retrieval_document"):
                super().__init__()
                genai.configure(api_key=api_key)
                self.model = model
                self.task_type = task_type

            @property
            def _embed_dim(self) -> int:
                # Gemini embedding dim is 768 for gemini-embedding-001
                return 768

            def _get_query_embedding(self, query: str):
                resp = genai.embed_content(model=self.model, content=query, task_type="retrieval_query")
                return resp["embedding"]

            def _get_text_embedding(self, text: str):
                resp = genai.embed_content(model=self.model, content=text, task_type=self.task_type)
                return resp["embedding"]

            async def _aget_query_embedding(self, query: str):
                return self._get_query_embedding(query)

            def _get_text_embeddings(self, texts):
                return [self._get_text_embedding(t) for t in texts]

        return GeminiEmbedding(
            model=config.embedding.model,
            api_key=config.embedding.api_key,
        )

    @staticmethod
    def _try_set_model_and_batch_size(params: dict, config: Config) -> None:
        """
        Set model name and batch size parameters if specified in config.
        
        Args:
            params: Dictionary of parameters to update
            config: Configuration object containing model parameters
        """
        if config.embedding.model:
            params["model_name"] = config.embedding.model

        if config.embedding.embed_batch_size:
            params["embed_batch_size"] = config.embedding.embed_batch_size

        if config.embedding.dimensions:
            params["dimensions"] = config.embedding.dimensions

    def _raise_for_key(self, key: Any) -> None:
        """
        Raise an error for unsupported embedding types.
        
        Args:
            key: Unsupported embedding type
            
        Raises:
            ValueError: With descriptive error message
        """
        raise ValueError(f"The embedding type is currently not supported: `{type(key)}`, {key}")


# Global factory instance for convenience
get_rag_embedding = RAGEmbeddingFactory().get_rag_embedding