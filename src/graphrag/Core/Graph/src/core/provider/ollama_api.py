"""
Ollama Provider with Local Embedding (sentence-transformers)
"""
import asyncio
import json
import logging
import time
from typing import Dict, List, Optional, Tuple, Any

# Local Embedding
from sentence_transformers import SentenceTransformer

# Ollama Client
try:
    from ollama import AsyncClient
except ImportError:
    AsyncClient = None

from src.config.llm_config import LLMConfig
from src.core.common.constants import USE_CONFIG_TIMEOUT
from src.core.common.logger import log_llm_stream, logger
from src.core.provider.base_llm import BaseLLM

# Global Embedding Model Cache to avoid reloading
_EMBEDDING_MODEL = None

def get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        logger.info(f"Loading local embedding model: {model_name}...")
        _EMBEDDING_MODEL = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL

class OllamaLLM(BaseLLM):
    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model or "deepseek-r1:8b"
        
        # Support multiple base URLs for load balancing
        base_urls = (config.base_url or "http://localhost:11434").split(",")
        self.base_urls = [url.strip() for url in base_urls if url.strip()]
        
        if AsyncClient is None:
            raise ImportError("Please install ollama python client: pip install ollama")
            
        # Create a client for each URL
        self.clients = [AsyncClient(host=url) for url in self.base_urls]
        self._client_index = 0
        self._lock = asyncio.Lock()
        
        logger.info(f"Ollama initialized with {len(self.clients)} instances: {self.base_urls}")
        
        # Initialize embedding model immediately
        self.embedding_model_name = "all-MiniLM-L6-v2" # Hardcoded per user request, or could be in config
        get_embedding_model(self.embedding_model_name)

    def _get_next_client(self):
        # Round-robin client selection
        # Simple non-atomic increment is fine for this use case, but let's be safe-ish
        # Actually in async, we don't have thread race conditions, but we might have task race conditions.
        # Simple integer operation is atomic enough for Python GIL, but let's just rotate.
        idx = self._client_index
        self._client_index = (idx + 1) % len(self.clients)
        return self.clients[idx]

    async def _achat_completion(
        self,
        messages: List[Dict],
        timeout: int = USE_CONFIG_TIMEOUT,
    ) -> Dict:
        """
        Non-streaming chat completion
        """
        start_time = time.time()
        try:
            client = self._get_next_client()
            logger.info(f"Sending request to Ollama for model {self.model}...")
            response = await asyncio.wait_for(
                client.chat(
                    model=self.model,
                    messages=messages,
                    stream=False,
                    options={
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "num_predict": self.config.max_token, # Ollama uses num_predict for max tokens
                    }
                ),
                timeout=self.get_timeout(timeout)
            )
            
            latency = time.time() - start_time
            content = response.get('message', {}).get('content', '')
            logger.info(f"Ollama response received in {latency:.2f}s. Content length: {len(content)}")
            
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": content,
                    }
                }],
                "usage": {
                    "prompt_tokens": response.get('prompt_eval_count', 0),
                    "completion_tokens": response.get('eval_count', 0),
                    "total_tokens": response.get('prompt_eval_count', 0) + response.get('eval_count', 0)
                }
            }
        except asyncio.TimeoutError:
            logger.error(f"Ollama request timed out after {timeout}s")
            raise
        except Exception as e:
            logger.exception(f"Ollama completion failed: {e}")
            raise

    async def _achat_completion_stream(
        self,
        messages: List[Dict],
        timeout: int = USE_CONFIG_TIMEOUT,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Streaming chat completion
        """
        try:
            # Note: asyncio.wait_for might be tricky with async generators
            # For simplicity, we apply timeout to the connection/first byte implicitly via library defaults 
            # or wrap the iteration. Here we'll just iterate.
            
            client = self._get_next_client()
            stream = await client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "num_predict": max_tokens or self.config.max_token,
                }
            )
            
            full_text = []
            
            async for chunk in stream:
                content = chunk.get('message', {}).get('content', '')
                if content:
                    log_llm_stream(content)
                    full_text.append(content)
            
            log_llm_stream("\n")
            return "".join(full_text)
            
        except Exception as e:
            logger.exception(f"Ollama streaming failed: {e}")
            raise

    async def embed(self, text: str) -> List[float]:
        """
        Generate embedding using local sentence-transformers
        """
        try:
            model = get_embedding_model(self.embedding_model_name)
            # Run blocking CPU operation in thread pool
            embedding = await asyncio.to_thread(model.encode, text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Local embedding failed: {e}")
            return []

