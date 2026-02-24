"""
Configuration for Large Language Model (LLM) settings and API parameters.
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel

class LLMType(Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"

class LLMConfig(BaseModel):
    api_key: str = "sk-"
    api_type: LLMType = LLMType.OLLAMA
    base_url: Optional[str] = None
    model: Optional[str] = None
    
    max_token: int = 4096
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    stream: bool = False
    timeout: int = 600
    max_concurrent: int = 20
    calc_usage: bool = True
    max_gleaning: int = 0
