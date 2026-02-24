"""
Base Graph Class
"""
from abc import ABC, abstractmethod
from typing import List, Any
from src.config.llm_config import LLMConfig
from src.core.provider.base_llm import BaseLLM
from src.core.common.schema import Entity, Relationship

class BaseGraph(ABC):
    def __init__(self, config: LLMConfig, llm: BaseLLM):
        self.config = config
        self.llm = llm

    @abstractmethod
    async def _extract_records_from_chunk(self, chunk: Any):
        pass

    @abstractmethod
    async def _build_graph(self, chunk_list: List[Any]):
        pass
