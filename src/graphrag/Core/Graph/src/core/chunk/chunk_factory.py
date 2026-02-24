"""
Chunking Factory
"""
from typing import Any, Callable, Optional, List
from collections import defaultdict
from src.core.common.schema import TextChunk
from src.core.common.utils import truncate_str_by_token_size, encode_string_by_tiktoken

class ChunkingMethodRegistry:
    def __init__(self):
        self._methods: dict[str, Any] = defaultdict(Any)
        self.register_method("chunking_by_token_size", self._chunking_by_token_size)
    
    def register_method(self, method_name: str, method_func: Optional[Callable] = None) -> None:
        self._methods[method_name] = method_func
    
    def get_method(self, method_name: str) -> Optional[Any]:
        return self._methods.get(method_name)

    def _chunking_by_token_size(self, content: str, chunk_token_size=1200, chunk_overlap_token_size=100) -> List[TextChunk]:
        tokens = encode_string_by_tiktoken(content)
        results = []
        for index, start in enumerate(range(0, len(tokens), chunk_token_size - chunk_overlap_token_size)):
            chunk_content = truncate_str_by_token_size(content[start:], chunk_token_size)
            results.append(TextChunk(
                tokens=len(encode_string_by_tiktoken(chunk_content)),
                chunk_id=f"chunk_{index}",
                content=chunk_content,
                doc_id="doc_0",
                index=index
            ))
        return results

CHUNKING_REGISTRY = ChunkingMethodRegistry()

def create_chunk_method(method_name: str) -> Optional[Any]:
    return CHUNKING_REGISTRY.get_method(method_name)
