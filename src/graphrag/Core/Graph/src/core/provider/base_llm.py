"""
Base LLM Provider
"""
import json
from abc import ABC, abstractmethod
from typing import Optional, Union, Dict, List

from src.config.llm_config import LLMConfig
from src.core.common.logger import logger
from src.core.common.constants import USE_CONFIG_TIMEOUT, LLM_API_TIMEOUT

class BaseLLM(ABC):
    """LLM API abstract class"""

    config: LLMConfig
    use_system_prompt: bool = True
    system_prompt = "You are a helpful assistant."

    def __init__(self, config: LLMConfig):
        self.config = config

    def _user_msg(self, msg: str) -> Dict[str, str]:
        return {"role": "user", "content": msg}

    def _assistant_msg(self, msg: str) -> Dict[str, str]:
        return {"role": "assistant", "content": msg}

    def _system_msg(self, msg: str) -> Dict[str, str]:
        return {"role": "system", "content": msg}

    def _system_msgs(self, msgs: list[str]) -> list[Dict[str, str]]:
        return [self._system_msg(msg) for msg in msgs]

    def _default_system_msg(self):
        return self._system_msg(self.system_prompt)

    async def aask(
        self,
        msg: Union[str, list[dict[str, str]]],
        system_msgs: Optional[list[str]] = None,
        format_msgs: Optional[list[dict[str, str]]] = None,
        timeout=USE_CONFIG_TIMEOUT,
        stream=None,
        max_tokens = None,
        format = "text",
        schema: Optional[dict] = None,
    ) -> str:
        if system_msgs:
            message = self._system_msgs(system_msgs)
        else:
            message = [self._default_system_msg()]
        if not self.use_system_prompt:
            message = []
        if format_msgs:
            message.extend(format_msgs)
        if isinstance(msg, str):
            message.append(self._user_msg(msg))
        else:
            message.extend(msg)
        
        return await self.acompletion_text(message, stream=stream, timeout=self.get_timeout(timeout), max_tokens=max_tokens, format=format, schema=schema)

    @abstractmethod
    async def _achat_completion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT):
        pass

    @abstractmethod
    async def _achat_completion_stream(self, messages: list[dict], timeout: int = USE_CONFIG_TIMEOUT, max_tokens: int = None) -> str:
        pass

    async def acompletion_text(
        self, messages: list[dict], stream: bool = False, timeout: int = USE_CONFIG_TIMEOUT, max_tokens = None, format = "text", schema: Optional[dict] = None
    ) -> str:
        if stream:
            return await self._achat_completion_stream(messages, timeout=self.get_timeout(timeout), max_tokens=max_tokens)
        
        # For Gemini schema support, we pass schema down
        if schema and hasattr(self, '_generate_response'):
             text, _ = await self._generate_response(messages, stream=False, timeout=self.get_timeout(timeout), max_tokens=max_tokens, schema=schema)
             return text
             
        resp = await self._achat_completion(messages, timeout=self.get_timeout(timeout))
        return self.get_choice_text(resp)

    def get_choice_text(self, rsp: dict) -> str:
        return rsp.get("choices")[0]["message"]["content"]

    def get_timeout(self, timeout: int) -> int:
        return timeout or self.config.timeout or LLM_API_TIMEOUT
