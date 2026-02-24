"""
Gemini API Provider for GraphRAG
Supports Google's Gemini models through their API
"""
from __future__ import annotations

import asyncio
from typing import Optional, Union
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from tenacity import (
    after_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from Config.LLMConfig import LLMConfig, LLMType
from Core.Common.Constants import USE_CONFIG_TIMEOUT
from Core.Common.Logger import logger
from Core.Provider.BaseLLM import BaseLLM
from Core.Provider.LLMProviderRegister import register_provider
from Core.Common.Utils import log_and_reraise, prase_json_from_response
from Core.Common.CostManager import CostManager
from openai.types import CompletionUsage


@register_provider([LLMType.GEMINI])
class GeminiLLM(BaseLLM):
    """Gemini API Provider"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._init_client()
        self.auto_max_tokens = False
        self.cost_manager: Optional[CostManager] = None
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        
    def _init_client(self):
        """Initialize Gemini client"""
        genai.configure(api_key=self.config.api_key)
        self.model = self.config.model or "gemini-pro"
        self.pricing_plan = self.config.pricing_plan or self.model
        self.client = genai.GenerativeModel(self.model)
        
    def _format_messages_for_gemini(self, messages: list[dict]) -> tuple[str, list]:
        """
        Convert OpenAI-style messages to Gemini format
        Returns: (system_prompt, chat_history)
        """
        system_prompt = ""
        chat_history = []
        
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            if role == "system":
                system_prompt = content
            elif role == "user":
                chat_history.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                chat_history.append({"role": "model", "parts": [content]})
                
        return system_prompt, chat_history
    
    def _get_generation_config(self, max_tokens: Optional[int] = None) -> GenerationConfig:
        """Create Gemini generation configuration"""
        config_dict = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        
        if self.config.top_k > 0:
            config_dict["top_k"] = self.config.top_k
            
        if max_tokens is not None:
            config_dict["max_output_tokens"] = max_tokens
        elif self.config.max_token:
            config_dict["max_output_tokens"] = self.config.max_token
            
        return GenerationConfig(**config_dict)
    
    async def _achat_completion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens=None) -> str:
        """Async chat completion for Gemini"""
        system_prompt, chat_history = self._format_messages_for_gemini(messages)
        
        # Reinitialize model with system instruction if provided
        if system_prompt:
            model = genai.GenerativeModel(
                self.model,
                system_instruction=system_prompt
            )
        else:
            model = self.client
            
        generation_config = self._get_generation_config(max_tokens)
        
        try:
            # Get the last user message
            user_message = chat_history[-1]["parts"][0] if chat_history else ""
            
            # Create chat with history (excluding last message)
            if len(chat_history) > 1:
                chat = model.start_chat(history=chat_history[:-1])
                response = await asyncio.to_thread(
                    chat.send_message,
                    user_message,
                    generation_config=generation_config
                )
            else:
                response = await asyncio.to_thread(
                    model.generate_content,
                    user_message,
                    generation_config=generation_config
                )
            
            # Extract text; handle cases where Gemini returns finish_reason=RECITATION (4)
            finish_reason = None
            try:
                finish_reason = response.candidates[0].finish_reason if getattr(response, "candidates", None) else None
            except Exception:
                pass

            if finish_reason == 4:
                # Recitation blocked: no text parts returned. Treat as empty to continue pipeline.
                logger.warning("Gemini returned finish_reason=4 (recitation); skipping content for this call")
                response_text = ""
            else:
                # Normal path; may still raise if parts are missing
                response_text = response.text if hasattr(response, "text") else ""
            
            # Calculate usage
            try:
                usage = CompletionUsage(
                    prompt_tokens=response.usage_metadata.prompt_token_count if hasattr(response, 'usage_metadata') else 0,
                    completion_tokens=response.usage_metadata.candidates_token_count if hasattr(response, 'usage_metadata') else 0,
                    total_tokens=response.usage_metadata.total_token_count if hasattr(response, 'usage_metadata') else 0
                )
            except:
                # Fallback if usage metadata not available
                usage = self._calc_usage(messages, response_text)
                
            self._update_costs(usage)
            return response_text
            
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise
    
    async def _achat_completion_stream(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens=None) -> str:
        """Streaming chat completion for Gemini"""
        system_prompt, chat_history = self._format_messages_for_gemini(messages)
        
        if system_prompt:
            model = genai.GenerativeModel(
                self.model,
                system_instruction=system_prompt
            )
        else:
            model = self.client
            
        generation_config = self._get_generation_config(max_tokens)
        
        try:
            user_message = chat_history[-1]["parts"][0] if chat_history else ""
            
            collected_messages = []
            
            # Stream response
            if len(chat_history) > 1:
                chat = model.start_chat(history=chat_history[:-1])
                response = await asyncio.to_thread(
                    chat.send_message,
                    user_message,
                    generation_config=generation_config,
                    stream=True
                )
            else:
                response = await asyncio.to_thread(
                    model.generate_content,
                    user_message,
                    generation_config=generation_config,
                    stream=True
                )
            
            # Collect streaming chunks
            for chunk in response:
                if chunk.text:
                    collected_messages.append(chunk.text)
                    print(chunk.text, end="", flush=True)
            
            print()  # New line after streaming
            
            full_reply = "".join(collected_messages)
            usage = self._calc_usage(messages, full_reply)
            self._update_costs(usage)
            
            return full_reply
            
        except Exception as e:
            logger.error(f"Gemini streaming error: {e}")
            raise
    
    def _calc_usage(self, messages: list[dict], rsp: str) -> CompletionUsage:
        """Calculate token usage estimation"""
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        
        if not self.config.calc_usage:
            return usage
        
        try:
            # Rough estimation (Gemini uses similar tokenization to GPT)
            prompt_text = " ".join([m.get("content", "") for m in messages])
            usage.prompt_tokens = len(prompt_text.split()) * 1.3  # Rough estimate
            usage.completion_tokens = len(rsp.split()) * 1.3
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        except Exception as e:
            logger.warning(f"Usage calculation failed: {e}")
            
        return usage
    
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        after=after_log(logger, logger.level("WARNING").name),
        retry=retry_if_exception_type(Exception),
        retry_error_callback=log_and_reraise,
    )
    async def acompletion_text(
        self, 
        messages: list[dict], 
        stream=False, 
        timeout=USE_CONFIG_TIMEOUT, 
        max_tokens=None,
        format="text"
    ) -> Union[str, dict]:
        """Main completion method"""
        if stream:
            response_text = await self._achat_completion_stream(messages, timeout=timeout, max_tokens=max_tokens)
        else:
            response_text = await self._achat_completion(messages, timeout=self.get_timeout(timeout), max_tokens=max_tokens)
        
        if format == "json":
            try:
                result = prase_json_from_response(response_text)
                if not isinstance(result, dict):
                    logger.warning(f'JSON parsing returned non-dict: {type(result)}')
                    return {}
                return result
            except Exception as e:
                logger.error(f'JSON parsing error: {e}')
                return {}
                
        return response_text
    
    async def acompletion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT):
        """Async completion wrapper"""
        return await self._achat_completion(messages, timeout=self.get_timeout(timeout))
    
    def get_choice_text(self, rsp) -> str:
        """Extract text from response"""
        return rsp if isinstance(rsp, str) else str(rsp)
    
    def get_timeout(self, timeout=USE_CONFIG_TIMEOUT) -> int:
        """Get timeout value"""
        if timeout == USE_CONFIG_TIMEOUT:
            return self.config.timeout
        return timeout
