"""
Gemini Provider
"""
import asyncio
import json
from typing import Dict, List, Optional, Tuple
import google.generativeai as genai

from src.config.llm_config import LLMConfig
from src.core.common.constants import USE_CONFIG_TIMEOUT
from src.core.common.logger import log_llm_stream, logger
from src.core.provider.base_llm import BaseLLM

def _chunk_text(chunk) -> str:
    try:
        if getattr(chunk, "text", None):
            return chunk.text
    except Exception:
        pass
    return ""

def _combine_generation_config(config: LLMConfig, max_tokens: Optional[int]) -> Dict:
    generation_config = {
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_output_tokens": config.max_token or 8192,
    }
    if config.top_k:
        generation_config["top_k"] = config.top_k
    return generation_config

def _prepare_prompt(messages: List[Dict[str, str]]) -> Tuple[Optional[str], List[Dict]]:
    system_messages: List[str] = []
    contents: List[Dict] = []

    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system":
            system_messages.append(content)
            continue

        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": content}]})

    system_instruction = "\n\n".join(system_messages) if system_messages else None
    return system_instruction, contents

class GeminiLLM(BaseLLM):
    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model or "gemini-1.5-pro"
        
        client_options = None
        if config.base_url:
            client_options = {"api_endpoint": config.base_url}

        genai.configure(api_key=config.api_key, client_options=client_options)

    async def _achat_completion(
        self,
        messages: List[Dict],
        timeout: int = USE_CONFIG_TIMEOUT,
    ) -> Dict:
        text, _ = await self._generate_response(messages, stream=False, timeout=timeout)
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": text,
                }
            }]
        }

    async def _achat_completion_stream(
        self,
        messages: List[Dict],
        timeout: int = USE_CONFIG_TIMEOUT,
        max_tokens: Optional[int] = None,
    ) -> str:
        text, _ = await self._generate_response(messages, stream=True, timeout=timeout, max_tokens=max_tokens)
        return text

    async def _generate_response(
        self,
        messages: List[Dict],
        stream: bool,
        timeout: int,
        max_tokens: Optional[int] = None,
        schema: Optional[Dict] = None,
    ) -> Tuple[str, Optional[Dict[str, int]]]:
        system_instruction, contents = _prepare_prompt(messages)
        generation_config = _combine_generation_config(self.config, max_tokens)

        if not contents:
            contents = [{"role": "user", "parts": [{"text": ""}]}]

        def _run_generation() -> Tuple[str, Optional[Dict[str, int]]]:
            model_kwargs = {
                "model_name": self.model,
                "generation_config": generation_config,
            }
            if system_instruction:
                model_kwargs["system_instruction"] = system_instruction

            model = genai.GenerativeModel(**model_kwargs)

            if stream:
                try:
                    response_stream = model.generate_content(contents, stream=True)
                except Exception as exc:
                    logger.exception("Gemini streaming generation failed: %s", exc)
                    raise
                full_text_parts: List[str] = []
                for chunk in response_stream:
                    chunk_text = _chunk_text(chunk)
                    if chunk_text:
                        log_llm_stream(chunk_text)
                        full_text_parts.append(chunk_text)
                log_llm_stream("\n")
                return "".join(full_text_parts), None

            safety_settings = {
                genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
            }

            try:
                if schema:
                    generation_config["response_mime_type"] = "application/json"
                    generation_config["response_schema"] = schema
                    model_kwargs["generation_config"] = generation_config
                    model = genai.GenerativeModel(**model_kwargs)
                    response = model.generate_content(contents, safety_settings=safety_settings)
                else:
                    response = model.generate_content(contents, safety_settings=safety_settings)
            except Exception as exc:
                logger.exception("Gemini generation failed: %s", exc)
                raise

            try:
                text = _chunk_text(response) or response.text
            except Exception as e:
                logger.warning(f"Gemini response.text failed: {e}")
                text = ""
            return text, None

        timeout_seconds = self.get_timeout(timeout)
        text, usage = await asyncio.wait_for(asyncio.to_thread(_run_generation), timeout_seconds)
        return text, usage

    async def embed(self, text: str) -> List[float]:
        """
        Generate embedding for the given text.
        """
        try:
            result = await asyncio.to_thread(
                genai.embed_content,
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return []
