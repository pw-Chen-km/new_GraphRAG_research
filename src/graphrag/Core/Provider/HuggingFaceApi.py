from __future__ import annotations
import traceback
import asyncio
import logging
import torch
from functools import partial
from Core.Provider.BaseLLM import BaseLLM
from Config.LLMConfig import LLMConfig, LLMType
from Core.Provider.LLMProviderRegister import register_provider
from Core.Common.Logger import logger

@register_provider(LLMType.HUGGINGFACE)
class HuggingFaceLLM(BaseLLM):
    def __init__(self, config: LLMConfig):
        self.config = config
        self.model_name = config.model
        self._pipe = None
        self._tokenizer = None
        self._model = None
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        self._load_model()

    def _load_model(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            logger.info(f"Loading tokenizer: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            
            logger.info(f"Loading model with Flash Attention 2: {self.model_name}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
                trust_remote_code=True,
            )
            
            logger.info(f"Model loaded successfully. Device map: {self._model.hf_device_map}")
            
        except Exception as e:
            logger.error(f"Failed to load HuggingFace model: {e}")
            traceback.print_exc()
            raise e

    async def _achat_completion(self, messages: list[dict], timeout=None, **kwargs) -> dict:
        """
        Wrap the sync model.generate logic in run_in_executor
        """
        async with self.semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._sync_generate, messages)

    def _sync_generate(self, messages: list[dict]) -> dict:
        try:
            # 1. Strict Sanitization
            clean_messages = []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "user"))
                content = str(m.get("content", ""))
                clean_messages.append({"role": role, "content": content})

            if not clean_messages:
                clean_messages = [{"role": "user", "content": "Hello"}]

            # 2. Step 1: Render prompt
            # For Qwen2.5-VL, processor.apply_chat_template works similarly
            rendered_prompt = self._tokenizer.apply_chat_template(
                clean_messages,
                add_generation_prompt=True,
                tokenize=False
            )
            
            final_prompt = str(rendered_prompt)

            # 2. Step 2: Tokenize
            model_inputs = self._tokenizer(
                final_prompt,
                return_tensors="pt"
            ).to(self._model.device)
            
            # 3. Generate
            generated_ids = self._model.generate(
                **model_inputs,
                max_new_tokens=4096,
                temperature=self.config.temperature if self.config.temperature > 0 else 0.1,
                top_p=self.config.top_p,
                do_sample=True if self.config.temperature > 0 else False
            )
            
            # 4. Decode Response (skip prompt tokens)
            prompt_len = model_inputs["input_ids"].shape[-1]
            response_text = self._tokenizer.decode(generated_ids[0][prompt_len:], skip_special_tokens=True)
            
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": response_text
                    }
                }],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": len(generated_ids[0]) - prompt_len,
                    "total_tokens": len(generated_ids[0])
                }
            }
            
        except Exception as e:
            logger.error(f"HF Generation failed: {e}")
            raise e

    async def _achat_completion_stream(self, messages: list[dict], timeout: int = None, **kwargs) -> str:
        # Not implementing stream for now
        resp = await self._achat_completion(messages, timeout, **kwargs)
        return resp["choices"][0]["message"]["content"]
    
    async def acompletion(self, messages: list[dict], timeout=None, **kwargs):
        return await self._achat_completion(messages, timeout, **kwargs)
