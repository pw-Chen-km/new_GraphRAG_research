
import traceback
import asyncio
import logging
import torch
from functools import partial
from src.core.provider.base_llm import BaseLLM
from src.config.llm_config import LLMConfig

logger = logging.getLogger("HuggingFaceLLM")

class HuggingFaceLLM(BaseLLM):
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self.config = config
        self.model_name = config.model  # e.g. "Qwen/Qwen3-14B" (user provided) or "Qwen/Qwen2.5-14B-Instruct" 
        self._pipe = None
        self._tokenizer = None
        self._model = None
        
        # Concurrency control
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        
        self._load_model()

    def _load_model(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
            
            # Configure 4-bit quantization
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )
            
            logger.info(f"Loading tokenizer: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            
            logger.info(f"Loading model in 4-bit: {self.model_name}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="cuda",
                quantization_config=bnb_config,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            logger.info(f"Model loaded successfully on device: {self._model.device}")
            
        except Exception as e:
            logger.error(f"Failed to load HuggingFace model: {e}")
            traceback.print_exc()
            raise e

    async def _achat_completion(self, messages: list[dict], timeout: int = 600) -> dict:
        """
        Wrap the sync model.generate logic in run_in_executor
        """
        async with self._semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._sync_generate, messages)

    def _sync_generate(self, messages: list[dict]) -> dict:
        try:
            # 1. Strict Sanitization: Ensure all messages are plain dicts with string content
            # This prevents TypeError in the Rust-based fast tokenizer
            clean_messages = []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "user"))
                content = str(m.get("content", ""))
                clean_messages.append({"role": role, "content": content})

            if not clean_messages:
                clean_messages = [{"role": "user", "content": "Hello"}]

            # 2. Step 1: Render prompt to raw string
            rendered_prompt = self._tokenizer.apply_chat_template(
                clean_messages,
                add_generation_prompt=True,
                tokenize=False
            )
            
            # Ensure we have a primitive string to satisfy Rust backend
            final_prompt = str(rendered_prompt)

            # 2. Step 2: Tokenize the raw string directly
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

    async def _achat_completion_stream(self, messages: list[dict], timeout: int = 600, max_tokens: int = None) -> str:
        # Not implementing stream for now
        resp = await self._achat_completion(messages, timeout)
        return resp["choices"][0]["message"]["content"]
