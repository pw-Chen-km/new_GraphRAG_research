
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import torch

try:
    print("Attempting to load BAAI/bge-m3...")
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-m3",
        trust_remote_code=True,
        device="cuda:0",
        model_kwargs={"use_safetensors": True}
    )
    print("Success!")
except Exception as e:
    print(f"Failed: {e}")
