"""
HuggingFace Embedding Service
用于调用 HuggingFace 上开源 embedding 模型
"""
from typing import List
from transformers import AutoTokenizer, AutoModel
import torch

class HFEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings.cpu().tolist()

# 用法示例
# embedder = HFEmbedder()
# embeddings = embedder.embed(["文本1", "文本2"])
