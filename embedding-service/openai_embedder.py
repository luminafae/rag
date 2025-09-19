"""
OpenAI Embedding Service
用于调用 OpenAI 系列模型生成嵌入
"""
import openai
from typing import List

class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        openai.api_key = api_key
        self.model = model

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = openai.Embedding.create(input=texts, model=self.model)
        return [item['embedding'] for item in response['data']]

# 用法示例
# embedder = OpenAIEmbedder(api_key="sk-xxx")
# embeddings = embedder.embed(["文本1", "文本2"])
