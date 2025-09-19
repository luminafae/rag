"""
火山引擎 Embedding Service
用于调用火山引擎 embedding 模型，支持批量处理和异常捕获
"""
import requests
from typing import List, Optional
import logging

class VolcEngineEmbedder:
    
    def __init__(self, api_key: str, api_url: str, model_id: str, timeout: int = 10):
        self.api_key = api_key
        self.api_url = api_url
        self.model_id = model_id  
        self.timeout = timeout
        self.logger = logging.getLogger("VolcEngineEmbedder")

    def embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        if not texts:
            self.logger.warning("输入文本为空")
            return None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
       
        payload = {
            "model": self.model_id,
            "texts": texts
        }
        try:
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            if "embeddings" in data:
                return data["embeddings"]
            else:
                self.logger.error(f"返回结果缺少embeddings字段: {data}")
                return None
        except requests.RequestException as e:
            self.logger.error(f"火山引擎请求失败: {e}")
            return None

# 用法示例（包含模型ID）
# embedder = VolcEngineEmbedder(
#     api_key="your-key",
#     api_url="https://api.volcengine.com/embedding",
#     model_id="text-embedding-v1"  # 具体模型ID需参考火山引擎官方文档
# )
# embeddings = embedder.embed(["文本1", "文本2"