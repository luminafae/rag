"""
Qdrant 向量数据库存储服务
用于将嵌入后的数据（如 volcengine_embedder.py 结果）存入 Qdrant
"""
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from typing import List, Dict
import uuid

class QdrantVectorService:
    def __init__(self, host: str = "localhost", port: int = 6333, collection_name: str = "rag_chunks"):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        # 可在此处创建 collection（如不存在）
        self._ensure_collection()

    def _ensure_collection(self):
        if self.collection_name not in self.client.get_collections().collections:
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config={"size": 768, "distance": "Cosine"}
            )

    def upsert_embeddings(self, chunks: List[Dict], embeddings: List[List[float]]):
        """
        chunks: [{'chunk_id': str, 'file_id': str, 'content': str, ...}]
        embeddings: [[float, ...], ...] 与chunks一一对应
        """
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            points.append(
                PointStruct(
                    id=chunk.get('chunk_id', str(uuid.uuid4())),
                    vector=embedding,
                    payload={
                        "file_id": chunk.get('file_id'),
                        "content": chunk.get('content'),
                        "chunk_index": chunk.get('chunk_index'),
                        # 可扩展更多元数据
                    }
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

# 用法示例
# chunks = [{"chunk_id": "xxx", "file_id": "yyy", "content": "文本", "chunk_index": 0}, ...]
# embeddings = [[0.1, 0.2, ...], ...]
# qdrant = QdrantVectorService()
# qdrant.upsert_embeddings(chunks, embeddings)
