"""向量库（自研）：numpy 暴力余弦检索 + 持久化。

语料在千级 chunk 内暴力检索完全够用（一次矩阵乘法 <10ms）；
面试话术：量级上去后换 FAISS/HNSW，接口不变——检索层被抽象隔离了。
"""
from __future__ import annotations

import numpy as np

from .chunking import Chunk
from .embeddings import EmbeddingModel


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedding: EmbeddingModel):
        self.chunks = chunks
        self.embedding = embedding
        texts = [c.text for c in chunks]
        # TF-IDF 等本地模型需要先在语料上 fit；API 模型无 fit 方法则跳过
        if hasattr(embedding, "fit"):
            embedding.fit(texts)
        self.matrix = embedding.encode(texts)  # (N, D)，已 L2 归一化

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks or self.matrix.size == 0 or top_k <= 0:
            return []                                # 空索引 / 空词表：明确返回空，别让下游崩
        q = self.embedding.encode([query])           # (1, D)
        sims = self.matrix @ q[0]                    # 余弦相似度（已 L2 归一化）
        # 只保留正相似度：query 全是 OOV 词时向量为零，原先 np.argsort 会
        # 原样返回前 top_k 个完全不相关的文档，污染下游门控与评测。
        order = np.argsort(-sims)[: max(top_k, 1)]
        hits = [(self.chunks[i], float(sims[i])) for i in order if float(sims[i]) > 0]
        return hits[:top_k]
