"""检索器统一接口：BM25 / 向量 / 混合（RRF 融合）。

面试要点 RRF（Reciprocal Rank Fusion）：
    score(d) = Σ 1 / (rrf_k + rank_i(d))
只看排名不看分数，天然规避两路分数量纲不同（BM25 分数无上界，余弦在 [-1,1]），
无需调归一化，是工业界混合检索的标准做法（rrf_k 常取 60）。
"""
from __future__ import annotations

from typing import Protocol

from .bm25 import BM25
from .chunking import Chunk
from .config import RRF_K
from .embeddings import EmbeddingModel
from .vector_store import VectorIndex


class Retriever(Protocol):
    name: str
    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]: ...


def dedupe_by_doc(hits: list[tuple[Chunk, float]],
                  max_per_doc: int = 2) -> list[tuple[Chunk, float]]:
    """按 doc_id 限流：同一篇文档最多占 max_per_doc 个上下文位。

    工业检索的必要一步：一份长文档被切成几十块后，top-k 很容易被它一篇占满，
    生成端看到的全是同一段论述，多跳问题直接没救。限流后把名额让给
    其他文档的同等相关片段 —— 这与 MMR 的"多样性"目标一致，但更便宜且可解释
    （MMR 用相似度惩罚，这里用硬配额；线上通常两者叠加）。

    max_per_doc <= 0 表示关闭限流。

    **定义位置 != 执行位置**：本函数只是放在这个文件里，
    BM25/Vector/Hybrid/RerankRetriever 的 ``search`` 都不会调用它；
    全链路唯一的执行点是 ``pipelines.NaiveRAG._prepare``（rerank 之后的
    独立后处理阶段）。检索器返回的候选是未限流的原始序列。
    """
    if max_per_doc <= 0:
        return list(hits)
    kept: list[tuple[Chunk, float]] = []
    seen: dict[str, int] = {}
    for chunk, score in hits:
        n = seen.get(chunk.doc_id, 0)
        if n >= max_per_doc:
            continue
        seen[chunk.doc_id] = n + 1
        kept.append((chunk, score))
    return kept



class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25(chunks)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return self.bm25.search(query, top_k)


class VectorRetriever:
    name = "vector"

    def __init__(self, chunks: list[Chunk], embedding: EmbeddingModel):
        self.chunks = chunks
        self.index = VectorIndex(chunks, embedding)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return self.index.search(query, top_k)


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list, weights: list[float] | None = None):
        if not retrievers:
            raise ValueError("HybridRetriever 至少需要一路检索器")
        self.retrievers = retrievers
        # Weighted RRF：主流做法给不同检索路设置置信度权重（如 BM25 1.0 / 向量 0.8）
        self.weights = list(weights or [1.0] * len(retrievers))
        self.weights += [1.0] * (len(retrievers) - len(self.weights))
        # 合并各路语料（而非只取第一路），供 CRAG 门控等依赖全量 chunk 的组件使用
        seen: dict[str, Chunk] = {}
        for r in self.retrievers:
            for c in getattr(r, "chunks", []):
                seen.setdefault(c.chunk_id, c)
        self.chunks = list(seen.values())

    def search(self, query: str, top_k: int = 5, fetch_k: int = 20) -> list[tuple[Chunk, float]]:
        """各路召回 fetch_k 条 → (加权) RRF 融合 → 取 top_k。"""
        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}
        for r, w in zip(self.retrievers, self.weights):
            for rank, (chunk, _) in enumerate(r.search(query, max(fetch_k, top_k))):
                rrf_scores[chunk.chunk_id] = (
                    rrf_scores.get(chunk.chunk_id, 0.0) + w / (RRF_K + rank + 1)
                )
                chunk_by_id[chunk.chunk_id] = chunk
        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
        return [(chunk_by_id[cid], s) for cid, s in ranked]
