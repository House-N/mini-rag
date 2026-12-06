"""Embedding 抽象层。

默认：本地 TF-IDF 向量化（零成本、可复现、无网络依赖）；
可选：任何 OpenAI 兼容 embedding API（智谱 / SiliconFlow BGE 等）。
这个抽象让「换 embedding 模型 = 改一行配置」，实验对比很方便。

工业级补充（缺一不可）：
- **批量请求**：逐条调用在语料上千时会把 QPS 和延迟同时打爆，按
  `EMBEDDING_BATCH_SIZE` 切批；批量接口的顺序不保证，按返回的 `index` 回填；
- **重试 + 超时**：网络抖动不该让整条索引构建失败，指数退避重试；
- **进程内 LRU 缓存**：查询端重复率很高（评测集、多轮对话），
  缓存能直接省掉一半以上调用，且不改变任何语义。
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections import Counter, OrderedDict
from typing import Protocol

import numpy as np

from . import config
from .bm25 import tokenize
from .observability import debug, warn


class EmbeddingModel(Protocol):
    name: str
    def encode(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """行向量 L2 归一化，之后点积即余弦相似度。零向量行保持零（不产生 NaN）。"""
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return mat / norms


class TFIDFEmbedding:
    """本地 TF-IDF + L2 归一化。语料小时效果足够做检索对比实验。"""

    def __init__(self):
        self.name = "tfidf-local"
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> "TFIDFEmbedding":
        df: Counter = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        terms = sorted(df)
        self._vocab = {w: i for i, w in enumerate(terms)}
        n = len(texts)
        self._idf = np.array([math.log((1 + n) / (1 + df[w])) + 1 for w in terms])
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        assert self._idf is not None, "请先 fit() 再 encode()"
        mat = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for w, cnt in Counter(tokenize(t)).items():
                j = self._vocab.get(w)
                if j is not None:
                    mat[r, j] = cnt * self._idf[j]
        return _l2_normalize(mat)


class OpenAICompatEmbedding:
    """OpenAI 兼容 embedding API（配置了 EMBEDDING_API_BASE 时启用）。"""

    def __init__(self, batch_size: int = config.EMBEDDING_BATCH_SIZE,
                 max_retries: int = config.EMBEDDING_MAX_RETRIES,
                 cache_size: int = config.EMBEDDING_CACHE_SIZE,
                 model: str = "", client=None):
        from openai import OpenAI

        self.name = model or config.EMBEDDING_MODEL
        self.batch_size = max(1, batch_size)
        self.max_retries = max_retries
        self.client = client or OpenAI(
            api_key=config.EMBEDDING_API_KEY,
            base_url=config.EMBEDDING_API_BASE,
            timeout=config.EMBEDDING_TIMEOUT_S,
            max_retries=0,                    # 重试由本层负责，避免叠乘
        )
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = max(0, cache_size)
        self.cache_hits = 0

    # ── 缓存 ─────────────────────────────────────────
    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _cache_get(self, text: str) -> np.ndarray | None:
        k = self._key(text)
        vec = self._cache.get(k)
        if vec is not None:
            self._cache.move_to_end(k)
            self.cache_hits += 1
        return vec

    def _cache_put(self, text: str, vec: np.ndarray) -> None:
        if self._cache_size <= 0:
            return
        k = self._key(text)
        self._cache[k] = vec
        self._cache.move_to_end(k)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    # ── 请求 ─────────────────────────────────────────
    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        def _call():
            resp = self.client.embeddings.create(model=self.name, input=batch)
            data = list(resp.data)
            # 批量接口不保证返回顺序，按 index 回填（部分兼容实现不给 index）
            if data and hasattr(data[0], "index"):
                data.sort(key=lambda d: d.index)
            if len(data) != len(batch):
                raise ValueError(f"embedding 返回条数不匹配: {len(data)} != {len(batch)}")
            return [d.embedding for d in data]

        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return _call()
            except Exception as e:              # noqa: BLE001
                last = e
                if attempt >= self.max_retries:
                    raise
                delay = config.LLM_BACKOFF_BASE_S * (2 ** attempt) + random.uniform(0, 0.1)
                warn("embedding_retry", attempt=attempt + 1,
                     delay_s=round(delay, 2), error=f"{type(e).__name__}: {str(e)[:120]}")
                time.sleep(delay)
        raise last  # pragma: no cover

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs: list[np.ndarray | None] = [None] * len(texts)
        todo: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            cached = self._cache_get(t)
            if cached is None:
                todo.append((i, t))
            else:
                vecs[i] = cached

        for start in range(0, len(todo), self.batch_size):
            batch = todo[start: start + self.batch_size]
            raw = self._request_batch([t for _, t in batch])
            for (idx, text), vec in zip(batch, raw):
                arr = np.asarray(vec, dtype=np.float32)
                vecs[idx] = arr
                self._cache_put(text, arr)

        mat = np.vstack(vecs).astype(np.float32)
        debug("embedding_encode", n=len(texts), requests=math.ceil(len(todo) / self.batch_size),
              cache_hits=self.cache_hits, dim=mat.shape[1])
        return _l2_normalize(mat)


def get_embedding() -> EmbeddingModel:
    if config.EMBEDDING_API_BASE and config.EMBEDDING_API_KEY:
        return OpenAICompatEmbedding()
    return TFIDFEmbedding()
