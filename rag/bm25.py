"""自研 BM25（Okapi BM25），jieba 中文分词。

面试要点：
- BM25 是稀疏词频检索：TF 饱和（k1 控制）+ 文档长度惩罚（b 控制）+ IDF 加权；
- 对中文必须先分词，分词质量直接决定召回；
- 与向量检索互补：专有名词、缩写（RoPE、LoRA）BM25 命中更稳，
  同义改述（"缓存" vs "cache"）向量更稳 —— 这正是混合检索的动机。
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import jieba

from . import config
from .chunking import Chunk


# 标点停用表用 set 精确匹配：原来写成 `w not in "标点串"` 是子串判断，
# 会把恰好是标点串子串的多字符 token（如 "()"）误删，也不覆盖英文标点。
_PUNCT = set("，。、；：？！（）()[]{}「」\n \t\r.,;:?!\"'“”‘’·—-—/\\_")


def tokenize(text: str) -> list[str]:
    return [w for w in jieba.lcut(text.lower()) if w.strip() and w not in _PUNCT]


@dataclass
class BM25:
    chunks: list[Chunk]
    k1: float = config.BM25_K1
    b: float = config.BM25_B
    _doc_tf: list[Counter] = field(init=False)
    _doc_len: list[int] = field(init=False)
    _idf: dict[str, float] = field(init=False)

    def __post_init__(self):
        self._doc_tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self._doc_len = [sum(tf.values()) for tf in self._doc_tf]
        self._avg_len = sum(self._doc_len) / max(len(self._doc_len), 1)
        # IDF: log((N - df + 0.5) / (df + 0.5) + 1)，杜绝负值
        df: Counter = Counter()
        for tf in self._doc_tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}

    def score(self, query_tokens: list[str], idx: int) -> float:
        tf, dl = self._doc_tf[idx], self._doc_len[idx]
        s = 0.0
        for w in query_tokens:
            if w not in tf or w not in self._idf:
                continue
            tf_term = tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self._avg_len))
            s += self._idf[w] * tf_term
        return s

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        scored = [(self.score(q_tokens, i), i) for i in range(len(self.chunks))]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(reverse=True)
        return [(self.chunks[i], s) for s, i in scored[:top_k]]

    def coverage(self, query: str, chunk_idx: int) -> float:
        """查询词 IDF 加权覆盖率：纠错门控用。

        关键设计：权重用 IDF 而不是均等计数——「API」这类常见词到处出现、
        没有区分度，而「定价」这类稀有词缺失才说明文档答不了这个问题。
        """
        q_tokens = [w for w in tokenize(query) if w in self._idf]
        if not q_tokens:
            return 0.0
        total = sum(self._idf[w] for w in q_tokens)
        hit = sum(self._idf[w] for w in q_tokens if w in self._doc_tf[chunk_idx])
        return hit / total if total > 0 else 0.0
