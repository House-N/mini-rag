"""查询变换层：query decomposition / multi-query + RAG-Fusion（RRF 融合）。

RAG 的 query transform 家族（2023-2026 主流）：
- HyDE：先生成假设文档再检索（见 hyde.py）；
- Multi-Query / RAG-Fusion：把一个问题改写成多个互补子查询，各路召回后用
  Reciprocal Rank Fusion 融合，缓解单一查询词面覆盖不足；
- Step-back / query rewrite：抽象一步或去噪后重检（见 graph_app.py 的 rewrite 节点）。

单一查询的最大问题是「问法」决定召回：问「代价是什么」和问「显存占用」
可能命中完全不同的 chunk。RAG-Fusion 用多视角查询把召回摊平，再用 RRF
（只看排名、不看分数）合并，是工业界成本最低的召回增强之一。
"""
from __future__ import annotations

import re

from .bm25 import tokenize
from .config import RRF_K

_Q_WORDS = re.compile(
    r"是什么|为什么|怎么做|怎么样|如何|有哪些|哪三|请问|请解释|简述|谈谈"
    r"|吗|呢|吧|？|\?|的|了"
)
_SPLIT = re.compile(r"[，,、；;]|以及|和(?=[\u4e00-\u9fa5])")


def rule_decompose(question: str, max_sub: int = 3) -> list[str]:
    """零成本规则分解：原查询 + 并列子句 + 去疑问词关键词版。"""
    subs: list[str] = [question]
    for part in _SPLIT.split(question):
        p = part.strip()
        if len(p) >= 5 and p != question:
            subs.append(p)
    kw = _Q_WORDS.sub(" ", question).strip()
    kw = " ".join(w for w in tokenize(kw) if w) or kw
    if kw and kw != question:
        subs.append(kw)
    return list(dict.fromkeys(subs))[: max_sub + 1]


def llm_decompose(question: str, llm, max_sub: int = 3) -> list[str]:
    """LLM 改写；离线/异常时自动回退规则版，保证零成本链路不中断。"""
    if getattr(llm, "is_offline", False) or llm is None:
        return rule_decompose(question, max_sub)
    prompt = (f"把下面的问题改写成 2-{max_sub} 个互补的检索查询，每行一个，"
              f"不要编号、不要解释：\n{question}")
    try:
        out = llm.generate(prompt, system="你是检索查询改写助手，只输出查询列表。").answer
        lines = [re.sub(r"^[\s\-\d.•]+", "", ln).strip() for ln in out.splitlines()]
        lines = [ln for ln in lines if len(ln) >= 2]
    except Exception:
        return rule_decompose(question, max_sub)
    return list(dict.fromkeys([question] + lines))[: max_sub + 1] or rule_decompose(question, max_sub)


def decompose(question: str, llm=None, max_sub: int = 3) -> list[str]:
    return llm_decompose(question, llm, max_sub) if llm else rule_decompose(question, max_sub)


def rag_fusion_search(retriever, question: str, sub_queries: list[str] | None = None,
                      top_k: int = 4, fetch_k: int = 10, llm=None
                      ) -> tuple[list, list[str]]:
    """多查询召回 → RRF 融合。返回 (hits, 实际使用的子查询列表)。"""
    subs = sub_queries or decompose(question, llm)
    scores: dict[str, float] = {}
    by_id: dict[str, object] = {}
    for q in subs:
        for rank, (chunk, _) in enumerate(retriever.search(q, max(fetch_k, top_k))):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            by_id[chunk.chunk_id] = chunk
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [(by_id[cid], s) for cid, s in ranked], subs


class MultiQueryRetriever:
    """包装任意检索器为 RAG-Fusion 检索器，可直接塞进 NaiveRAG / CorrectiveRAG。"""

    name = "rag-fusion"

    def __init__(self, base, llm=None, max_sub: int = 3, fetch_k: int = 10):
        self.base = base
        self.llm = llm
        self.max_sub = max_sub
        self.fetch_k = fetch_k
        self.chunks = list(getattr(base, "chunks", []) or [])
        self.last_sub_queries: list[str] = []

    def search(self, query: str, top_k: int = 5):
        hits, subs = rag_fusion_search(
            self.base, query, None, top_k=top_k, fetch_k=self.fetch_k, llm=self.llm
        )
        self.last_sub_queries = subs
        return hits
