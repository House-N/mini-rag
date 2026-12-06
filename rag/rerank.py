"""两阶段检索的重排层：MMR 多样性去重 + LLM-as-reranker。

主流 RAG 是「bi-encoder 高召回 → reranker 高精度」两段式：
第一路（BM25 / TF-IDF / embedding）便宜、召回高但精度有限；
第二路（cross-encoder 如 bge-reranker，或 LLM pointwise 逐条打分）贵、精度高。
本项目零 GPU 依赖，提供两个可插拔实现：

- ``MMRReranker``：Maximal Marginal Relevance，零成本。在相关性与
  「和已选 chunk 的冗余度」之间权衡，抑制近重复片段、提升上下文覆盖；
- ``LLMReranker``：pointwise 逐条打 0-10 分，并发请求 + 单条失败隔离；
  离线时自动降级为 MMR，保证评测链路始终可跑。

替换成真正的 cross-encoder 时只需实现同名 ``rerank(question, hits, top_k)``，
pipeline 与评测脚本完全不用改 —— 这就是把重排层抽象出来的价值。
"""
from __future__ import annotations

import inspect
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from . import config
from .bm25 import tokenize
from .chunking import Chunk
from .observability import Timer, debug, warn


class Reranker(Protocol):
    name: str
    def rerank(self, question: str, hits: list[tuple[Chunk, float]],
               top_k: int | None = None) -> list[tuple[Chunk, float]]: ...


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _parse_llm_score(raw: str) -> float | None:
    """把 LLM 打分输出解析成 0-10 的分数；无法解析返回 None。

    工业实践：模型可能按 0-1 制（0.6）、0-100 制（87）或略微越界（11）作答。
    直接 clamp 到 [0,10] 会把 87 变成满分、把 0.6 变成 0 分，污染排序。
    """
    m = re.search(r"\d+(?:\.\d+)?", raw or "")
    if not m:
        return None
    v = float(m.group())
    if 0.0 < v < 1.0:
        v *= 10.0            # 0-1 制 → 0-10
    elif v > 20.0:
        v /= 10.0            # 0-100 制 → 0-10
    return min(max(v, 0.0), 10.0)


class MMRReranker:
    """MMR: score = λ·rel(d) − (1−λ)·max_sim(d, 已选集合)。

    λ=1 退化为纯相关性排序；λ<1 时近重复 chunk 会被压后，
    避免 top-k 里全是同一篇文档的相邻切片（真实 RAG 的常见浪费）。

    注意返回值的分数仍是**上游原始分数**，不是 MMR 值：MMR 值可能为负，
    而 `RAGAnswer.retrieval_scores` 与下游门控都基于「原始检索分」这套量纲。
    排序变了、分数量纲不变，才是安全的替换。（绝对分数门控在两阶段路径上
    已由 `CorrectiveRAG` 跳过，改由 `_is_relevant` 判断。）
    """

    name = "mmr"

    def __init__(self, lam: float = config.MMR_LAMBDA):
        if not 0.0 <= lam <= 1.0:
            raise ValueError("MMR lambda 必须在 [0, 1]")
        self.lam = lam

    def rerank(self, question: str, hits: list[tuple[Chunk, float]],
               top_k: int | None = None) -> list[tuple[Chunk, float]]:
        if len(hits) <= 1:
            return list(hits)
        top_k = min(top_k or len(hits), len(hits))
        raw = [float(s) for _, s in hits]
        lo, hi = min(raw), max(raw)
        span = (hi - lo) or 1.0
        rel = [(s - lo) / span for s in raw]        # 归一化，兼容 RRF/BM25/余弦三种量纲
        toks = [set(tokenize(c.text)) for c, _ in hits]

        selected: list[int] = []
        remaining = list(range(len(hits)))
        while remaining and len(selected) < top_k:
            best_i, best_val = None, float("-inf")
            for i in remaining:
                redundancy = max((_jaccard(toks[i], toks[j]) for j in selected), default=0.0)
                val = self.lam * rel[i] - (1.0 - self.lam) * redundancy
                if val > best_val:
                    best_i, best_val = i, val
            selected.append(best_i)
            remaining.remove(best_i)
        return [hits[i] for i in selected if i is not None]


class LLMReranker:
    """LLM pointwise 逐条打分重排；离线时回退 MMR。

    工业约束（由 `tests/test_industrial.py` 的契约守着）：
    - pointwise 天然可并行：N 条候选并发请求，单条失败隔离，不拖垮整批；
      （串行 20 次 API 调用才是问题，不是 pointwise 这个算法形态）
    - `temperature=0.0` 保证同一输入打分确定，否则重排结果随机抖动；
    - rubric 评分档位保证跨候选/跨请求尺度一致；
    - 解析/调用失败给**统一保守常量 + 显式告警**，绝不回退上游粗排分：
      BM25 / RRF / 余弦与 0-10 的 LLM 分不同量纲，回退会把噪声顶到最前；
    - 返回的是 LLM 分数（0-10）且按它降序：排序与分数同源，
      绝对阈值不能拿来做 abstain gate（只在单次请求内可比）。
    """

    name = "llm"

    SYSTEM = ("你是检索重排打分器。只输出 0 到 10 之间的一个整数，"
              "不要输出任何其它内容。\n"
              "评分标准：\n"
              "10 = 直接给出问题的完整答案，无需推断\n"
              "7-9 = 含关键证据，能支撑回答\n"
              "4-6 = 部分相关，需额外推断\n"
              "1-3 = 仅主题相关，无有用证据\n"
              "0 = 完全无关")

    def __init__(self, llm, fallback: Reranker | None = None,
                 max_candidates: int = config.RERANK_MAX_CANDIDATES,
                 max_workers: int = config.RERANK_MAX_WORKERS,
                 temperature: float = config.LLM_RERANK_TEMPERATURE,
                 failure_score: float = config.RERANK_FAILURE_SCORE):
        self.llm = llm
        self.fallback = fallback or MMRReranker()
        # 成本闸门：LLM reranker 是「每条候选一次调用」，候选池必须硬性设上限，
        # 否则一次查询能被放大成几十次 API 调用（线上最常见的账单事故）。
        self.max_candidates = max_candidates
        self.max_workers = max(1, max_workers)
        self.temperature = temperature
        self.failure_score = failure_score
        # 兼容只实现 generate(prompt, system) 的假客户端；真实客户端支持覆写温度。
        try:
            self._supports_temperature = "temperature" in inspect.signature(
                self.llm.generate).parameters
        except (TypeError, ValueError):
            self._supports_temperature = False

    def _score_one(self, question: str, chunk: Chunk) -> tuple[float, bool]:
        """返回 (LLM 分, 是否成功)。单条异常在这里被吞掉并标记，不影响同批其它候选。"""
        prompt = (f"问题：{question}\n\n文档：{chunk.text[:500]}\n\n"
                  f"这段文档对回答该问题的有用程度打几分？")
        kw: dict = {"system": self.SYSTEM}
        if self._supports_temperature:
            kw["temperature"] = self.temperature
        try:
            out = self.llm.generate(prompt, **kw).answer.strip()
            score = _parse_llm_score(out)
            if score is None:
                warn("rerank_parse_failed", chunk_id=chunk.chunk_id, raw=out[:60])
                return self.failure_score, False
            return score, True
        except Exception as e:                      # noqa: BLE001 —— 单条失败隔离
            warn("rerank_call_failed", chunk_id=chunk.chunk_id,
                 error=f"{type(e).__name__}: {str(e)[:100]}")
            return self.failure_score, False

    def rerank(self, question: str, hits: list[tuple[Chunk, float]],
               top_k: int | None = None) -> list[tuple[Chunk, float]]:
        if getattr(self.llm, "is_offline", False) or not hits:
            return self.fallback.rerank(question, hits, top_k)
        candidates = list(hits[: self.max_candidates])
        workers = min(len(candidates), self.max_workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda pair: self._score_one(question, pair[0]),
                                    candidates))
        scored = [(chunk, score) for (chunk, _), (score, _) in zip(candidates, results)]
        debug("llm_rerank", candidates=len(candidates), workers=workers,
              failed=sum(1 for _, ok in results if not ok),
              temperature=self.temperature, reranker=self.name)
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k or len(scored)]


class RerankRetriever:
    """把任意检索器包装成「高召回 fetch_k → reranker 精排 → top_k」的两阶段检索器。

    这是工业两阶段检索的标准形态：**候选池 20~100，最终上下文 4~8**。
    直接把 top_k=4 丢给重排器是典型错误 —— 重排只能在 4 条里换顺序，
    第 5 条真正相关的证据永远进不来。

    ``top_k`` 是调用方要的条数，语义分两种：
    - 检索评测 / 单独调用传最终 k（如 3）→ 只返回精排后的前 k 条；
    - pipeline 传整个候选池大小（如 20）→ 返回**精排全序**，由下游
      「限流去重 → 取 top_k → parent 替换」统一收口（工业主流的
      rerank → diversify/limit → assemble）。这样去重砍掉同文档超额块后
      仍有候选尾部可回填，不会让上下文缺位。

    实现统一的 ``search(query, top_k)`` 接口，因此可以直接塞进 pipeline、
    评测脚本，与 BM25 / Hybrid / RAG-Fusion 在同一张表里公平对比。
    """

    name = "reranked"
    two_stage = True          # 标记：pipeline 见到它就不再叠加第二层重排

    def __init__(self, base, reranker: Reranker | None = None,
                 fetch_k: int = config.RETRIEVE_FETCH_K,
                 max_candidates: int = config.RERANK_MAX_CANDIDATES):
        self.base = base
        self.reranker = reranker or MMRReranker()
        self.fetch_k = fetch_k
        self.max_candidates = max_candidates
        self.name = f"{getattr(base, 'name', 'base')}+{self.reranker.name}"
        self.chunks = list(getattr(base, "chunks", []) or [])

    def search(self, query: str, top_k: int = 5):
        # 候选池：至少 fetch_k，且不少于 top_k；调用方明确要更多时尊重它。
        # 真正的 LLM 成本硬闸门在 LLMReranker.rerank 的 hits[:max_candidates]，
        # 这里只决定粗召回条数，二者不要混为一谈。
        pool = min(max(self.fetch_k, top_k), max(self.max_candidates, top_k))
        with Timer() as t_recall:
            hits = self.base.search(query, pool)
        with Timer() as t_rerank:
            out = self.reranker.rerank(query, hits, top_k)
        debug("two_stage_rerank", pool=pool, returned=len(out),
              recall_ms=round(t_recall.ms, 2), rerank_ms=round(t_rerank.ms, 2),
              reranker=self.reranker.name)
        return out
