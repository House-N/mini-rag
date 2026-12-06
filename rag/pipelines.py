"""RAG Pipeline：NaiveRAG（朴素）与 CorrectiveRAG（纠错式）。

NaiveRAG：检索 → 拼提示词 → LLM 生成。
CorrectiveRAG（简化版 CRAG）：生成前先做检索质量门控——
  top-1 文档的「查询词覆盖率」低于阈值 ⇒ 视为检索失败，
  直接回答「知识库中未找到相关信息」，宁可拒答也不编造。
这是对幻觉最便宜的一道防线；完整 CRAG 还会触发 web 检索兜底与
逐文档相关性打分，本项目用轻量启发式替代，思路一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .chunking import Chunk
from .config import CRAG_COVERAGE_THRESHOLD, CRAG_MIN_SCORE
from .hyde import hyde_rewrite
from .llm import LLM, ExtractiveLLM, build_rag_prompt, validate_citations
from .observability import Timer, debug, new_trace_id, warn
from .rerank import RerankRetriever
from .retrievers import Retriever, BM25Retriever, dedupe_by_doc


@dataclass
class RAGAnswer:
    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)   # 引用到的 doc_id
    refused: bool = False
    chunk_ids: list[str] = field(default_factory=list)       # chunk 级溯源
    retrieval_scores: list[float] = field(default_factory=list)
    citations: dict = field(default_factory=dict)           # 引用编号合法性检查
    degraded: bool = False                                  # 增强策略是否降级/未生效
    # 工业可观测性的最小集：一条请求一个 trace_id + 分阶段耗时，
    # 出问题时能回答"是检索慢、重排慢还是生成慢"，而不是只有一个总耗时。
    trace_id: str = ""
    timings: dict = field(default_factory=dict)             # {retrieve_ms, rerank_ms, generate_ms, total_ms}


class NaiveRAG:
    """朴素 RAG：粗召回 → (可选) 精排全序 → 限流去重 → 取 top_k → parent → generate → 引用校验。

    **两阶段检索的正确接法**：注入 `reranker` 时自动包装成
    `RerankRetriever(fetch_k=20)`，先粗召回 20 条、再给出这 20 条的精排全序。
    「按文档限流 → 取 top_k → parent 替换」是下游独立的后处理阶段，
    这也是工业主流链路（rerank → diversify/limit → assemble）：去重放在重排
    之后才能基于重排后的顺序决定保留哪一块，且砍掉同文档超额块后仍能从
    候选尾部回填，不会让 top_k 凑不满。

    早期实现是 `retriever.search(top_k=4)` 之后再重排这 4 条 —— 重排器
    只能在 4 条里换顺序，第 5 条真正相关的证据永远进不来，等于白花钱。
    """

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 4,
                 reranker=None, use_parent: bool = False,
                 fetch_k: int = config.RETRIEVE_FETCH_K,
                 max_per_doc: int = config.MAX_CHUNKS_PER_DOC):
        self.top_k = top_k
        self.llm = llm
        self.use_parent = use_parent        # parent-document retrieval：小 chunk 检索、大 chunk 生成
        self.fetch_k = fetch_k
        self.max_per_doc = max_per_doc
        self.reranker = reranker
        # 单一职责：两阶段检索只在一处组装。若传入的检索器本身已经是两阶段的
        # （RerankRetriever），不再叠加第二层包装，避免对同一候选池重排两次。
        if reranker is not None and not getattr(retriever, "two_stage", False):
            self.retriever = RerankRetriever(retriever, reranker, fetch_k=fetch_k)
        else:
            self.retriever = retriever

    def _candidate_k(self) -> int:
        """向检索器要多少条候选 = 整个粗召回池，而不是一个中间数量。

        职责划分（工业主流）：reranker 只负责给出候选池的精排全序；
        「按文档限流去重 → 取 top_k → parent 替换」是下游独立的后处理阶段
        （rerank → diversify/limit → assemble）。必须把完整候选交给 _prepare，
        否则 dedupe_by_doc 砍掉同文档超额块后，排在第 17~20 名的其他文档
        片段没有机会回填，top_k 会凑不满——旧实现截到 16 条正是这个缺陷。
        """
        return max(self.fetch_k, self.top_k)

    def _prepare(self, question: str, query: str):
        k = self._candidate_k()
        with Timer() as t_ret:
            # 拿到的是候选池的精排全序（或未重排时的粗召回全序），不在这里截断
            hits = self.retriever.search(query, k)
        with Timer() as t_dedupe:
            # 独立的后处理阶段：来源限流 → 取最终 top_k。dedupe 按顺序贪心保留，
            # 因此被砍掉的名额会自然由候选尾部补上，不会出现上下文缺位。
            hits = dedupe_by_doc(hits, self.max_per_doc)[: self.top_k]
        contexts = [c.parent if (self.use_parent and c.parent) else c.text for c, _ in hits]
        sources = [c.doc_id for c, _ in hits]
        debug("retrieve", n=len(hits), candidate_k=k,
              retrieve_ms=round(t_ret.ms, 2), dedupe_ms=round(t_dedupe.ms, 2),
              docs=sorted(set(sources)))
        return hits, contexts, sources, {"retrieve_ms": t_ret.ms, "dedupe_ms": t_dedupe.ms}

    def _generate(self, prompt: str) -> tuple[object, bool]:
        """生成 + 失败降级。返回 (LLMResult, 是否降级)。

        工业要求：上游模型 5xx / 超时 / 返回空内容时，链路不能整条崩。
        这里降级到抽取式（把检索到的原文按相关性拼接），并显式标记 degraded，
        让评测与调用方都能看出"这一条不是模型生成的结果"。
        """
        try:
            result = self.llm.generate(prompt)
            if not (getattr(result, "answer", "") or "").strip():
                raise ValueError("模型返回空答案")
            return result, False
        except Exception as e:                      # noqa: BLE001 —— 降级而非崩溃
            warn("llm_generate_failed", error=f"{type(e).__name__}: {str(e)[:160]}")
            return ExtractiveLLM().generate(prompt), True

    def _build_answer(self, question: str, hits, contexts, sources,
                      degraded: bool = False, timings: dict | None = None,
                      trace_id: str = "") -> RAGAnswer:
        with Timer() as t_gen:
            result, fell_back = self._generate(build_rag_prompt(question, contexts))
        extra = dict(timings or {})
        extra["generate_ms"] = t_gen.ms
        extra["total_ms"] = sum(v for k, v in extra.items() if k.endswith("_ms"))
        return RAGAnswer(
            question=question,
            answer=result.answer,
            contexts=contexts,
            sources=sources,
            chunk_ids=[c.chunk_id for c, _ in hits],
            retrieval_scores=[float(s) for _, s in hits],
            citations=validate_citations(result.answer, len(contexts)),
            degraded=degraded or fell_back,
            trace_id=trace_id or new_trace_id(),
            timings=extra,
        )

    def run(self, question: str) -> RAGAnswer:
        return self._run_with_query(question, question)

    def _run_with_query(self, question: str, query: str,
                        degraded: bool = False, trace_id: str = "") -> RAGAnswer:
        tid = trace_id or new_trace_id()
        with Timer() as t_all:
            hits, contexts, sources, timings = self._prepare(question, query)
            ans = self._build_answer(question, hits, contexts, sources, degraded,
                                     timings=timings, trace_id=tid)
        ans.timings["total_ms"] = t_all.ms
        return ans


class HyDERAG(NaiveRAG):
    """HyDE 增强版：先生成假设答案，再用假设答案检索（需向量检索器）。

    离线兜底模式下 hyde_rewrite 返回空串，此时显式降级为原始查询并标记
    degraded=True —— 不把兜底说明拼进 query，也不假装 HyDE 生效。
    """

    def run(self, question: str) -> RAGAnswer:
        hypothesis = hyde_rewrite(question, self.llm)
        if not hypothesis:
            return self._run_with_query(question, question, degraded=True)
        query = f"{question}\n{hypothesis}"
        return self._run_with_query(question, query, degraded=False)


class CorrectiveRAG(NaiveRAG):
    """纠错式 RAG，两级门控（继承 NaiveRAG 以复用 rerank / parent / 引用校验）：

    1. LLM 评估器（真实生成端可用时启用，等价 CRAG 论文的 Retrieval Evaluator）：
       让 LLM 判断 top-1 文档是否包含回答所需信息 —— 语义级判断；
    2. 词面覆盖率启发式（离线降级，阈值已调低为极端兜底）：
       实验（见 runs/eval_report.md）表明词面覆盖率在可回答/不可回答问题上
       分布完全重叠（可回答最低 0.23、不可回答最高 0.97）——
       词面统计原理上判断不了「语义能否回答」，这正是 CRAG 需要训练评估器 /
       LLM 评估的原因。因此离线时它只拦「查询词一个都没命中」的极端情况，
       并在返回的 RAGAnswer.degraded 上显式标记「语义门控未生效」，不冒充 CRAG。

    另加一道「检索分数下限」门控：top-1 分数为 0 直接拒答，
    避免零向量/空召回时把无关原文喂给生成端。**该门控只在粗召回原始分上
    成立**：reranker 的分数只在单次请求内可比（score calibration is a
    property of the joint pipeline），两阶段路径会跳过它，改由
    `_is_relevant`（LLM judge / coverage）判断是否拒答。
    """

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 4,
                 coverage_threshold: float = CRAG_COVERAGE_THRESHOLD,
                 use_llm_judge: bool = True, reranker=None, use_parent: bool = False,
                 fetch_k: int = config.RETRIEVE_FETCH_K,
                 max_per_doc: int = config.MAX_CHUNKS_PER_DOC):
        super().__init__(retriever, llm, top_k, reranker=reranker, use_parent=use_parent,
                         fetch_k=fetch_k, max_per_doc=max_per_doc)
        self.threshold = coverage_threshold
        # 用「注入的 llm 是否离线」判断，而不是全局 config：
        # 手动注入 ExtractiveLLM 时不会误把兜底输出当成评估器结论。
        self.use_llm_judge = use_llm_judge and not getattr(llm, "is_offline", False)
        base_chunks = list(getattr(retriever, "chunks", []) or [])
        self._bm25 = BM25Retriever(base_chunks) if base_chunks else None
        self._idx_by_id = {c.chunk_id: i for i, c in enumerate(base_chunks)}

    def _coverage_for_text(self, question: str, text: str) -> float:
        """外部 chunk 不在索引里时，按 IDF 加权覆盖率现算（原先会 StopIteration 崩溃）。"""
        from .bm25 import tokenize

        idf = getattr(getattr(self._bm25, "bm25", None), "_idf", {}) if self._bm25 else {}
        q_tokens = [w for w in tokenize(question) if w in idf]
        if not q_tokens:
            return 0.0
        doc_tokens = set(tokenize(text))
        total = sum(idf[w] for w in q_tokens)
        return sum(idf[w] for w in q_tokens if w in doc_tokens) / total if total > 0 else 0.0

    def _is_relevant(self, question: str, top_chunk: Chunk) -> tuple[bool, str]:
        """返回 (是否相关, 判据说明)。"""
        if self.use_llm_judge:
            prompt = (
                f"问题：{question}\n\n资料：{top_chunk.text[:600]}\n\n"
                f"仅回答 yes 或 no：这份资料是否包含回答该问题所需的信息？"
            )
            verdict = self.llm.generate(prompt, system="你是检索质量评估器。").answer.strip().lower()
            # 原实现 `"yes" in verdict` 会把 "no ... yes" 误判为通过；这里收紧
            ok = verdict.startswith("yes") or ("yes" in verdict and "no" not in verdict)
            return ok, f"llm-judge:{verdict[:12]}"
        if self._bm25 is not None:
            idx = self._idx_by_id.get(top_chunk.chunk_id)
            coverage = (self._bm25.bm25.coverage(question, idx) if idx is not None
                        else self._coverage_for_text(question, top_chunk.text))
            return coverage >= self.threshold, f"coverage={coverage:.2f}"
        return True, "no-gate"

    def run(self, question: str) -> RAGAnswer:
        tid = new_trace_id()
        with Timer() as t_all:
            hits, contexts, sources, timings = self._prepare(question, question)
            if not hits:
                return RAGAnswer(question=question, answer="知识库中未找到相关信息。",
                                 refused=True, trace_id=tid,
                                 citations={"n_citations": 0, "has_citation": False})

            # 绝对分数阈值只在「粗召回原始分」上有意义；reranker 分数只在
            # 单次请求内可比，拿它做 abstain gate 会把正常结果误拒。
            # 两阶段路径跳过，交给 _is_relevant（LLM judge / coverage）判断。
            score_gate_applicable = not getattr(self.retriever, "two_stage", False)
            debug("crag_score_gate", applicable=score_gate_applicable,
                  top1_score=float(hits[0][1]), trace_id=tid)
            if score_gate_applicable and float(hits[0][1]) <= CRAG_MIN_SCORE:
                return RAGAnswer(
                    question=question,
                    answer="知识库中未找到相关信息。（检索分数下限门控未通过）",
                    refused=True, trace_id=tid,
                    citations={"n_citations": 0, "has_citation": False},
                )

            with Timer() as t_gate:
                relevant, evidence = self._is_relevant(question, hits[0][0])
            timings["gate_ms"] = t_gate.ms
            debug("crag_gate", relevant=relevant, evidence=evidence,
                  gate_ms=round(t_gate.ms, 2), trace_id=tid)

            if not relevant:
                return RAGAnswer(
                    question=question,
                    answer=f"知识库中未找到相关信息。（检索质量门控未通过：{evidence}）",
                    refused=True,
                    chunk_ids=[c.chunk_id for c, _ in hits],
                    citations={"n_citations": 0, "has_citation": False, "evidence": evidence},
                    trace_id=tid, timings=timings,
                )

            # 离线时语义门控并未真正生效，显式标记，避免把启发式结果当成 CRAG 结论
            ans = self._build_answer(question, hits, contexts, sources,
                                     degraded=not self.use_llm_judge,
                                     timings=timings, trace_id=tid)
        ans.timings["total_ms"] = t_all.ms
        return ans
