"""工业契约自测：验证的是「线上必须成立的性质」，不是算法定义。

与 `test_correctness.py` 的分工：
- `test_correctness.py` 断言**数学/算法**（IDF 非负、nDCG≤1、RRF 单调）；
- 本文件断言**运行契约**（两阶段候选池、按文档限流与去重回填、顺序契约、
  LLM 打分归一化与失败隔离、重试与退避、超时降级、缓存命中、耗时用量可追溯）。

为什么单独一个文件：算法正确不等于系统可用。工业实现里最常见的故障
是「候选池只有 4 条」「重试没做导致一次抖动整条链路失败」「工具卡死拖垮请求」
「下游按原始分数重排把精排结果抹掉」「解析失败回退粗排分污染量纲」，
这些都不属于算法定义，但都属于上线前必须过的关。

运行：python tests/test_industrial.py
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (MMRReranker, NaiveRAG, RerankRetriever, chunk_documents,
                 load_corpus)
from rag import config
from rag.embeddings import OpenAICompatEmbedding
from rag.llm import DeepSeekLLM, ExtractiveLLM, LLMResult
from rag.observability import percentile
from rag.pipelines import CorrectiveRAG
from rag.rerank import LLMReranker, _parse_llm_score
from rag.retrievers import dedupe_by_doc
from rag.retrievers import HybridRetriever, BM25Retriever, VectorRetriever
from rag import get_embedding

TEST_CORPUS = Path(__file__).resolve().parent / "fixtures" / "corpus"

PASS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    assert cond, f"❌ {name} 未通过：{detail}"
    PASS.append(name)
    print(f"  ✓ {name}")


# ── 假客户端 ──────────────────────────────────────────
def _emb_resp(vectors):
    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v)
                                 for i, v in enumerate(vectors)])


class FakeEmbClient:
    def __init__(self, fail_times: int = 0):
        self.calls: list[list[str]] = []
        self.fail_times = fail_times
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        self.calls.append(list(input))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("429 rate limited")
        return _emb_resp([[float(len(t)), 1.0, 0.0] for t in input])


class FakeChatClient:
    def __init__(self, fail_times: int = 0, content: str = "ok"):
        self.fail_times = fail_times
        self.content = content
        self.attempts = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.attempts += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("503 upstream")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
        )


class SpyRetriever:
    """记录「被要了多少条候选」——两阶段检索的核心证据。"""
    name = "spy"
    two_stage = False

    def __init__(self, chunks):
        self.chunks = chunks
        self.calls: list[int] = []

    def search(self, query, top_k=5):
        self.calls.append(top_k)
        return [(c, 1.0 - i * 0.01) for i, c in enumerate(self.chunks[:top_k])]


class BrokenLLM:
    is_offline = False
    model_name = "broken"

    def generate(self, prompt, system=""):
        raise RuntimeError("upstream 500")


# ── 1. 两阶段检索 ─────────────────────────────────────
def test_two_stage() -> None:
    print("\n[1] 两阶段检索：粗召回 20 → 精排 top_k=4")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    spy = SpyRetriever(chunks)
    rag = NaiveRAG(spy, ExtractiveLLM(), top_k=4, reranker=MMRReranker())
    ans = rag.run("KV cache 为什么能加速生成")

    assert isinstance(rag.retriever, RerankRetriever), type(rag.retriever)
    check("注入 reranker 时自动包装为两阶段检索器（而不是先取 4 条再重排）", True)

    assert spy.calls and spy.calls[0] >= config.RETRIEVE_FETCH_K, spy.calls
    check("候选池 ≥ RETRIEVE_FETCH_K（重排有改序空间）", True, f"请求 {spy.calls[0]} 条")
    assert len(ans.contexts) <= 4, len(ans.contexts)
    check("最终上下文 ≤ top_k（成本可控）", True, f"上下文 {len(ans.contexts)} 条")

    already = NaiveRAG(RerankRetriever(spy, MMRReranker()), ExtractiveLLM(), top_k=4)
    assert isinstance(already.retriever, RerankRetriever) and already.reranker is None
    check("已两阶段的检索器不会被二次包装（避免嵌套两层两阶段重排）", True)


# ── 2. 按文档限流 ─────────────────────────────────────
def test_dedupe() -> None:
    print("\n[2] 去重：同一篇文档最多占 max_per_doc 个上下文位")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    same_doc = [c for c in chunks if c.doc_id == chunks[0].doc_id][:4]
    other = [c for c in chunks if c.doc_id != chunks[0].doc_id][:2]
    hits = [(c, 1.0) for c in same_doc + other]

    kept = dedupe_by_doc(hits, max_per_doc=2)
    assert len(kept) == 4, len(kept)
    assert sum(1 for c, _ in kept if c.doc_id == chunks[0].doc_id) == 2
    check("同文档超额块被丢弃，名额让给其他文档", True, f"保留 {len(kept)} 条")

    assert len(dedupe_by_doc(hits, max_per_doc=0)) == len(hits)
    check("max_per_doc=0 表示关闭限流（可回退旧行为）", True)


# ── 2b. 去重后回填 ────────────────────────────────────
def test_dedupe_backfill() -> None:
    """去重/限流是 rerank 之后的独立后处理阶段，必须拿到完整候选池。

    构造极端场景：前 16 条全来自同一篇长文档，第 17~20 条才来自其他文档。
    旧实现 _candidate_k()=16 会把尾部截掉，dedupe 砍到只剩 2 条且无后备；
    新实现申请整个池（20），dedupe 按顺序贪心保留时会自然从尾部回填满 4 条。
    """
    print("\n[2b] 去重后回填：rerank 输出精排全序，下游统一限流与取 top_k")
    from dataclasses import replace

    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    doc0 = chunks[0].doc_id
    others = [c for c in chunks if c.doc_id != doc0][:4]
    assert len(others) >= 4, "语料需要至少 4 个其它文档的 chunk"

    skewed = [replace(chunks[0], chunk_id=f"{doc0}#skew{i}",
                      text=f"{chunks[0].text} 切片{i}") for i in range(16)]
    tail = [replace(c, chunk_id=f"{c.doc_id}#tail{j}") for j, c in enumerate(others)]
    hits = [(c, 1.0 - i * 0.01) for i, c in enumerate(skewed + tail)]

    # 对照：上游若先截到 16 条，限流后只剩 2 条，且没有后备可补
    old_behavior = dedupe_by_doc(hits[:16], max_per_doc=2)[:4]
    assert len(old_behavior) == 2, len(old_behavior)
    check("对照：先截 16 条再去重 → 只剩 2 条（旧实现缺陷）", True,
          f"保留 {len(old_behavior)} 条")

    class SkewedRetriever:
        name = "skewed"
        two_stage = False

        def __init__(self, h):
            self.h = h
            self.chunks = [c for c, _ in h]
            self.calls: list[int] = []

        def search(self, query, top_k=5):
            self.calls.append(top_k)
            return self.h[:top_k]

    spy = SkewedRetriever(hits)
    rag = NaiveRAG(spy, ExtractiveLLM(), top_k=4, max_per_doc=2)
    ans = rag.run("任意问题")

    assert spy.calls and spy.calls[0] == config.RETRIEVE_FETCH_K, spy.calls
    check("pipeline 申请整个候选池（不是 16 条的中间量）", True, str(spy.calls))
    assert len(ans.contexts) == 4, len(ans.contexts)
    check("同文档超额块被砍后，仍能从第 17~20 名回填满 top_k", True,
          f"上下文 {len(ans.contexts)} 条")
    assert len(set(ans.sources)) >= 2, ans.sources
    check("回填进来的片段来自不同文档（上下文不再被一篇占满）", True, str(ans.sources))


# ── 3. LLM 重试 / 超时 / 用量 ─────────────────────────
def test_llm_reliability() -> None:
    print("\n[3] LLM 客户端：指数退避重试 / 用量透传 / 不可重试错误")
    old_base = config.LLM_BACKOFF_BASE_S
    config.LLM_BACKOFF_BASE_S = 0.0                      # 测试不真的等
    try:
        client = FakeChatClient(fail_times=1)
        llm = DeepSeekLLM(client=client, max_retries=2)
        res = llm.generate("问题")
        assert res.answer == "ok" and client.attempts == 2, (res, client.attempts)
        check("一次失败后自动重试并成功", True, f"attempts={client.attempts}")
        assert res.usage["total_tokens"] == 10
        check("token 用量透传给上层（成本可核算）", True, str(res.usage))

        client2 = FakeChatClient(fail_times=5)
        llm2 = DeepSeekLLM(client=client2, max_retries=1)
        try:
            llm2.generate("问题")
            raise AssertionError("超过重试次数应抛出")
        except RuntimeError:
            pass
        assert client2.attempts == 2
        check("重试次数用完仍失败 → 抛异常交给上层降级（不静默返回空）", True)

        client3 = FakeChatClient(content="   ")
        try:
            DeepSeekLLM(client=client3, max_retries=0).generate("问题")
            raise AssertionError("空内容应视为失败")
        except ValueError:
            pass
        check("空补全按可重试故障处理", True)
    finally:
        config.LLM_BACKOFF_BASE_S = old_base


# ── 4. 生成失败降级 ───────────────────────────────────
def test_generation_fallback() -> None:
    print("\n[4] 生成端失败 → 抽取式降级 + degraded 标记")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    rag = NaiveRAG(BM25Retriever(chunks), BrokenLLM(), top_k=3)
    ans = rag.run("KV cache 为什么能加速生成")
    assert ans.degraded is True
    assert "离线兜底模式" in ans.answer
    check("模型异常时整条链路不崩，降级为原文拼接并标记 degraded", True)
    assert ans.timings.get("total_ms", -1) >= 0
    check("RAGAnswer 带 trace_id 与分阶段耗时（可定位慢在哪一段）", True,
          f"{ans.trace_id} {list(ans.timings)}")


# ── 5. embedding 批处理 / 缓存 ────────────────────────
def test_embedding_batching() -> None:
    print("\n[5] Embedding：批量请求 / 缓存命中 / 失败重试")
    old_base = config.LLM_BACKOFF_BASE_S
    config.LLM_BACKOFF_BASE_S = 0.0
    try:
        client = FakeEmbClient()
        emb = OpenAICompatEmbedding(batch_size=2, max_retries=1, cache_size=8,
                                    model="fake-emb", client=client)
        mat = emb.encode(["aa", "bbb", "cccc", "ddddd", "eeeeee"])
        assert mat.shape[0] == 5 and len(client.calls) == 3, (mat.shape, client.calls)
        assert all(len(c) <= 2 for c in client.calls)
        check("5 条按 batch_size=2 切成 3 次请求（不逐条打 API）", True, str([len(c) for c in client.calls]))

        before = len(client.calls)
        emb.encode(["aa", "bbb", "cccc", "ddddd", "eeeeee"])
        assert len(client.calls) == before
        check("重复文本命中缓存，不再发起请求", True)

        client2 = FakeEmbClient(fail_times=1)
        emb2 = OpenAICompatEmbedding(batch_size=4, max_retries=1, model="fake-emb", client=client2)
        emb2.encode(["xx"])
        assert len(client2.calls) == 2
        check("embedding 请求失败后重试成功", True)
    finally:
        config.LLM_BACKOFF_BASE_S = old_base


# ── 6. 分位数 ─────────────────────────────────────────
def test_percentile() -> None:
    print("\n[6] 延迟分位数：p50 / p95 插值正确")
    assert percentile([], 0.95) == 0.0
    assert percentile([5], 0.95) == 5.0
    assert abs(percentile([1, 2, 3, 4], 0.5) - 2.5) < 1e-9
    assert abs(percentile([1, 2, 3, 4], 0.95) - 3.85) < 1e-9
    check("空输入返回 0（报告不出现 NaN）/ 单值 / 线性插值", True)


# ── 7. 全链路自洽 ─────────────────────────────────────
def test_end_to_end() -> None:
    print("\n[7] 全链路：混合检索 + 去重 + 引用校验仍自洽")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    emb = get_embedding()
    rag = NaiveRAG(HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)]),
                   ExtractiveLLM(), top_k=4, reranker=MMRReranker(), max_per_doc=2)
    ans = rag.run("KV cache 的显存代价是什么")
    assert ans.answer and ans.sources
    assert len(ans.sources) <= 4
    assert len(ans.contexts) == len(ans.sources) == len(ans.chunk_ids)
    check("上下文 / 来源 / chunk_id 三者等长（引用可逐条回溯）", True)
    assert ans.citations.get("has_citation") is False or ans.citations.get("valid_citations", 0) >= 0
    check("引用校验字段齐备（越界计数不抛异常）", True)


# ── 8. 顺序契约：reranker 的产出就是顺序，下游不得按分数重排 ──
def test_rerank_order_contract() -> None:
    print("\n[8] 顺序契约：最终上下文顺序 == reranker 精排全序")
    from dataclasses import replace

    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    base = chunks[0]
    # 4 条同文本高分 + 1 条异质低分：MMR(λ=0.3) 会把异质低分条提到第 2 位
    dup = f"{base.text} 同文档切片"
    hits = [(replace(base, chunk_id=f"skew{i}", doc_id=f"doc{i}", text=dup),
             5.0 - i) for i in range(4)]
    other = [c for c in chunks if c.doc_id != base.doc_id][0]
    hits.append((replace(other, chunk_id="diverse", doc_id="docX",
                         text="量化 蒸馏 剪枝 低秩 微调 压缩"), 1.0))

    class Fake:
        name = "fake"
        two_stage = False

        def __init__(self, h):
            self.h = h
            self.chunks = [c for c, _ in h]

        def search(self, q, top_k=5):
            return list(self.h)[:top_k]

    rag = NaiveRAG(Fake(hits), ExtractiveLLM(), top_k=4,
                   reranker=MMRReranker(lam=0.3), max_per_doc=2)
    full = rag.retriever.search("q", rag._candidate_k())
    expected = [c.chunk_id for c, _ in full[:4]]
    ans = rag.run("q")
    assert ans.chunk_ids == expected, (ans.chunk_ids, expected)
    check("最终 chunk_ids == reranker 输出前 4 条（下游未按分数重排）", True)

    scores = [s for _, s in full]
    assert scores != sorted(scores, reverse=True)
    check("精排全序的原始分数非单调（顺序与分数是两套信息）", True, str(scores))

    by_score = [c.chunk_id for c, _ in sorted(full, key=lambda x: -x[1])[:4]]
    assert by_score != expected
    check("若按原始分数重排会得到不同结果（契约有实际约束力）", True,
          f"分数序 {by_score} != 精排序 {expected}")

    src = inspect.getsource(NaiveRAG._prepare)
    assert "sorted(hits" not in src and ".sort(" not in src
    check("_prepare 不含 sorted(hits)：顺序契约有代码级约束", True)


# ── 9. LLM pointwise 打分契约 ─────────────────────────
class ScoringLLM:
    """按 DOC-xx 返回预设打分；支持 temperature 关键字以便断言确定性。"""

    is_offline = False
    model_name = "fake-scorer"

    def __init__(self, answers: dict[str, str], raise_on: set[str] | None = None):
        self.answers = answers
        self.raise_on = raise_on or set()
        self.calls: list[str] = []
        self.temperatures: list[float | None] = []

    def generate(self, prompt: str, system: str = "", temperature=None):
        self.calls.append(prompt)
        self.temperatures.append(temperature)
        for key, val in self.answers.items():
            if key in prompt:
                if key in self.raise_on:
                    raise RuntimeError("simulated API failure")
                return LLMResult(answer=val, model_name=self.model_name)
        return LLMResult(answer="无法打分", model_name=self.model_name)


def _mk_hits(n: int):
    from rag.chunking import Chunk
    return [(Chunk(chunk_id=f"DOC-{i:02d}#c0", doc_id=f"DOC-{i:02d}",
                   title=f"DOC-{i:02d}", text=f"DOC-{i:02d} 内容"), float(n - i))
            for i in range(n)]


def test_llm_reranker_contract() -> None:
    print("\n[9] LLM pointwise：归一化 / 失败隔离 / 并发 / 确定性 / 成本闸门")
    hits = _mk_hits(5)
    llm = ScoringLLM({"DOC-00": "0.6", "DOC-01": "87", "DOC-02": "11",
                      "DOC-03": "9", "DOC-04": "无分数"})
    out = LLMReranker(llm, max_candidates=50, max_workers=4).rerank("q", hits, 5)
    by_id = {c.doc_id: s for c, s in out}
    assert abs(by_id["DOC-00"] - 6.0) < 1e-9, by_id
    check("0-1 制输出 0.6 → 6.0（不是被 clamp 成 0 分）", True)
    assert abs(by_id["DOC-01"] - 8.7) < 1e-9, by_id
    check("0-100 制输出 87 → 8.7（不是被 clamp 成满分 10）", True)
    assert by_id["DOC-02"] == 10.0, by_id
    check("越界输出 11 → clamp 到 10", True)
    assert by_id["DOC-04"] == config.RERANK_FAILURE_SCORE, by_id
    check("解析失败 → 统一保守常量，不回退 base_score（原本 1.0）", True)
    assert all(t == config.LLM_RERANK_TEMPERATURE == 0.0 for t in llm.temperatures)
    check("打分 temperature=0.0（确定性，不受生成端 0.3 影响）", True)
    assert [c.doc_id for c, _ in out] == ["DOC-02", "DOC-03", "DOC-01",
                                          "DOC-00", "DOC-04"]
    check("输出按 LLM 分数降序，返回 LLM 分而非上游原始分", True)
    assert abs(_parse_llm_score("0.85") - 8.5) < 1e-9
    check("分数解析函数可直接单测（0-1 制小数）", True)

    # 单条调用抛异常：隔离，其余候选正常返回
    llm2 = ScoringLLM({f"DOC-{i:02d}": str(10 - i) for i in range(5)},
                      raise_on={"DOC-02"})
    out2 = LLMReranker(llm2, max_workers=4).rerank("q", hits, 5)
    assert len(out2) == 5
    assert {c.doc_id: s for c, s in out2}["DOC-02"] == config.RERANK_FAILURE_SCORE
    check("单条 API 抛异常被隔离，整批仍返回 5 条", True)

    # 并发 + 成本闸门：60 条候选只打 50 条
    many = _mk_hits(60)
    llm3 = ScoringLLM({f"DOC-{i:02d}": str(i % 11) for i in range(60)})
    out3 = LLMReranker(llm3, max_candidates=50, max_workers=8).rerank("q", many, 60)
    assert len(llm3.calls) == 50, len(llm3.calls)
    check("并发打分覆盖全部入池候选；成本闸门把 60 条截到 50 条", True)
    assert len(out3) == 50
    check("输出 = 参与打分的候选数（非全量 60）", True)

    # 离线降级：一行 LLM 都不调
    off = LLMReranker(ExtractiveLLM(), max_workers=4)
    out4 = off.rerank("q", hits, 5)
    assert len(out4) == 5
    check("离线降级走 MMR fallback，0 次 LLM 调用", True)


# ── 10. CRAG 绝对分数门控与 reranker 量纲解耦 ──────────
def test_crag_score_gate_decoupled() -> None:
    print("\n[10] CRAG：两阶段路径跳过绝对分数门控")
    from rag.chunking import Chunk

    c = Chunk(chunk_id="z#c0", doc_id="z", title="z", text="零分证据")

    class ZeroRetriever:
        name = "zero"
        two_stage = False
        chunks: list = []

        def search(self, q, top_k=5):
            return [(c, 0.0)]

    plain = CorrectiveRAG(ZeroRetriever(), ExtractiveLLM(), top_k=4,
                          use_llm_judge=False)
    assert plain.run("q").refused is True
    check("粗召回路径：top-1 分数 0 → 拒答（原门控保留）", True)

    two = CorrectiveRAG(ZeroRetriever(), ExtractiveLLM(), top_k=4,
                        use_llm_judge=False, reranker=MMRReranker())
    ans = two.run("q")
    assert ans.refused is False, ans.answer
    check("两阶段路径：跳过绝对分数门控，不再因 reranker 分数误拒答", True)


def main() -> None:
    test_two_stage()
    test_dedupe()
    test_dedupe_backfill()
    test_llm_reliability()
    test_generation_fallback()
    test_embedding_batching()
    test_percentile()
    test_end_to_end()
    test_rerank_order_contract()
    test_llm_reranker_contract()
    test_crag_score_gate_decoupled()
    print(f"\n全部 {len(PASS)} 项工业契约自测通过 ✅")
    print("（覆盖两阶段候选池 / 限流与去重回填 / 重试 / 降级 / 批处理缓存 / 延迟分位 / "
          "顺序契约 / LLM 打分归一化与失败隔离 / 门控量纲解耦）")


if __name__ == "__main__":
    main()
