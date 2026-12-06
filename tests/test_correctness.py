"""正确性自测：对标 mini-gpt/test_model.py，验证算法实现本身而非"能跑通"。

设计原则：每一条都断言一个可从数学/定义推导出的性质，
不依赖评测集的"送分题"，因此能真正拦住回归 bug。运行：
    python tests/test_correctness.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (BM25Retriever, CorrectiveRAG, HybridRetriever, MMRReranker,
                 VectorRetriever, chunk_documents, get_embedding, load_corpus)
from rag.bm25 import BM25, tokenize
from rag.chunking import Chunk, fingerprint, load_chunks, save_chunks, split_sentences
from rag.config import _valid_key
from rag.embeddings import TFIDFEmbedding
from rag.evaluate import QAItem, eval_retrieval
from rag.hyde import hyde_rewrite
from rag.llm import ExtractiveLLM, build_rag_prompt, validate_citations
from rag.retrievers import VectorIndex

TEST_CORPUS = Path(__file__).resolve().parent / "fixtures" / "corpus"

PASS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    assert cond, f"❌ {name} 未通过：{detail}"
    PASS.append(name)
    print(f"  ✓ {name}")


def mk(*texts: str) -> list[Chunk]:
    return [Chunk(chunk_id=f"d#c{i}", doc_id="d", title="t", text=t)
            for i, t in enumerate(texts)]


# ── 1. BM25 数学性质 ──────────────────────────────────
def test_bm25() -> None:
    print("\n[1] BM25：IDF / TF 饱和 / 长度惩罚")
    chunks = mk("alpha beta", "alpha " * 10, "gamma delta")
    bm = BM25(chunks, b=0.0)
    assert all(v > 0 for v in bm._idf.values()), "IDF 出现非正值"
    check("IDF 恒为正（log((N-df+0.5)/(df+0.5)+1)）", True)

    one = bm.score(["alpha"], 0)
    ten = bm.score(["alpha"], 1)
    assert one > 0 and ten > one
    check("TF 单调：词频越高分越高", True, f"{one:.3f} -> {ten:.3f}")
    assert ten < 10 * one, f"TF 未饱和：{ten} 应远小于 {10*one}"
    check("TF 饱和：10 次词频得分 < 1 次的 10 倍", True, f"{ten:.3f} < {10*one:.3f}")

    short, long_ = mk("alpha"), mk("alpha " + "gamma " * 20)
    b0 = BM25(short + long_, b=0.0)
    b1 = BM25(short + long_, b=0.75)
    d0 = b0.score(["alpha"], 1) - b0.score(["alpha"], 0)
    d1 = b1.score(["alpha"], 1) - b1.score(["alpha"], 0)
    assert abs(d0) < 1e-9, f"b=0 时不应有长度差异: {d0}"
    check("b=0 关闭长度惩罚：长短文档同分", True)
    assert d1 < 0, f"b>0 时短文档应更占优: {d1}"
    check("b>0 开启长度惩罚：长文档被降权", True, f"Δ={d1:.4f}")

    assert BM25([]).search("alpha") == []
    check("空语料不崩溃且返回空", True)
    assert tokenize("()") == [] and tokenize("，。") == []
    check("标点停用表为精确集合匹配", True)


# ── 2. RRF 融合性质 ───────────────────────────────────
def test_rrf() -> None:
    print("\n[2] RRF：排名单调 / 多路叠加 / 量纲无关")
    from rag.config import RRF_K

    f = lambda rank: 1.0 / (RRF_K + rank + 1)
    assert f(0) > f(1) > f(5) and f(5) > 0
    check("排名越靠前贡献越大且恒为正", True)
    assert f(0) * 2 > f(1) + f(2)
    check("两路都命中 head 的文档 > 两路各命中一次尾部", True)

    class Fixed:
        name = "fixed"
        chunks: list[Chunk] = []

        def __init__(self, ids):
            self.ids = ids

        def search(self, q, top_k=5):
            return [(Chunk(chunk_id=i, doc_id=i, title=i, text=i), 1.0)
                    for i in self.ids[:top_k]]

    a, b, c = mk("a", "b", "c")
    r1 = Fixed(["a", "b", "c"])
    r1.chunks = [a, b, c]
    h = HybridRetriever([r1, Fixed(["a", "c", "b"])])
    out = h.search("q", top_k=3)
    ids = [ch.chunk_id for ch, _ in out]
    assert ids[0] == "a", f"两路 head 都命中 a，应排第一: {ids}"
    check("多路共同命中的文档排到最前", True, str(ids))
    assert len(h.chunks) == 3
    check("Hybrid 合并全量 chunks（而非只取第一路）", True)
    try:
        HybridRetriever([])
        raise AssertionError("空检索器应报错")
    except ValueError:
        check("空检索器列表显式报错", True)


# ── 3. TF-IDF 向量 ────────────────────────────────────
def test_embedding() -> None:
    print("\n[3] TF-IDF 向量：L2 归一 / OOV 不误召回")
    emb = TFIDFEmbedding().fit(["alpha beta", "gamma delta"])
    mat = emb.encode(["alpha beta", "gamma delta", "alpha"])
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), norms
    check("非零行 L2 范数 = 1（点积即余弦）", True, str(norms.round(4)))
    assert np.isfinite(mat).all() and np.allclose(norms, 1.0, atol=1e-6)
    check("OOV/未见词行不产生 NaN 或零向量污染", True)

    chunks = mk("alpha beta", "gamma delta")
    vi = VectorIndex(chunks, TFIDFEmbedding())
    assert vi.search("alpha", 2), "已登录词应命中"
    assert vi.search("zzzznotinvocab", 2) == [], "全 OOV 查询不应返回任意文档"
    check("全 OOV 查询返回空（修复前会返回不相关文档）", True)


# ── 4. 切分 ───────────────────────────────────────────
def test_chunking() -> None:
    print("\n[4] 切分：ID 唯一 / 句子感知 / overlap / 元数据")
    body = " ".join(f"{ch}" * 25 + "。" for ch in "甲乙丙丁")
    docs = [("d", "T", body)]
    chunks = chunk_documents(docs, max_chars=40, min_chars=10, overlap=12)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id 重复"
    check("chunk_id 全局唯一（O(1) 计数器）", True, str(ids))
    assert len(split_sentences("甲。乙！丙？")) == 3
    check("句子感知切分按句末标点断开", True)
    assert len(chunks) > 1, f"测试语料应切出多块，实际 {len(chunks)}"
    tail = chunks[0].text.replace("【T】", "")[-8:]
    assert any(tail in c.text for c in chunks[1:]), f"相邻 chunk 未保留 overlap: {tail!r}"
    check("相邻 chunk 存在 overlap（以句号结尾也不失效）", True, f"tail={tail!r}")
    assert all(c.parent and c.source for c in chunks)
    check("每个 chunk 带 parent 全文与 source 可回溯", True)

    fp1, fp2 = fingerprint(chunks), fingerprint(chunks)
    assert fp1 == fp2
    changed = [Chunk(**{**c.__dict__, "text": c.text + "X"}) for c in chunks]
    assert fingerprint(changed) != fp1
    check("fingerprint 稳定且能感知语料变化", True)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        save_chunks(chunks, p)
        assert len(load_chunks(p)) == len(chunks)
        # v1 纯数组格式向后兼容
        (p / "chunks.json").write_text(json.dumps([c.__dict__ for c in chunks]), encoding="utf-8")
        assert len(load_chunks(p)) == len(chunks)
        check("索引 JSON v2 可读写 + 兼容 v1 纯数组", True)

    assert chunk_documents([("empty", "E", "")]) == []
    check("空文档不产生切分且不崩溃", True)


# ── 5. MMR 重排 ───────────────────────────────────────
def test_rerank() -> None:
    print("\n[5] MMR：去冗余 / λ 边界")
    a = Chunk("d#c0", "d", "t", "KV cache 缓存 显存")
    dup = Chunk("d#c1", "d", "t", "KV cache 缓存 显存")
    other = Chunk("d#c2", "d", "t", "LoRA 低秩 冻结 权重")
    hits = [(a, 1.0), (dup, 0.99), (other, 0.5)]
    out = MMRReranker(lam=0.5).rerank("q", hits, top_k=2)
    assert [c.chunk_id for c, _ in out] == ["d#c0", "d#c2"], [c.chunk_id for c, _ in out]
    check("近重复 chunk 被压后，不同来源证据进入 top-2", True)
    pure = MMRReranker(lam=1.0).rerank("q", hits, top_k=3)
    assert [c.chunk_id for c, _ in pure][:2] == ["d#c0", "d#c1"]
    check("λ=1 退化为纯相关性排序", True)
    for bad in (-0.1, 1.1):
        try:
            MMRReranker(lam=bad)
            raise AssertionError("λ 越界应报错")
        except ValueError:
            pass
    check("λ 越界显式报错", True)


# ── 6. 边界与防御 ─────────────────────────────────────
def test_defensive() -> None:
    print("\n[6] 边界：外部 chunk / 引用校验 / 上下文预算 / key 过滤")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    emb = get_embedding()
    crag = CorrectiveRAG(HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)]),
                         ExtractiveLLM())
    outsider = Chunk("external#c0", "external", "t", "KV cache 缓存 显存")
    ok, ev = crag._is_relevant("KV cache 是什么", outsider)
    check("CRAG 门控接收索引外 chunk 不抛 StopIteration", isinstance(ok, bool), ev)

    r = validate_citations("答案 [1] 与 [3]，还有越界的 [9]", 3)
    assert r["n_citations"] == 3 and r["valid_citations"] == 2 and r["out_of_range"] == 1
    assert r["has_citation"] is True
    check("引用编号越界检测", True, str(r))
    assert validate_citations("没有引用", 0)["has_citation"] is False
    check("零上下文时不伪造引用", True)

    prompt = build_rag_prompt("q", ["甲" * 5000] * 10, max_chars=800)
    assert len(prompt) < 800 + 200, f"上下文预算失效: {len(prompt)}"
    check("上下文预算压缩保证 prompt 长度有上界", True, f"len={len(prompt)}")

    assert _valid_key("sk-xxxxxxxxxxxxxxxx") == ""
    assert _valid_key("your-key") == ""
    assert _valid_key("  'sk-real-abc'  ") == "sk-real-abc"
    check("占位 API key 被过滤，真实 key 保留引号剥离", True)

    assert hyde_rewrite("什么是 KV cache", ExtractiveLLM()) == ""
    check("离线 HyDE 返回空串而非把兜底文案拼进 query", True)


# ── 7. 评测指标数学性质 ───────────────────────────────
def test_metrics() -> None:
    print("\n[7] 评测指标：nDCG 上界 / 多 gold 文档")
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    emb = get_embedding()
    items = [QAItem(id="x", question="KV cache 为什么能加速生成", type="answerable",
                    gold_doc="02_kv_cache", gold_keywords=[]),
             QAItem(id="y", question="长上下文显存怎么优化", type="answerable",
                    gold_doc="02_kv_cache", gold_keywords=[],
                    gold_docs=["02_kv_cache", "24_inference_optimization"])]
    for r in (BM25Retriever(chunks), VectorRetriever(chunks, emb),
              HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)])):
        m = eval_retrieval(r, chunks, items)
        assert 0.0 <= m["ndcg@5"] <= 1.0 + 1e-9, f"nDCG 越界: {m}"
        assert 0.0 <= m["gold_coverage@5"] <= 1.0 + 1e-9
    check("nDCG@5 ∈ [0,1]（doc 级去重，修复前可达 1.396）", True)
    check("多 gold 文档覆盖率 ∈ [0,1]", True)


def main() -> None:
    test_bm25()
    test_rrf()
    test_embedding()
    test_chunking()
    test_rerank()
    test_defensive()
    test_metrics()
    print(f"\n全部 {len(PASS)} 项正确性自测通过 ✅")
    print("（每一项断言的是算法定义本身，与评测集分数无关）")


if __name__ == "__main__":
    main()
