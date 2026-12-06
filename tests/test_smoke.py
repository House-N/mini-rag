"""冒烟测试：无 API key、零成本验证全链路。运行：python tests/test_smoke.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (BM25Retriever, CorrectiveRAG, HybridRetriever, VectorRetriever,
                 chunk_documents, get_embedding, load_corpus)
from rag.evaluate import eval_retrieval, load_qa_items
from rag.llm import ExtractiveLLM

ROOT = Path(__file__).resolve().parents[1]
TEST_CORPUS = ROOT / "tests" / "fixtures" / "corpus"


def main():
    # 1. 切分
    chunks = chunk_documents(load_corpus(TEST_CORPUS))
    assert len(chunks) > 20, f"切分异常：只有 {len(chunks)} 个 chunk"
    print(f"[1/4] 切分 OK：{len(chunks)} chunks")

    # 2. 三路检索器都能跑
    emb = get_embedding()
    for r in [BM25Retriever(chunks), VectorRetriever(chunks, emb),
              HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)])]:
        hits = r.search("KV cache 的作用", 3)
        assert hits, f"{r.name} 检索为空"
    print("[2/4] 三路检索器 OK")

    # 3. 检索质量 sanity check：召回应显著高于随机（随机 recall@3 ≈ 3/24）
    qa = load_qa_items(ROOT / "eval" / "qa_eval.jsonl")
    m = eval_retrieval(HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)]),
                       chunks, qa)
    assert m["recall@3"] > 0.5, f"混合检索 recall@3 过低: {m['recall@3']:.2%}"
    print(f"[3/4] 检索质量 OK：{m}")

    # 4. 端到端（自动降级 ExtractiveLLM）
    rag = CorrectiveRAG(HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, emb)]),
                        ExtractiveLLM())
    ans = rag.run("KV cache 为什么能加速生成？")
    assert ans.sources, "端到端无来源"
    ans2 = rag.run("今天天气怎么样？")
    print(f"[4/4] 端到端 OK：answerable 来源={sorted(set(ans.sources))}；"
          f"无关问题 refused={ans2.refused}")
    print("\n全部冒烟测试通过 ✅")


if __name__ == "__main__":
    main()
