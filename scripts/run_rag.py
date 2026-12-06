"""命令行问答：python scripts/run_rag.py "你的问题" [--mode naive|hyde|crag] [--retriever bm25|vector|hybrid]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (BM25Retriever, CorrectiveRAG, HybridRetriever, HyDERAG, NaiveRAG,
                 VectorRetriever, chunk_documents, get_embedding, get_llm, load_corpus)


def build_retriever(name, chunks):
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "vector":
        return VectorRetriever(chunks, get_embedding())
    return HybridRetriever([BM25Retriever(chunks), VectorRetriever(chunks, get_embedding())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["naive", "hyde", "crag"], default="crag")
    ap.add_argument("--retriever", choices=["bm25", "vector", "hybrid"], default="hybrid")
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args()

    chunks = chunk_documents(load_corpus())
    if not chunks:
        raise SystemExit(
            "data/corpus/ 为空：请先放入 Markdown 语料（每篇一个 .md，首行 # 标题），"
            "再运行 scripts/build_index.py。"
        )
    retriever = build_retriever(args.retriever, chunks)
    llm = get_llm()

    if args.mode == "crag":
        rag = CorrectiveRAG(retriever, llm, args.top_k)
    elif args.mode == "hyde":
        rag = HyDERAG(retriever, llm, args.top_k)
    else:
        rag = NaiveRAG(retriever, llm, args.top_k)

    ans = rag.run(args.question)
    print("=" * 60)
    print(f"模式: {args.mode} | 检索器: {args.retriever} | 生成端: {getattr(llm, 'model_name', 'llm')}")
    print("-" * 60)
    print(ans.answer)
    print("-" * 60)
    print("引用来源:", sorted(set(ans.sources)) if ans.sources else "（拒答，无引用）")
    print("=" * 60)


if __name__ == "__main__":
    main()
