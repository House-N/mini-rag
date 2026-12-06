"""构建索引：语料 → 切分 → 持久化 chunks.json（BM25/TF-IDF 在加载时内存重建，毫秒级）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import chunk_documents, load_corpus, save_chunks


def main():
    docs = load_corpus()
    chunks = chunk_documents(docs)
    out = save_chunks(chunks)
    if not chunks:
        print(f"语料 0 篇文档 → 0 个 chunk，已保存到 {out}")
        print("提示：data/corpus/ 为空，请先放入 Markdown 语料再重建索引。")
        return
    print(f"语料 {len(docs)} 篇文档 → {len(chunks)} 个 chunk，已保存到 {out}")
    lens = [len(c.text) for c in chunks]
    print(f"chunk 长度：min={min(lens)} max={max(lens)} avg={sum(lens)//len(lens)}")


if __name__ == "__main__":
    main()
