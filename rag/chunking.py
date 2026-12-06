"""文档加载与切分（自研，不用 LangChain 的 TextSplitter）。

切分策略：按空行分段 → 贪心合并到 max_chars 以内 → 每个 chunk 携带
(doc_id, chunk_id, title)，保证引用可以回溯到具体文档。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass
class Chunk:
    chunk_id: str      # 如 05_rag_basics#c2
    doc_id: str        # 如 05_rag_basics
    title: str
    text: str
    # 主流 RAG 的可回溯元数据：父文档全文 / 来源文件。
    # 带默认值，保证旧版 chunks.json 仍能被 load_chunks 反序列化。
    parent: str = ""
    source: str = ""


def load_corpus(corpus_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """读取 data/corpus/*.md，返回 [(doc_id, title, body)]。"""
    docs = []
    for path in sorted((corpus_dir or config.CORPUS_DIR).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        if not lines:                       # 空文件保护：原实现会 IndexError
            continue
        m = re.match(r"^#\s*(.+?)\s*$", lines[0])
        title = m.group(1) if m else path.stem
        body = "\n".join(lines[1:]).strip()
        docs.append((path.stem, title, body))
    return docs


_SENT_BOUNDARY = re.compile(r"(?<=[。！？!?；;\n])")


def split_sentences(text: str) -> list[str]:
    """按段落 → 句末标点切成语义单元，避免原实现按固定字符数把句子拦腰切断。"""
    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        for s in _SENT_BOUNDARY.split(para):
            s = s.strip()
            if s:
                units.append(s)
    return units


def _tail_overlap(text: str, overlap: int) -> str:
    """取末尾 overlap 字符，并尽量从最近一个句子边界开始（滑动窗口 overlap）。

    踩坑：若 tail 恰好以句末标点结尾，`rfind` 会命中最后一个字符，
    `tail[cut+1:]` 得到空串 —— overlap 静默失效，且症状很难从指标上看出来。
    所以边界搜索要排除末尾字符；找不到内部边界时直接返回整段 tail（字符级 overlap）。
    """
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    cut = max((tail.rfind(c, 0, len(tail) - 1) for c in "。！？\n"), default=-1)
    return tail[cut + 1:].strip() if cut >= 0 else tail


def chunk_documents(
    docs: list[tuple[str, str, str]],
    max_chars: int = config.CHUNK_MAX_CHARS,
    min_chars: int = config.CHUNK_MIN_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    """句子感知的贪心合并切分 + chunk overlap。

    相比原实现四处改进（都是主流 RAG 的标配）：
    1) 先切语义单元再合并，不再 `para[i:i+max_chars]` 硬切句子；
    2) 相邻 chunk 保留 overlap 字符，缓解边界语义丢失；
    3) chunk_id 用每文档计数器 O(1) 生成（原来是每次全表扫描的 O(N²)）；
    4) 每块记录 parent 全文与 source 路径，支持 parent-document retrieval
       （小 chunk 检索 / 大 chunk 生成）与引用溯源。
    """
    chunks: list[Chunk] = []
    step = max(1, max_chars - overlap)
    for doc_id, title, body in docs:
        units = split_sentences(body)
        buf: list[str] = []
        buf_len = 0
        counter = 0

        def flush() -> str:
            nonlocal buf, buf_len, counter
            if not buf:
                return ""
            text = "\n".join(buf)
            chunks.append(Chunk(
                chunk_id=f"{doc_id}#c{counter}",
                doc_id=doc_id, title=title,
                text=f"【{title}】{text}",
                parent=body, source=f"{doc_id}.md",
            ))
            counter += 1
            carry = _tail_overlap(text, overlap)
            buf, buf_len = [], 0
            return carry

        for unit in units:
            if len(unit) > max_chars:
                # 单句仍超长：退化为带 overlap 的字符滑窗，保证内容不丢
                flush()
                for i in range(0, len(unit), step):
                    piece = unit[i:i + max_chars]
                    if not piece:
                        break
                    chunks.append(Chunk(
                        chunk_id=f"{doc_id}#c{counter}",
                        doc_id=doc_id, title=title,
                        text=f"【{title}】{piece}",
                        parent=body, source=f"{doc_id}.md",
                    ))
                    counter += 1
                continue
            if buf_len + len(unit) > max_chars and buf_len >= min_chars:
                carry = flush()
                if carry:
                    buf, buf_len = [carry], len(carry)
            buf.append(unit)
            buf_len += len(unit)
        flush()
    return chunks


def fingerprint(chunks: list[Chunk]) -> str:
    """语料指纹：索引持久化时校验「索引是否与当前语料一致」，防止静默用旧索引。"""
    import hashlib

    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda x: x.chunk_id):
        h.update(f"{c.chunk_id}\0{c.text}".encode("utf-8"))
    return h.hexdigest()[:16]


def save_chunks(chunks: list[Chunk], index_dir: Path | None = None) -> Path:
    """把切分结果 + 语料指纹持久化为 JSON（带版本，兼容旧格式读取）。"""
    import json

    index_dir = index_dir or config.INDEX_DIR
    index_dir.mkdir(parents=True, exist_ok=True)
    out = index_dir / "chunks.json"
    payload = {
        "version": 2,
        "fingerprint": fingerprint(chunks),
        "n_chunks": len(chunks),
        "chunks": [c.__dict__ for c in chunks],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def load_chunks(index_dir: Path | None = None) -> list[Chunk]:
    import json

    path = (index_dir or config.INDEX_DIR) / "chunks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["chunks"] if isinstance(data, dict) else data   # 兼容 v1 纯数组
    return [Chunk(**d) for d in items]
