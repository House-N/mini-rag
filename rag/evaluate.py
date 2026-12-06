"""量化评估：检索指标 + 端到端指标。

检索指标（不需要 LLM，零成本）：
- recall@k：gold 文档的 chunk 是否出现在 top-k
- MRR@K（Mean Reciprocal Rank）：gold 文档首次命中的排名倒数之均值

端到端指标（有 key 走真模型 / 无 key 走兜底）：
- keyword_hit_rate：答案命中标准答案关键词条目的比例
- refusal_accuracy：不可回答问题是否正确拒答（判据：出现「未找到」等字样）
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .chunking import Chunk
from .retrievers import Retriever


@dataclass
class QAItem:
    id: str
    question: str
    type: str                 # answerable / unanswerable
    gold_doc: str             # 单跳 gold 文档 id（answerable 必填）
    gold_keywords: list[str]
    gold_docs: list[str] = field(default_factory=list)   # 多跳题的多个 gold 文档


def load_qa_items(path) -> list[QAItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(QAItem(
                id=d["id"], question=d["question"], type=d["type"],
                gold_doc=d.get("gold_doc", ""),
                gold_keywords=d.get("gold_keywords", []),
                gold_docs=d.get("gold_docs", []),
            ))
    return items


def eval_retrieval(retriever: Retriever, chunks: list[Chunk], qa_items: list[QAItem],
                   k_list: list[int] = (1, 3, 5)) -> dict:
    """文档级 recall@k / MRR@10 / nDCG@5 / context_precision@3。

    为什么补后两个指标（对标 RAGAS / 主流 IR 评测）：
    - recall@k 只看「有没有命中」，不区分第 1 名和第 3 名；nDCG 惩罚靠后的命中；
    - context_precision@k 衡量 top-k 里有多少比例真属于 gold 文档，直接暴露
      「召回一堆无关 chunk 塞满上下文」的问题 —— 这正是两阶段重排要解决的。
    两者都不需要 LLM，零成本可复现。
    """
    import math

    chunk2doc = {c.chunk_id: c.doc_id for c in chunks}
    hits = {k: 0 for k in k_list}
    rr_sum, ndcg_sum, cp_sum = 0.0, 0.0, 0.0
    cov5_sum, cov10_sum, n_answerable = 0.0, 0.0, 0

    for item in qa_items:
        if item.type != "answerable":
            continue
        n_answerable += 1
        gold_set = set(item.gold_docs) if item.gold_docs else (
            {item.gold_doc} if item.gold_doc else set())
        results = retriever.search(item.question, top_k=10)
        # chunk 级标记：同一个 gold 文档可能被切成多块，precision 视每一块都相关
        gold_flags = [1.0 if chunk2doc.get(c.chunk_id) in gold_set else 0.0
                      for c, _ in results]
        doc_rank = next((i + 1 for i, r in enumerate(gold_flags) if r > 0), None)
        for k in k_list:
            if doc_rank is not None and doc_rank <= k:
                hits[k] += 1
        if doc_rank is not None:
            rr_sum += 1.0 / doc_rank
        # nDCG@5 是「文档级」指标：每篇 gold 文档只在首次命中处计 1 次增益，
        # 同文档其余 chunk 计 0（否则 DCG > IDCG，会出现 nDCG > 1 的荒谬值）。
        # IDCG 按 gold 文档数排在前几位的理想情况计算，兼容多跳多 gold 题。
        seen: set[str] = set()
        dcg = 0.0
        for i, (c, _) in enumerate(results[:5]):
            d = chunk2doc.get(c.chunk_id)
            if d in gold_set and d not in seen:
                seen.add(d)
                dcg += 1.0 / math.log2(i + 2)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_set), 5)))
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0
        if gold_flags:
            cp_sum += sum(gold_flags[:3]) / min(3, len(gold_flags))
        # 多跳题专用：top-5 / top-10 里覆盖了多少比例的 gold 文档。
        # 单跳题等价于 recall@5 / recall@10；多跳题只有全部 gold 文档都进榜才得 1。
        for k, acc in ((5, "cov5"), (10, "cov10")):
            found = {chunk2doc.get(c.chunk_id) for c, _ in results[:k]
                     if chunk2doc.get(c.chunk_id) in gold_set}
            frac = len(found) / len(gold_set) if gold_set else 0.0
            if acc == "cov5":
                cov5_sum += frac
            else:
                cov10_sum += frac

    return {
        **{f"recall@{k}": hits[k] / max(n_answerable, 1) for k in k_list},
        "mrr@10": rr_sum / max(n_answerable, 1),
        "ndcg@5": ndcg_sum / max(n_answerable, 1),
        "context_precision@3": cp_sum / max(n_answerable, 1),
        "gold_coverage@5": cov5_sum / max(n_answerable, 1),
        "gold_coverage@10": cov10_sum / max(n_answerable, 1),
    }


def _is_refusal(answer: str) -> bool:
    return any(t in answer for t in ("未找到", "无法回答", "没有相关信息", "不足以回答"))


def eval_end_to_end(pipeline, qa_items: list[QAItem]) -> dict:
    """端到端问答：关键词命中率 / 拒答准确率 / 引用率 / 上下文支撑率。

    - citation_rate：答案是否带合法 [n] 引用（RAGAS groundedness 的离线近似）；
    - grounded_keyword_rate：标准答案关键词有多少能在检索到的上下文里找到，
      衡量「检索端是否真的把证据喂给了生成端」，与答案命中率解耦。
    """
    kw_hits, kw_total = 0, 0
    grounded_hits, citation_ok, n_answerable = 0, 0, 0
    refusal_ok, n_unanswerable = 0, 0
    details = []

    for item in qa_items:
        ans = pipeline.run(item.question)
        if item.type == "answerable":
            n_answerable += 1
            hit = sum(1 for kw in item.gold_keywords if kw in ans.answer)
            kw_hits += hit
            kw_total += len(item.gold_keywords)
            evidence = "\n".join(ans.contexts)
            grounded = sum(1 for kw in item.gold_keywords if kw in evidence)
            grounded_hits += grounded
            has_cite = bool(ans.citations.get("has_citation"))
            citation_ok += int(has_cite)
            details.append({"id": item.id, "refused": ans.refused, "kw_hit": hit,
                            "kw_total": len(item.gold_keywords),
                            "grounded": grounded, "has_citation": has_cite})
        else:
            n_unanswerable += 1
            ok = (not ans.refused and _is_refusal(ans.answer)) or ans.refused
            refusal_ok += int(ok)
            details.append({"id": item.id, "refused": ans.refused or _is_refusal(ans.answer)})

    return {
        "keyword_hit_rate": kw_hits / max(kw_total, 1),
        "refusal_accuracy": refusal_ok / max(n_unanswerable, 1),
        "citation_rate": citation_ok / max(n_answerable, 1),
        "grounded_keyword_rate": grounded_hits / max(kw_total, 1),
        "details": details,
    }


def _retrieval_rows(table: dict[str, dict]) -> list[str]:
    return [f"| {name} | {m.get('recall@1', 0):.2%} | {m.get('recall@3', 0):.2%} "
            f"| {m.get('recall@5', 0):.2%} | {m.get('mrr@10', 0):.3f} "
            f"| {m.get('ndcg@5', 0):.3f} | {m.get('context_precision@3', 0):.2%} "
            f"| {m.get('gold_coverage@5', 0):.2%} "
            f"| {m.get('gold_coverage@10', 0):.2%} |"
            for name, m in table.items()]


def _e2e_rows(table: dict[str, dict]) -> list[str]:
    return [f"| {name} | {m.get('keyword_hit_rate', 0):.2%} "
            f"| {m.get('refusal_accuracy', 0):.2%} "
            f"| {m.get('citation_rate', 0):.2%} "
            f"| {m.get('grounded_keyword_rate', 0):.2%} |"
            for name, m in table.items()]


_RET_HEADER = ["| 检索器 | recall@1 | recall@3 | recall@5 | MRR@10 | nDCG@5 | ctx_precision@3 | gold_cov@5 | gold_cov@10 |",
               "|---|---|---|---|---|---|---|---|---|"]
_E2E_HEADER = ["| Pipeline | 关键词命中率 | 拒答准确率 | 引用率 | 上下文支撑率 |",
               "|---|---|---|---|---|"]


def format_report(retrieval_table: dict[str, dict], e2e_table: dict[str, dict],
                  challenge_retrieval: dict[str, dict] | None = None,
                  challenge_e2e: dict[str, dict] | None = None,
                  notes: str = "") -> str:
    """把结果渲染成 markdown 报告；基线集与挑战集分组呈现，避免虚高指标掩盖差距。"""
    lines = ["# RAG 实验报告", "",
             "> 全部数字由 `python scripts/run_eval.py` 一键生成；无 API key 时生成端"
             "自动降级为抽取式兜底，端到端「关键词命中率」衡量的是检索证据覆盖度，"
             "不等于真实大模型的生成质量。", "",
             "## 1. 基线集：检索对比（零成本，无需 LLM）", ""] + _RET_HEADER
    lines += _retrieval_rows(retrieval_table)
    lines += ["", "## 2. 基线集：端到端对比", ""] + _E2E_HEADER
    lines += _e2e_rows(e2e_table) if e2e_table else ["| （--skip-llm 未运行）| - | - | - | - |"]

    if challenge_retrieval or challenge_e2e:
        lines += ["", "## 3. 挑战集（口语改述 / 跨文档多跳 / 主题词命中但答案不在语料）", "",
                  "基线集问题几乎是文档标题与首句的复述，recall@3 常年 100%，"
                  "无法区分检索器优劣。挑战集专门用来暴露真实差距。", ""]
        if challenge_retrieval:
            lines += ["### 3.1 检索"] + [""] + _RET_HEADER + _retrieval_rows(challenge_retrieval)
        if challenge_e2e:
            lines += ["", "### 3.2 端到端"] + [""] + _E2E_HEADER + _e2e_rows(challenge_e2e)
    if notes:
        lines += ["", "## 4. 结论与归因", "", notes]
    return "\n".join(lines) + "\n"
