"""LangGraph 编排层（混合方案的外框）。

自研检索核心（rag/ 包）负责「怎么搜」；
LangGraph 负责「流程怎么走」——状态机式的多步编排：
    retrieve → grade（检索质量门控）→ generate（生成）
                    ↓ 质量不足
               rewrite（改写查询）→ retrieve（最多重试 1 次）→ refuse（拒答）

面试话术：为什么用 LangGraph 而不是裸写循环？
- 状态机可视化、可打断恢复（checkpoint）、方便后续扩展成多 Agent；
- 把「控制流」和「数据流」解耦，新增节点（如 rerank、web 兜底）只改图不改业务。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

# graph_app.py 位于项目根目录，parents[0] 才是项目根；原实现写成 parents[1]
# （指向上级目录），靠 Python 自动把脚本目录加入 sys.path 才侥幸能跑。
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from rag import (BM25Retriever, CorrectiveRAG, HybridRetriever, VectorRetriever,
                 chunk_documents, get_embedding, get_llm, load_corpus)

# LangGraph 没装时的降级提示（rag/ 核心不依赖它，仍可全功能运行）
try:
    from langgraph.graph import END, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class GraphState(TypedDict):
    question: str       # 原始问题，生成端始终用它
    query: str          # 检索用查询，rewrite 只改这个（不再污染原问题）
    docs: list          # list[(Chunk, float)]
    verdict: str        # "relevant" / "irrelevant"
    evidence: str       # 门控判据，便于观测
    answer: str
    hops: int           # 已重试次数


def initial_state(question: str) -> GraphState:
    return {"question": question, "query": question, "docs": [], "verdict": "",
            "evidence": "", "answer": "", "hops": 0}


def build_rag_graph(retriever, llm, top_k: int = 4, max_retries: int = 1, reranker=None):
    """构建 retrieve → grade → generate / rewrite → (retrieve | refuse) 状态机。"""
    rag = CorrectiveRAG(retriever, llm, top_k, reranker=reranker)

    def retrieve(state: GraphState) -> dict:
        hits = retriever.search(state.get("query") or state["question"], top_k)
        return {"docs": hits, "hops": state.get("hops", 0)}

    def grade(state: GraphState) -> dict:
        """检索质量门控：复用 CorrectiveRAG 的两级判据（LLM 评估器 / 覆盖率降级）。"""
        docs = state["docs"]
        if not docs:
            return {"verdict": "irrelevant", "evidence": "empty-retrieval"}
        relevant, evidence = rag._is_relevant(state["question"], docs[0][0])
        return {"verdict": "relevant" if relevant else "irrelevant", "evidence": evidence}

    def generate(state: GraphState) -> dict:
        from rag.llm import build_rag_prompt
        docs = state["docs"]
        if reranker is not None:
            docs = reranker.rerank(state["question"], docs, top_k)
        contexts = [c.text for c, _ in docs]
        result = llm.generate(build_rag_prompt(state["question"], contexts))
        return {"answer": result.answer, "docs": docs}

    def rewrite(state: GraphState) -> dict:
        """查询改写重试：分词去噪 + 去重重组（CRAG 的 query rewrite 简化版）。"""
        from rag.bm25 import tokenize
        words = tokenize(state.get("query") or state["question"])
        new_q = " ".join(dict.fromkeys(words)) or state["question"]
        return {"query": new_q, "hops": state.get("hops", 0) + 1}

    def refuse(state: GraphState) -> dict:
        return {"answer": (f"知识库中未找到相关信息。"
                           f"（检索质量门控重试 {state.get('hops', 0)} 次仍未通过；"
                           f"最后判据：{state.get('evidence', 'n/a')}）")}

    def route_after_grade(state: GraphState) -> str:
        return "generate" if state["verdict"] == "relevant" else "rewrite"

    def route_after_rewrite(state: GraphState) -> str:
        return "retrieve" if state["hops"] <= max_retries else "refuse"

    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("generate", generate)
    g.add_node("rewrite", rewrite)
    g.add_node("refuse", refuse)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade,
                            {"generate": "generate", "rewrite": "rewrite"})
    g.add_conditional_edges("rewrite", route_after_rewrite,
                            {"retrieve": "retrieve", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


def main():
    """演示：python graph_app.py "什么是 KV cache？" """
    question = sys.argv[1] if len(sys.argv) > 1 else "KV cache 的作用是什么？"

    chunks = chunk_documents(load_corpus())
    if not chunks:
        raise SystemExit(
            "data/corpus/ 为空：请先放入 Markdown 语料（每篇一个 .md，首行 # 标题），"
            "再运行 scripts/build_index.py。"
        )
    embedding = get_embedding()
    retriever = HybridRetriever([
        VectorRetriever(chunks, embedding),
        BM25Retriever(chunks),
    ])
    llm = get_llm()

    if HAS_LANGGRAPH:
        app = build_rag_graph(retriever, llm)
        state = app.invoke(initial_state(question))
        print("=" * 50)
        print("问题：", question)
        print("回答：", state["answer"])
        print("来源：", sorted({c.doc_id for c, _ in state.get("docs", [])}))
        print("门控判据：", state.get("evidence", "n/a"), "| 重试次数：", state.get("hops", 0))
        print("=" * 50)
    else:
        # LangGraph 未安装：直接用自研 CorrectiveRAG 兜底（逻辑一致）
        rag = CorrectiveRAG(retriever, llm)
        ans = rag.run(question)
        print("=" * 50)
        print("（LangGraph 未安装，使用自研 pipeline）")
        print("问题：", question)
        print("回答：", ans.answer)
        print("来源：", sorted(set(ans.sources)))
        print("=" * 50)


if __name__ == "__main__":
    main()
