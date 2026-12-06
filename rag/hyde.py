"""查询变换：HyDE（Hypothetical Document Embeddings）。

思想：答案和问题在向量空间里「距离不对称」——答案之间相似，问题与答案不像。
先让 LLM 生成一段「假设答案」，再用它去做向量检索，往往比直接用问题检索召回更准。
代价：多一次 LLM 调用 + 延迟；LLM 幻觉严重时假设文档会带偏检索方向。
"""
from __future__ import annotations

from .llm import LLM, ExtractiveLLM

HYDE_SYSTEM = "你是一个知识库问答助手，请直接输出一段对问题的假设性回答（150字以内），不要解释。"


def hyde_rewrite(question: str, llm: LLM) -> str:
    """生成假设文档；离线兜底模式下返回空串，由调用方回退到原始查询。

    踩坑：ExtractiveLLM 会把「（离线兜底模式…）」连同原问题一起返回，
    原先直接拼进检索 query 会污染词面、让 HyDE 评测失真却看不出来。
    显式降级比「假装跑了 HyDE」更诚实，也更符合可复现实验的要求。
    """
    if isinstance(llm, ExtractiveLLM) or getattr(llm, "is_offline", False):
        return ""
    out = llm.generate(question, system=HYDE_SYSTEM).answer.strip()
    return "" if not out or out.startswith("ERROR") else out
