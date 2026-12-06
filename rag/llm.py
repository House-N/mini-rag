"""LLM 抽象层。

设计要点（面试话术）：
- 生成端可插拔：配置了 DEEPSEEK_API_KEY 就走真实大模型；
- 没有	key 时降级为 ExtractiveLLM（抽取式兜底，直接返回检索到的原文），
  目的不是替代生成，而是让「检索链路开发与评测」不依赖任何付费 API——
  RAG 的效果瓶颈 80% 在检索端，检索评测（recall@k / MRR）完全不需要 LLM。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Sequence, Protocol

from . import config
from .observability import Timer, debug, warn


@dataclass
class LLMResult:
    answer: str
    model_name: str
    usage: dict = field(default_factory=dict)   # {prompt_tokens, completion_tokens, total_tokens}


class LLM(Protocol):
    def generate(self, prompt: str, system: str = "") -> LLMResult: ...


def _with_retry(fn, *, op: str, retries: int, base_s: float):
    """指数退避重试（带 jitter）。

    只重试「可恢复」的异常（网络抖动 / 429 / 5xx）。工业实现必须区分
    可重试与不可重试：鉴权失败（401）重试三次只是把错误拖慢三倍，
    所以 `_fatal` 里列出的异常直接抛出。
    """
    fatal = ("AuthenticationError", "PermissionDeniedError", "BadRequestError")
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:                      # noqa: BLE001
            last = e
            if type(e).__name__ in fatal or attempt >= retries:
                raise
            delay = base_s * (2 ** attempt) + random.uniform(0, 0.1)
            warn("llm_retry", op=op, attempt=attempt + 1, delay_s=round(delay, 2),
                 error=f"{type(e).__name__}: {str(e)[:120]}")
            time.sleep(delay)
    raise last  # pragma: no cover —— 逻辑上不可达


class DeepSeekLLM:
    """OpenAI 兼容接口调用 DeepSeek（langchain-openai / openai 客户端均可，这里用 openai 官方客户端）。

    工业要点：显式超时 + 应用层重试（SDK 自带重试关掉，避免两层重试叠乘）。
    """

    is_offline = False

    def __init__(self, api_key: str = "", base_url: str = "", model: str = "",
                 timeout: float = config.LLM_TIMEOUT_S,
                 max_retries: int = config.LLM_MAX_RETRIES,
                 temperature: float = config.LLM_TEMPERATURE, client=None):
        from openai import OpenAI  # 延迟导入，无 key 时不依赖

        self.model = model or config.DEEPSEEK_MODEL
        self.model_name = self.model      # 统一暴露 model_name，评测脚本不再拿到 "llm"
        self.max_retries = max_retries
        self.temperature = temperature    # 生成端 0.3；重排打分由调用方覆写为 0.0
        # client 可注入：单测能塞一个「前两次抛异常、第三次成功」的假客户端，
        # 否则重试逻辑只能靠真实网络故障来验证 —— 这是不可测的写法。
        self.client = client or OpenAI(
            api_key=api_key or config.DEEPSEEK_API_KEY,
            base_url=base_url or config.DEEPSEEK_BASE_URL,
            timeout=timeout,
            max_retries=0,                # 重试由本层统一负责
            # httpx2 2.16+ 的 BrotliDecoder 会向 brotlicffi 传 output_buffer_limit，
            # 旧版 brotlicffi（<1.2）不支持，真实 API 返回 br 响应时会直接
            # TypeError。显式禁用 br、保留 gzip/deflate，避免依赖全局升级/猴补丁。
            default_headers={"Accept-Encoding": "gzip, deflate"},
        )

    def generate(self, prompt: str, system: str = "",
                 *, temperature: float | None = None) -> LLMResult:
        """temperature 可覆写：重排打分传 0.0 保证确定性，生成端用默认 0.3。"""
        temp = self.temperature if temperature is None else temperature
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        def _call():
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temp,
                max_tokens=600,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:                 # 空补全按可重试故障处理
                raise ValueError("模型返回空内容")
            return resp

        with Timer() as t:
            resp = _with_retry(_call, op="generate", retries=self.max_retries,
                               base_s=config.LLM_BACKOFF_BASE_S)
        usage = getattr(resp, "usage", None)
        debug("llm_call", model=self.model, ms=round(t.ms, 2),
              prompt_tokens=getattr(usage, "prompt_tokens", None),
              completion_tokens=getattr(usage, "completion_tokens", None))
        return LLMResult(
            answer=resp.choices[0].message.content.strip(),
            model_name=self.model,
            usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            },
        )


class ExtractiveLLM:
    """离线兜底：不做生成，按相关性顺序拼接检索到的原文片段。

    这样检索评测、冒烟测试、CI 全部零成本可跑。
    """

    is_offline = True
    model_name = "extractive-fallback"

    def generate(self, prompt: str, system: str = "") -> LLMResult:
        # prompt 里带有检索上下文，直接抽取「参考资料」部分返回
        marker = "参考资料："
        context = prompt.split(marker, 1)[1].strip() if marker in prompt else prompt
        answer = "（离线兜底模式，未接入大模型，以下为知识库中最相关的原文）\n" + context
        return LLMResult(answer=answer, model_name=self.model_name)


def get_llm() -> LLM:
    """有 key 用真模型，没有 key 自动降级，调用方无需关心。"""
    if config.DEEPSEEK_API_KEY:
        return DeepSeekLLM()
    return ExtractiveLLM()


def build_rag_prompt(question: str, contexts: Sequence[str],
                     max_chars: int = config.CONTEXT_MAX_CHARS) -> str:
    """统一 RAG 提示词：上下文预算压缩 + 编号引用 + 拒答约束。

    主流 RAG 的 context budgeting：检索回来的 chunk 总长可能远超模型窗口，
    按相关性顺序装填，超预算的整条丢弃；若首条本身就超预算则截断它，
    保证 prompt 长度有上界（也为后面的引用校验固定编号数量）。
    """
    kept: list[str] = []
    used = 0
    for c in contexts:
        if used >= max_chars:
            break
        piece = str(c).strip()[: max_chars - used]
        if not piece:
            continue
        kept.append(piece)
        used += len(piece)
    refs = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(kept))
    return (
        f"你是一个严谨的知识库问答助手。请只依据下面的参考资料回答问题，"
        f"并在答案中用 [编号] 标注引用来源。如果资料不足以回答，"
        f"直接回答「知识库中未找到相关信息」，不要编造。\n\n"
        f"问题：{question}\n\n参考资料：\n{refs}"
    )


def validate_citations(answer: str, n_contexts: int) -> dict:
    """轻量 faithfulness / 引用溯源检查（RAGAS 里 answer  groundedness 的离线近似）。

    检查生成答案中 `[n]` 编号是否越界、是否至少引用了一个证据；
    RAGAnswer.citations 会带上它，评测报告可据此统计「有据可依率」。
    """
    import re

    nums = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    valid = [n for n in nums if 1 <= n <= n_contexts]
    return {
        "n_citations": len(nums),
        "valid_citations": len(valid),
        "out_of_range": len(nums) - len(valid),
        "has_citation": bool(valid),
        "citation_coverage": len(set(valid)) / max(n_contexts, 1),
    }
