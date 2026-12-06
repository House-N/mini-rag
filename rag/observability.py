"""结构化可观测性：JSON 行日志 + 阶段计时 + 分位数。

为什么自建而不引 structlog / prometheus：
- 项目刻意保持 5 个依赖（jieba / numpy / openai / langgraph / pytest），
  可观测性的核心诉求只有三条 —— **一行一条 JSON、带 trace_id、能算耗时**，
  标准库 40 行就够；换成真实服务时把 `_emit` 接到 OpenTelemetry / Loki 即可，
  调用点（`log_event` / `Timer`）不用改。

约定（面试可讲）：
- 日志一律写 stderr，stdout 留给业务输出（CLI 结果 / 报告），这样
  `python scripts/run_rag.py ... > answer.txt` 不会被日志污染；
- 默认级别 WARN，所以库被 import 或跑测试时是静默的；排查时用
  `RAG_LOG_LEVEL=INFO python ...` 打开；
- 事件名用下划线小写（`retrieve` / `rerank` / `llm_call`），字段名固定，
  便于后续聚合查询。
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextlib import contextmanager

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}
_MIN_LEVEL = _LEVELS.get(os.getenv("RAG_LOG_LEVEL", "WARN").upper(), 30)


def new_trace_id() -> str:
    """一次问答链路的追踪 ID（可透传到下游服务 / 日志平台）。"""
    return uuid.uuid4().hex[:12]


def _emit(level: str, event: str, **fields) -> None:
    if _LEVELS.get(level, 20) < _MIN_LEVEL:
        return
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "level": level,
        "event": event,
        **fields,
    }
    print(json.dumps(record, ensure_ascii=False, default=str), file=sys.stderr, flush=True)


def log_event(event: str, level: str = "INFO", **fields) -> None:
    _emit(level, event, **fields)


def debug(event: str, **fields) -> None:
    _emit("DEBUG", event, **fields)


def warn(event: str, **fields) -> None:
    _emit("WARN", event, **fields)


class Timer:
    """毫秒计时器：既当上下文管理器，也能手动 `stop()` 取耗时。

        with Timer() as t:
            hits = retriever.search(q, 20)
        timings["retrieve_ms"] = t.ms
    """

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.ms: float = 0.0

    def stop(self) -> float:
        self.ms = (time.perf_counter() - self._t0) * 1000
        return self.ms

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def percentile(values: list[float], q: float) -> float:
    """线性插值分位数（p50 / p95）。空列表返回 0，避免评测报告出现 NaN。"""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))
