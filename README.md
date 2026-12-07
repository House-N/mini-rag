# 知识库 RAG 系统

一个面向技术文档知识库的检索增强生成（RAG）系统。检索核心全部自研实现，流程编排基于 LangGraph，生成端通过 OpenAI 兼容接口接入 DeepSeek。未配置 API key 时自动使用本地 TF-IDF 向量与抽取式回答，检索实验与自测可完全离线复现。

## 项目简介

| 层 | 实现 |
|---|---|
| 索引 | 18 篇技术文档 → 56 个 chunk；句子感知切分 + overlap，保留 `parent` / `source` 可回溯元数据与索引指纹 |
| 检索 | Okapi BM25（jieba + IDF）、numpy 余弦向量检索、加权 RRF 混合、RAG-Fusion 多查询分解 |
| 重排 | 两阶段：粗召回 20 条 → 精排全序（MMR / LLM pointwise 并发打分）→ 按文档限流去重 → 取 top_k=4 |
| 生成 | 上下文字符预算、编号引用与引用越界校验；上游异常时降级为抽取式回答并标记 `degraded` |
| 编排 | LangGraph 状态机：`retrieve → grade → generate / rewrite → retrieve / refuse` |
| 工程收口 | 超时 + 指数退避重试（401 / 400 不重试）、批量请求 + 进程内缓存、`trace_id` 与分阶段耗时（p95） |
| 质量保障 | 33 项算法正确性自测 + 39 项工业契约自测；基线集 / 挑战集分组评测 |

## 工作流程

```mermaid
flowchart TD
    Q["用户问题"] --> T["查询变换<br/>HyDE / 多查询分解 / step-back"]
    T --> R["混合检索<br/>BM25 + TF-IDF 向量 + 加权 RRF"]
    R --> P["两阶段重排<br/>粗召回 20 → 精排全序<br/>按文档限流去重 → top_k 4"]
    P --> G["检索质量门控<br/>语义 judge / 覆盖率"]
    G -->|"充分"| A["生成<br/>上下文预算 + 编号引用 + 引用校验"]
    G -->|"不足"| W["查询改写 → 重新检索（限 1 次）"]
    W --> G
    G -->|"仍不足"| F["拒答"]
    A --> O["回答 + trace_id + 分段耗时"]
```

两阶段重排遵循固定顺序 `rerank → diversify/limit → assemble`：精排输出全序后，下游按来源文档限流（同一篇最多 2 块，砍掉超额块后可从候选尾部回填），禁止按原始分数重新排序。该约束由 `tests/test_industrial.py` 以源码级断言守护。

## 快速开始

```bash
pip install -r requirements.txt

# 可选：持久化索引（语料位于 data/corpus/；评测会自行切分，无需预先构建）
python scripts/build_index.py

# 自测
python tests/test_correctness.py
python tests/test_industrial.py

# 检索评测（离线，不调用模型）
python scripts/run_eval.py --eval-set project --skip-llm

# 端到端评测（配置 API key 后生成端自动切换为真实模型）
python scripts/run_eval.py --eval-set project

# 命令行问答 / LangGraph 状态机
python scripts/run_rag.py "KV cache 为什么能加速生成？" --mode crag --retriever hybrid
python graph_app.py "HyDE 的原理是什么？"
```

接入真实生成端：将 `.env.example` 复制为 `.env`，填入 `DEEPSEEK_API_KEY`（可选配置 `DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL` 与 Embedding 接口）。占位 key 会被自动过滤，系统保持离线降级。

## 评测

评测集分两组：`eval/qa_eval_project.jsonl`（基线集 30 题）与 `eval/qa_eval_project_challenge.jsonl`（挑战集 15 题，覆盖口语改述、跨文档多跳、主题词命中但语料无答案）。指标包含 recall@k、MRR@10、nDCG@5、context_precision@3、gold_coverage。

报告输出至 `runs/eval_report_project_retrieval.md`（检索）与 `runs/eval_report_project.md`（端到端）。当前语料下，基线集 TF-IDF 的 MRR@10 为 0.913；挑战集 Hybrid+MMR 的 MRR@10 为 0.783、recall@3 为 90%。`eval/qa_eval.jsonl` 与 `eval/qa_eval_challenge.jsonl` 为迁移前语料的历史评测集，仅用于复现旧实验，不适用于当前知识库。

## 目录结构

```
rag/
├── chunking.py          句子感知切分 + overlap + parent/source 元数据 + 索引指纹
├── bm25.py              Okapi BM25 + IDF 加权覆盖率
├── embeddings.py        本地 TF-IDF / OpenAI 兼容 Embedding API
├── vector_store.py      numpy 余弦检索
├── retrievers.py        BM25 / Vector / 加权 RRF Hybrid
├── rerank.py            MMR / LLM pointwise 并发打分 / 两阶段重排
├── query_transform.py   多查询分解 + RAG-Fusion
├── hyde.py              HyDE（离线时显式降级）
├── pipelines.py         NaiveRAG / HyDERAG / CorrectiveRAG
├── llm.py               生成端 + 抽取式兜底 + 引用校验
├── evaluate.py          IR 指标与分组报告
├── observability.py     JSON 行日志 / trace_id / 分段耗时
└── config.py            配置加载与阈值
graph_app.py             LangGraph 状态机
data/corpus/             知识库语料
eval/                    基线集与挑战集
scripts/                 build_index / run_rag / run_eval
tests/                   冒烟 / 算法正确性 / 工业契约
```

## 环境

Python 3.10+；依赖见 `requirements.txt`。`.env` 与运行产物不纳入版本控制。
