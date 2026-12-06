# 知识库 RAG 系统：自研检索核心 + LangGraph 编排

一个面向 AI 实习求职的完整 RAG 项目：检索核心（BM25 / 向量 / RRF 混合 / 两阶段重排 /
查询变换 / 纠错门控）**全部自研**，外层流程编排使用 **LangGraph**，生成端接 **DeepSeek**。
自带 18 篇三大项目联合技术文档（56 个 chunk）、两套独立评测集、**33 项算法正确性自测 + 39 项工业契约自测**。
当前联合知识库评测使用 `--eval-set project`；无 API key 也能零成本复现检索实验。

## 项目亮点（面试叙事）

1. **懂原理**：BM25、TF-IDF 余弦检索、RRF、MMR、parent-document、引用校验都是手写实现，
   不是调 LangChain 黑盒——面试官追问任何一层都能展开讲；
2. **有正确性自测**：`tests/test_correctness.py` 断言的是算法定义本身
   （IDF 非负 / TF 饱和 / 长度惩罚 / RRF 单调 / L2 归一 / overlap 生效 /
   nDCG ≤ 1 / 引用越界 / 全 OOV 不误召回），不依赖评测集分数，能真正拦住回归 bug。
   写这套测试时逮到过两个静默 bug：nDCG 曾算出 1.396（>1）、
   chunk overlap 在句号结尾时切出空串而完全失效；
3. **有实验，且敢报负结果**：5 路检索器 × 4 种 pipeline，基线集与挑战集分组报告。
   基线集 recall@3 常年 100% 属于"送分题"，所以专门做了口语改述 / 跨文档多跳 /
   主题词命中但答案不在语料的挑战集；MMR 重排与规则版 RAG-Fusion 在本语料上
   **都没有带来增益**，报告如实记录并分析原因，不粉饰；
4. **零成本可跑**：没有 API key 时生成端降级为抽取式兜底、向量端用本地 TF-IDF，
   检索评测与正确性自测完全不花钱——检索才是 RAG 的效果瓶颈；
5. **按工业标准收口，不只是"能跑"**：两阶段检索「粗召回 20 → 精排全序 → 下游限流去重取 4」
   （不是先取 4 条再重排；遵循 rerank → diversify/limit → assemble）、
   按文档限流（同一篇最多 2 块，砍掉超额块后能从候选尾部回填）、
   LLM/embedding 客户端带超时 + 指数退避重试 + 批量请求 + 进程内缓存、
   生成失败自动降级并标 `degraded`、每条回答带 `trace_id` 与分阶段耗时。
   这些性质由 `tests/test_industrial.py`（39 项）单独守着，
   和"算法正确"是两套不同的关。

## 主流知识点落地清单

| 知识点 | 落地位置 | 说明 |
|---|---|---|
| 句子感知切分 + chunk overlap | `rag/chunking.py` | 先切语义单元再贪心合并，避免把句子拦腰切断 |
| 可回溯元数据 / parent-document | `Chunk.parent` / `source` / `NaiveRAG(use_parent=True)` | 小 chunk 检索、大 chunk 生成 |
| 索引指纹 | `fingerprint()` / `chunks.json` v2 | 校验索引与语料是否一致，兼容 v1 纯数组 |
| 加权 RRF 混合检索 | `HybridRetriever(weights=...)` | 只看排名不看分数，规避量纲不一致 |
| 两阶段重排（MMR / LLM reranker） | `rag/rerank.py` | `fetch_k=20` 粗召回 → 输出**精排全序** → 下游 `dedupe_by_doc(2)` → `top_k=4`；LLM pointwise 并发打分（rubric / temperature=0 / 0-1 与 0-100 制归一化 / 失败给统一常量不回退粗排分）；离线降级 MMR |
| 顺序契约 + 门控量纲解耦 | `test_industrial.py` / `CorrectiveRAG` | 下游禁止按原始分数重排（有源码级断言）；两阶段路径跳过绝对分数门控，改由语义 judge / coverage 判断 |
| 按文档限流（rerank 之后独立后处理，**全链路只执行一次**） | 定义 `rag/retrievers.py:24`，**唯一调用** `rag/pipelines.py:91` | 函数放在 retrievers.py 只是历史归属，三个 retriever 的 `search` 都不调用它；重排后按来源限流再取 top_k，砍掉超额块后仍能从候选尾部回填 |
| 超时 / 重试 / 批处理 / 缓存 | `rag/llm.py` / `rag/embeddings.py` | 指数退避 + jitter，401/400 不重试；embedding 按批请求并走 LRU |
| 生成失败降级 | `NaiveRAG._generate` | 上游异常 → 抽取式兜底 + `degraded=True`，链路不崩 |
| 结构化可观测性 | `rag/observability.py` | JSON 行日志、`trace_id`、`retrieve/rerank/generate` 分段耗时、p95 |
| 上下文字符预算 + 编号引用 + 引用校验 | `rag/llm.py` | 控制 prompt 长度上界，检测 `[n]` 越界 |
| RAG-Fusion / 多查询分解 | `rag/query_transform.py` | 多视角子查询 + RRF 融合 |
| HyDE / query rewrite | `rag/hyde.py` / `graph_app.py` | 离线显式降级，不把兜底文案伪装成假设文档 |
| CRAG 两级门控 | `CorrectiveRAG` | LLM judge（语义）/ 覆盖率（降级）+ 检索分数下限 |
| 完整 IR 指标 | `rag/evaluate.py` | recall@k、MRR@10、nDCG@5、context_precision@3、gold_coverage@5/10 |
| 挑战集分组评测 | `eval/qa_eval_challenge.jsonl` | 暴露送分题掩盖的真实差距 |

## 架构

```
用户问题
   │
   ▼
┌──────────────────── 自研检索核心（rag/）────────────────────┐
│  BM25（jieba+IDF）    TF-IDF向量（numpy余弦）                 │
│        └──── 加权 RRF 融合 ────┬── RAG-Fusion 多查询 ──┐      │
│                               ▼                        │      │
│              两阶段重排：MMR / LLM reranker             │      │
│              查询变换：HyDE / 多查询分解 / step-back     │      │
└──────────────────────────┼──────────────────────────────────┘
                           ▼
┌──────────────── Pipeline / LangGraph 状态机 ─────────────────┐
│  retrieve → grade(检索质量门控) ─┬─→ generate（上下文预算+引用）│
│                    │ 不足      └─→ rewrite → retrieve（重试1次）│
│                    └──────────────→ refuse（宁拒答不编造）     │
└──────────────────────────────────────────────────────────────┘
```

## 快速开始

```bash
pip install -r requirements.txt

# 0. 算法正确性自测（33 项断言，无 key、零成本，最该先跑）
python tests/test_correctness.py

# 0.5 工业契约自测（39 项：候选池 / 限流回填 / 顺序契约 / LLM 打分归一化与失败隔离 / 门控解耦 / 重试 / 降级 / 缓存）
python tests/test_industrial.py

# 1. 冒烟测试
python tests/test_smoke.py

# 2. 联合知识库评测：5 路检索器 × 基线/挑战两组
python scripts/run_eval.py --eval-set project --skip-llm  # 零成本，生成 eval_report_project_retrieval.md
python scripts/run_eval.py --eval-set project            # 接真实模型跑端到端，生成 eval_report_project.md

# 旧学习笔记评测集仅用于历史复现，不适用于当前语料
python scripts/run_eval.py                 # legacy，生成 runs/eval_report.md

# 3. 配置 DeepSeek 后跑真实生成端（同一条命令，指标自动换成真模型）
copy .env.example .env   # 填入 DEEPSEEK_API_KEY；占位 key 会被自动过滤
python scripts/run_eval.py

# 4. 命令行问答 / LangGraph 状态机演示
python scripts/run_rag.py "KV cache 为什么能加速生成？" --mode crag --retriever hybrid
python graph_app.py "HyDE 的原理是什么？"
```

## 实验结果

### 当前联合知识库（18 篇 → 56 个 chunk）

评测文件：`eval/qa_eval_project.jsonl`（30 题）与 `eval/qa_eval_project_challenge.jsonl`（15 题）。
报告：`runs/eval_report_project_retrieval.md`。基线集 TF-IDF MRR@10 为 0.913；
挑战集 Hybrid+MMR MRR@10 为 0.783、recall@3 为 90%。这组数字仅对应当前语料与离线词面向量。

### 历史实验（迁移前 24 篇笔记 → 47 个 chunk）

以下数字来自 `runs/eval_report.md`，只用于复现旧实验。旧基线集 17 题，旧挑战集 13 题。

### 基线集检索（零成本）

| 检索器 | recall@1 | recall@3 | MRR@10 | nDCG@5 | ctx_precision@3 |
|---|---|---|---|---|---|
| BM25 | 64.29% | 100.00% | 0.810 | 0.859 | 54.76% |
| TF-IDF 向量 | **85.71%** | 100.00% | **0.917** | **0.938** | **59.52%** |
| Hybrid(RRF) | 64.29% | 100.00% | 0.810 | 0.859 | 54.76% |
| Hybrid+MMR 重排 | 64.29% | 92.86% | 0.792 | 0.845 | 50.00% |
| RAG-Fusion(多查询) | 64.29% | 100.00% | 0.821 | 0.868 | 57.14% |

### 挑战集检索（真正有区分度）

| 检索器 | recall@1 | recall@3 | MRR@10 | nDCG@5 | ctx_precision@3 |
|---|---|---|---|---|---|
| BM25 | **70.00%** | **90.00%** | **0.825** | **0.871** | 36.67% |
| TF-IDF 向量 | 70.00% | 90.00% | 0.803 | 0.839 | **43.33%** |
| Hybrid(RRF) | 70.00% | 90.00% | 0.825 | 0.851 | 40.00% |
| Hybrid+MMR 重排 | 70.00% | 90.00% | 0.825 | 0.869 | 40.00% |
| RAG-Fusion(多查询) | 60.00% | 80.00% | 0.717 | 0.735 | 33.33% |

### 端到端（离线抽取式兜底）

| Pipeline | 基线关键词命中 | 基线拒答 | 挑战关键词命中 | 挑战拒答 |
|---|---|---|---|---|
| Naive+Hybrid | 97.50% | 0% | 100.00% | 0% |
| CRAG+Hybrid | 97.50% | 0% | 100.00% | 0% |
| Naive+Rerank（检索器层两阶段） | 97.50% | 0% | 100.00% | 0% |
| Naive+Rerank（管线内两阶段，等价） | 97.50% | 0% | 100.00% | 0% |
| Naive+RAG-Fusion | 97.50% | 0% | 77.27% | 0% |

> 两行 Rerank 数字完全一致，是**故意的**：证明「重排只在一处组装」的重构没有改变语义
> （检索器层 `RerankRetriever` 与 pipeline 注入 `reranker=` 走同一条「20 条精排全序 → 下游限流取 4」路径）。
> 离线兜底时答案由检索原文拼接而成，「关键词命中率」衡量的是**检索证据覆盖度**，
> 不等于真实大模型的生成质量；配置 key 后引用率与忠实度指标才有完整意义。

**五个值得在面试里讲的实验发现：**

1. **100% recall 是评测集造成的幻觉**。基线集问题几乎是文档标题/首句复述，
   47 个 chunk 的索引下 top-10 已覆盖约 21%，recall 类指标天然饱和。
   换到口语改述的挑战集后 recall@3 从 100% 降到 90%，nDCG@5 与 MRR 才拉开差距。
   结论：评测集分布决定你能看到什么，先造有区分度的题再谈调优；
2. **MMR 重排是负结果**。ctx_precision@3 持平、recall@3 不变甚至略降。
   原因是本语料每篇只切 1~3 块，候选池里几乎没有近重复片段——
   MMR 的多样性惩罚没有可压制的对象，只压掉了本来相关的同文档切片。
   重排不是万灵药，要先看候选分布再决定 λ；
3. **规则版 RAG-Fusion 反而最差**（挑战集 MRR 0.717 vs Hybrid 0.825）。
   零成本 `rule_decompose` 把口语问题切成零散词，引入噪声召回。
   多查询融合的收益依赖改写质量，接真实 LLM 改写才谈得上增益——
   这是个诚实且有价值的消融结论；
4. **精确词匹配在口语场景下反而赢过向量**：挑战集 BM25 MRR 0.825 与 Hybrid 持平、
   高于 TF-IDF 0.803；而基线集 TF-IDF 明显领先。检索器没有绝对优劣，
   是相对查询分布而言的——这正是要做两套评测集的理由；
5. **词面覆盖率判断不了"语义能否回答"，所以离线版如实报 0% 拒答**。
   实测覆盖率在两类问题上分布完全重叠：可回答问题最低 0.23、不可回答最高 0.97
   （c11~c13 主题词全命中，但语料里根本没有年份 / 实测延迟 / 准确率数字）。
   曾经把阈值设成 0.4，结果误拒了 4 道明明能答的题——这正是 CRAG 论文要用
   检索评估器（语义判断）的原因。现在离线版把覆盖率降为「查询词一个都没命中」
   的极端兜底，并在 `RAGAnswer.degraded` 上标记「语义门控未生效」，不冒充 CRAG；
   配置 key 后 LLM judge 接管，拒答指标才有意义。**宁可暴露短板，也不拿失效的
   启发式凑一个好看的数字**。

## 目录结构

```
RAG/
├── rag/                       # 自研检索核心（无框架依赖）
│   ├── chunking.py            #   句子感知切分 + overlap + parent/source + 索引指纹
│   ├── bm25.py                #   Okapi BM25 + IDF 加权覆盖率
│   ├── embeddings.py          #   Embedding 抽象：本地 TF-IDF / OpenAI 兼容 API
│   ├── vector_store.py        #   numpy 余弦检索（过滤非正相似度）
│   ├── retrievers.py          #   BM25 / Vector / 加权 RRF Hybrid（限流函数仅定义于此，调用在 pipelines）
│   ├── rerank.py              #   MMR / LLM pointwise 并发打分 / RerankRetriever（粗召回 20 → 精排全序）
│   ├── query_transform.py     #   多查询分解 + RAG-Fusion
│   ├── hyde.py                #   HyDE（离线显式降级）
│   ├── pipelines.py           #   NaiveRAG / HyDERAG / CorrectiveRAG（两级门控 + 降级）
│   ├── llm.py                 #   DeepSeek（超时/重试/温度可覆写）+ 抽取式兜底 + 引用校验
│   ├── evaluate.py            #   recall/MRR/nDCG/ctx_precision/gold_coverage + 报告
│   ├── observability.py       #   JSON 行日志 / trace_id / 分段耗时 / p95
│   └── config.py              #   .env 加载 / 占位 key 过滤 / 全部超参数与阈值
├── graph_app.py               # LangGraph 状态机（retrieve→grade→generate/rewrite/refuse）
├── data/corpus/               # 18 篇 mini-GPT / RAG / Agent 联合技术文档
├── eval/qa_eval_project.jsonl # 联合知识库基线集 30 题
├── eval/qa_eval_project_challenge.jsonl # 联合知识库挑战集 15 题
├── eval/qa_eval.jsonl         # legacy 旧笔记基线集 17 题
├── eval/qa_eval_challenge.jsonl  # legacy 旧笔记挑战集 13 题
├── scripts/                   # build_index / run_rag / run_eval
├── tests/test_smoke.py        # 零成本冒烟
├── tests/test_correctness.py  # 33 项算法正确性自测
├── tests/test_industrial.py   # 39 项工业契约自测（含顺序契约 / LLM 打分路径 / 门控解耦）
└── runs/eval_report.md        # 分组实验报告（一键生成）
```

## 后续路线图（按面试价值排序）

- [x] 两阶段重排（MMR / LLM reranker）—— 已落地，本语料为**负结果**，见发现 2
- [x] 多查询 RAG-Fusion —— 已落地，规则版为负结果，见发现 3
- [x] 挑战集分组评测 + 完整 IR 指标 + 正确性自测
- [x] 工业级收口：两阶段候选池（20→精排全序→4）、文档限流与回填、超时/重试/批处理/缓存、
      生成失败降级、trace_id + 分段耗时（`tests/test_industrial.py` 守着）
- [ ] **接入真实 embedding**（智谱 embedding-3 / BGE，改 `.env` 即可）——
      验证 TF-IDF 在基线集领先的结论是否翻转；
- [ ] **接入 cross-encoder reranker**（bge-reranker）——
      并把语料切成"一篇几十块"以制造近重复候选，重新检验 MMR/重排的收益；
- [ ] **扩容语料到 500+ chunk**——让 recall@3 与 gold_coverage@5 脱离饱和区；
- [ ] **RAGAS 忠实度评估**：接 key 后评估生成端幻觉率；
- [ ] **Agentic RAG**：把"是否检索/检索什么"交给 LLM 决策（LangGraph 天然支持）；
- [ ] **ColBERT / RAPTOR**：语料里有笔记，可作为进阶索引结构的实现参照。
