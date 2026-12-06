# 自研 RAG 的完整请求链路

RAG 的全称是 Retrieval-Augmented Generation，即检索增强生成。它先外部检索证据，再让生成模型基于证据作答。相比只依赖参数记忆，RAG 更容易更新知识、定位来源，并在证据不足时拒答。但检索增强不等于消除幻觉：检索错了、证据被忽略或提示词约束不足，仍会产生错误答案。

## 本项目的请求流程

用户问题进入 `NaiveRAG.run` 后，默认使用原问题作为查询。检索器返回候选 chunk，若配置了 reranker，则先粗召回 20 条并输出精排全序。随后管线按顺序执行 `dedupe_by_doc(max_per_doc=2)`，同一文档最多保留两块；再取前 `top_k=4` 块。只有开启 `use_parent` 时，才用小 chunk 的父文档全文替换上下文。

接着 `build_rag_prompt` 将问题与带编号的上下文拼成提示词，要求模型只根据资料回答并标注引用。生成后执行 `validate_citations`，检查 `[n]` 是否越界。返回结果包含答案、来源、chunk id、检索分数、引用检查、降级标记、trace_id 和分阶段耗时。

## 三种 pipeline

NaiveRAG 只做检索、后处理和生成。HyDERAG 先让 LLM 写假设答案，再把原问题与假设答案一起检索；离线模式没有真实模型时明确降级为原问题，并标记 `degraded=True`。CorrectiveRAG 在生成前判断检索质量，质量不足时可以重写并重试，仍不足则拒答。它是简化 CRAG，不是论文所有模块的完整复现。

## 关键设计边界

两阶段重排的顺序是“粗召回 20 → 精排全序 → 按文档限流 → 取 top4 → 可选 parent”。下游按重排后的顺序取块，不按 BM25 或向量的原始分数重新排序。不同检索器分数量纲不同，不能直接混比。

正式问答读取 `data/corpus/*.md`。`tests/fixtures/corpus` 只用于自动化测试，不参与正式问答。切分结果会保存到 `data/index/chunks.json`，但当前向量索引是运行时在内存中构建的 NumPy 矩阵，不是独立向量数据库服务。

参考：Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks，https://arxiv.org/abs/2005.11401 。
