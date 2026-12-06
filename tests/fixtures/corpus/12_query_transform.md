# 查询变换：Multi-Query、HyDE、Step-Back

用户查询往往短、口语化、有歧义，与文档表述存在"词汇鸿沟"。查询变换在检索前改写查询，是性价比很高的召回优化。

Multi-Query：让 LLM 把问题改写成多个不同角度的变体，各自检索后合并去重（RRF），扩大召回覆盖面。适合模糊、多意图的问题。

RAG-Fusion：Multi-Query 的变体，对每路结果做 RRF 融合，比简单去重合并排序更稳。

HyDE（Hypothetical Document Embeddings）：让 LLM 先生成一段"假设答案"，再用假设答案做向量检索。原理是答案与答案在向量空间更相似（答案-答案距离 < 问题-答案距离），即使假设答案有事实错误，其主题分布也足够接近真实文档。代价：多一次 LLM 调用，且依赖 LLM 理解问题的能力。

Step-Back Prompting：先让 LLM 把具体问题抽象成更高层的问题（"爱因斯坦 1921 年得了什么奖" → "爱因斯坦的生平成就"），先检索抽象问题的背景知识，再结合具体问题回答。

Decomposition：复杂复合问题拆成子问题，逐一检索，递归或并行汇总答案。适合"比较 A 和 B"这类问题。

选择建议：召回不足时优先试 Multi-Query 与 HyDE；需要背景铺垫时用 Step-Back；复合问题用 Decomposition。
