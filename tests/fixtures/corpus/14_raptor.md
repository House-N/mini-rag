# RAPTOR 与多表示索引

RAPTOR（Recursive Abstractive Processing for Tree-Organized Retrieval）解决"检索粒度只能局部"的问题：

1. 对底层 chunk 做 embedding，用 GMM/UMAP 聚类；
2. 每个簇用 LLM 生成摘要，摘要再 embedding 形成上一层节点；
3. 递归向上，得到一棵树：叶子是原文细节，上层是逐级抽象的摘要；
4. 检索时全树所有节点一起参与（向量检索或树遍历）。

收益：全局性问题（"这两篇文章的共同主题是什么"）能命中上层摘要节点，细节性问题命中叶子，长短程信息兼得。论文显示 RAPTOR 在多类 QA 基准上优于朴素 RAG。

多表示索引（Multi-representation Indexing）思路类似但更轻：为每个文档生成一段摘要，用摘要做 embedding 索引，但命中的返回原文全文给 LLM。摘要向量消除了原文中无关内容的噪声，原文保证了生成端的完整性。

两者共同动机：检索用的表示与生成用的内容可以解耦——"为检索优化表示，为生成保留原文"。这是 RAG 索引优化方向的两个代表性工作，也是面试里讨论 chunking 取舍时的进阶答案。
