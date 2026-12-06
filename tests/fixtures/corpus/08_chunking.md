# 文档切分（Chunking）策略与陷阱

切分是 RAG 索引环节最容易被低估的一步，切分质量直接决定检索上限。常用策略：

1. 固定长度切分：简单粗暴，容易把语义完整的段落切断；
2. 递归字符切分（RecursiveCharacterTextSplitter）：按段落→句子→字符的层级递归合并，尽量保持语义边界，LangChain 默认方案；
3. 语义切分：用 embedding 找相邻句子的语义断点，在断点处切开；
4. 结构感知切分：对 markdown/代码按标题、函数等天然边界切。

关键参数：chunk_size（常用 256~1024 token）与 chunk_overlap（重叠 10%~20%，防止答案恰好被切在边界上）。

大小权衡：chunk 太大→检索到的内容噪声多、prompt 变长、gold 内容被稀释；chunk 太小→上下文不完整、答案被切碎。经验做法是"检索用小块，生成用大块"：以小 chunk 做检索粒度，命中的 chunk 连同其前后邻居一起送给 LLM（parent-document retrieval / small-to-big）。

进阶方案：多表示索引（为每个 chunk 同时生成摘要，用摘要做检索、用原文做生成）与 RAPTOR（递归聚类摘要成树，兼顾细节与全局）。
