# 文本 Embedding 与相似度检索

Embedding 把文本映射为稠密向量，语义相近的文本在向量空间中距离相近。检索时常用余弦相似度（点积，若已归一化则等价）。

主流中文 embedding 模型：BGE 系列（BAAI）、gte、text-embedding-3（OpenAI）、embedding-3（智谱）等。衡量 embedding 质量的标准基准是 MTEB（Massive Text Embedding Benchmark）。

关键工程细节：
- 查询与文档要用同一个模型编码，且维度一致；
- 归一化后再做点积，等价于余弦相似度，比较稳定；
- embedding 模型对长度敏感，超长文本要先切分再分别编码；
- 指令式 embedding（如 BGE）会在查询前加"为这个句子生成表示以用于检索相关文章："这类前缀，文档侧不加。

零成本替代：TF-IDF 把文本表示为词频加权向量，虽然捕捉不了同义改述，但实现简单、完全可复现，适合做消融对比的 baseline。

向量检索的近似最近邻（ANN）算法：HNSW（跳表式图索引，工业界最常用）、IVF（倒排文件）、PQ（乘积量化压缩）。小语料用暴力全量比对即可，毫秒级完成。
