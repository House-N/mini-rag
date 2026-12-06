# ColBERT：迟交互与 token 级检索

ColBERT（Contextualized Late Interaction over BERT）介于 bi-encoder 与 cross-encoder 之间：

- bi-encoder：查询与文档各自独立编码成单个向量，效率高但精度有限；
- cross-encoder：两者拼接后联合编码，精度高但无法离线建索引；
- ColBERT（迟交互）：文档侧离线编码成 token 级向量矩阵（每个 token 一个向量），查询在线编码成 token 级向量，交互推迟到检索时用 MaxSim 完成——查询每个 token 向量与文档所有 token 向量算相似度取最大，再对查询 token 求和。

MaxSim 保留了 token 级的细粒度匹配信号（类似软化的词匹配），又通过离线文档编码保持了索引能力。代价是存储爆炸：文档向量数 = token 数，需要 PQ 压缩，存储比单向量高两个数量级。

ColBERTv2 改进了压缩与训练（去噪监督），在 BEIR 等基准上保持了强效果。适用场景：对召回精度要求高、文档相对静态的域内检索；不适合超大规模、频繁更新的场景。

面试定位：三种检索粒度（单向量、迟交互、全交互）是"效率-精度"光谱上的三个点，能讲清 ColBERT 为什么用 MaxSim、为什么需要压缩，即可体现对检索架构的深度理解。
