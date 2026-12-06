# KV Cache 的原理与作用

KV cache 是自回归生成阶段的关键加速技术。Decoder-only 模型生成第 t 个 token 时，需要对前 t-1 个位置计算注意力。若每步都重算全部历史位置的 Key 和 Value，则生成 n 个 token 的总计算量是 O(n³·d) 级别。

KV cache 的做法：把每个历史位置算过的 K、V 缓存下来，每步只计算新 token 的 Q/K/V，增量追加到缓存。生成阶段每步的计算量从「对整个前缀重算」降到「只算一个新位置」，无 cache 与有 cache 的 decode 速度差可达一个数量级。

代价是显存：缓存大小 = 层数 × 2（K 和 V）× 头数 × 头维度 × 序列长度 × 精度字节数 × batch。以 7B 模型、fp16、4k 上下文为例，KV cache 可占数 GB，是长上下文推理显存的主要消耗。因此出现了 MQA（共享一个 K/V 头）、GQA（分组共享）、PagedAttention（vLLM 的显存分页管理）等优化。

正确性自测要点：有 cache 与无 cache 的生成结果应当完全一致——这是实现 KV cache 后必做的等价性检验。
