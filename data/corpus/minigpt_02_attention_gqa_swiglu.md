# 因果注意力、GQA 与 SwiGLU 的实现细节

## 缩放点积注意力

注意力的基本计算是 `softmax(QK^T / sqrt(d_k) + mask) V`。Q、K、V 是输入经过不同线性投影得到的查询、键和值。除以 `sqrt(d_k)` 是为了控制点积的尺度：如果每个维度近似独立且方差适中，点积方差会随维度增长，不缩放容易让 softmax 过于尖锐，导致梯度变小。

代码把张量从 `[B,T,C]`  reshaping 成 `[B,H,T,D]`，其中 D 是每个头的维度。默认 D 为 48。因果掩码只保留 `j <= i` 的键，因此当前位置不能读取未来 token。

## MHA、GQA 与 MQA

标准多头注意力中，每个 Q 头有独立的 K 头和 V 头。GQA 让多个 Q 头共享一组 K/V 头，MQA 则让所有 Q 头共享一组 K/V。项目通过 `n_head=8`、`n_kv_head` 控制这一行为：`n_kv_head=8` 是 MHA，`n_kv_head=4` 是 GQA，`n_kv_head=1` 是 MQA。

Q 投影仍输出完整隐藏维度，K/V 投影只输出 `n_kv_head * head_dim`。计算注意力前，K/V 沿头维度重复，以便与 Q 做批量矩阵乘法。GQA 的主要收益是减少 K/V 投影参数和推理缓存，而不是减少训练时全部的注意力计算。

## KV Cache 与 GQA 的关系

自回归生成时，历史 token 的 K/V 不变。缓存它们可以避免每一步重新投影整段前文。缓存大小与层数、KV 头数、序列长度和头维度成正比，所以 GQA/MQA 对显存和带宽尤其友好。项目 `bench_kv_cache.py` 可以对比有无缓存时的 decode token/s。

## SwiGLU 前馈网络

普通 GPT 使用 GELU 前馈层。SwiGLU 将线性变换分成两支，其中一支经过 SiLU 门控后再与另一支相乘，典型形式是 `W_down( SiLU(W_gate x) * W_up x )`。门控让网络根据输入动态调节信息强度。项目提供 `gelu` 和 `swiglu` 开关，但 SwiGLU 消融属于已实现、待运行内容，不能声称已有实验结论。

## 代码位置

核心实现位于 `mini-gpt/mini-gpt/model.py` 的 `CausalSelfAttention`。配置约束包括 `d_model % n_head == 0` 和 `n_head % n_kv_head == 0`，否则无法均匀拆头或共享 KV。

参考：GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints，https://arxiv.org/abs/2305.13245 。
