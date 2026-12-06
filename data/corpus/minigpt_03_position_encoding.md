# learned、RoPE 与 ALiBi：位置编码如何影响外推

## 为什么需要位置信息

自注意力本身对 token 的排列具有一定置换等变性，如果只使用内容嵌入，模型难以直接区分相同 token 出现在不同位置的情况。因此需要显式注入位置信息，或者使用特殊的偏置。项目支持 learned、RoPE、ALiBi 和 NoPE 四种设定。

## learned 位置编码

learned 方案是一张可学习的 `[max_pos,d_model]` 表，位置 pos 对应一个向量，直接与 token 嵌入相加。它灵活，但超过训练时定义的位置数量后就没有对应向量。项目训练长度为 512，因此 learned 模型不能直接评测第 513 个及以后的位置。

## RoPE 的原理

RoPE 不把位置嵌入加到输入，而是按位置旋转 Q 和 K。对第 i 对特征，旋转角为 `pos * inv_freq[i]`，其中 `inv_freq[i] = base^(-2i/head_dim)`。二维旋转满足 `R(a)R(b)=R(a+b)`，所以两个位置旋转后的向量内积可以转化为原始向量在相对位置 `i-j` 下的内积。

项目 `apply_rope` 使用 `x * cos + rotate_half(x) * sin` 实现旋转，并在 `test_model.py` 中验证同时平移绝对位置时内积不变。RoPE 无额外可学习位置参数，但“能表示更长位置”不等于“在训练长度外一定表现良好”。

## ALiBi 的原理

ALiBi 在注意力分数上加入与距离相关的线性惩罚：对可见的 `j <= i`，偏置为 `-slope[h] * (i-j)`。距离越远，分数越小；不同头使用不同斜率。它不需要位置嵌入表，并且对未见过的距离仍有定义，因此具有长度外推的结构优势。

## 本项目的实测结果与边界

2026-11-29 的单种子实验使用约 30M 模型、TinyStories、每组 164M token。训练长度 512 内，验证 ppl 为 RoPE 4.79、ALiBi 4.82、learned 5.01。模型只在 512 上训练后，RoPE 外推 ppl 在 2048 达到 29.92，ALiBi 保持 4.46 到 4.86，learned 无法外推。

这些数字只支持本配置、本语料下的结论。RoPE 与 ALiBi 在训练长度内只差 0.03 ppl，且只有一个种子，不能说 RoPE 显著更优。ALiBi 在长文本上 ppl 略降可能受采样噪声影响，只能说未明显退化，不能说长上下文质量必然提升。GQA、SwiGLU 和 LoRA 的完整消融尚未全部完成。

参考：RoFormer https://arxiv.org/abs/2104.09864 ；ALiBi https://arxiv.org/abs/2108.12409 。
