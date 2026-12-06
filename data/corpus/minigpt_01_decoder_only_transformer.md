# mini-GPT 的 decoder-only Transformer 结构

mini-GPT 是一个从零实现的约 30M 参数 decoder-only GPT。它的核心不是调用现成模型，而是把 token 嵌入、多头注意力、前馈网络、归一化、残差连接和输出头串成可训练的计算图。默认配置是 6 层、8 个注意力头、隐藏维度 384、上下文长度 512、GPT-2 BPE 词表 50257。

## 一个 token 的前向路径

输入 token id 先查词嵌入矩阵，得到形状为 `[B,T,C]` 的隐藏状态，其中 B 是 batch，T 是序列长度，C 是隐藏维度。随后数据依次经过 6 个 Transformer Block。每个 Block 在 Pre-LN 设置下先归一化，再计算注意力，把注意力输出加回残差；然后再次归一化，计算前馈网络，再加回残差。最后经过 final norm，通过输出头得到每个位置对词表的 logits。

Pre-LN 可以概括为：`x = x + Attention(Norm(x))`，接着 `x = x + MLP(Norm(x))`。归一化位于子层之前，残差主干更容易保留恒等映射，因此通常比把归一化放在残差相加之后更稳定。

## 为什么使用因果掩码

GPT 的任务是预测下一个 token，第 t 个位置只能看到自己和前面的 token，不能看到未来。代码在注意力分数上加入上三角为负无穷的 mask，再执行 softmax，因此未来位置的概率为零。训练时所有位置可以并行计算，但信息流仍然严格从左到右。

## 参数量与训练预算

默认模型总参数约 30.1M，其中 GPT-2 词嵌入约 19.3M，Transformer 主体约 10.6M。输出头与词嵌入共享权重。训练使用 batch 32、block size 512，因此每个优化步处理 16384 个 token；10000 步约为 164M token。位置编码消融必须保持相同 token 预算，不能只比较相同步数而忽略序列长度差异。

## 对应代码与自测

实现位于 `mini-gpt/mini-gpt/model.py`，训练入口是 `train.py`。`test_model.py` 验证因果掩码、KV Cache 等价性、RoPE 相对性和生成一致性。面试中应能按形状变化讲清 `[B,T] -> [B,T,C] -> [B,T,V]`，而不是只背“Transformer 由注意力和前馈层组成”。

参考：Attention Is All You Need，https://arxiv.org/abs/1706.03762 。
