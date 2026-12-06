# mini-GPT 的训练工程与 LoRA 微调

## 数据与训练配置

项目使用 TinyStories 英文故事数据，训练集取约 900MB 子集，使用 GPT-2 BPE 分词，词表大小为 50257。数据代码支持镜像下载、断点续传和编码缓存校验。小规模 smoke 数据与正式训练数据分开，避免几百步测试污染正式实验。

默认优化器为 AdamW，学习率 6e-4，warmup 500 步后 cosine 衰减，bf16 混合精度，梯度裁剪 1.0。batch 32、序列长度 512，每个 step 处理 16384 token。消融比较使用相同 token 预算，并记录随机种子。

## checkpoint 与断点恢复

训练同时保存 `ckpt.pt` 和 `last.pt`。前者通常保留验证损失较好的权重，后者保存最新优化器状态、步数和学习率进度，用于恢复训练。指标记录与权重分离，避免误启动导致指标文件被清空时无法从 checkpoint 恢复。

`run_ablation.py` 可以批量运行多组位置编码实验，`collect_results.py` 将多 seed 结果汇总为均值、标准差和 token 预算。只有一个 seed 时无法估计真实方差，报告不应伪造误差棒。

## LoRA 的核心思想

全量微调会更新所有权重。LoRA 冻结原始权重 W，在特定线性层旁边注入低秩增量：`W' = W + (alpha/r) B A`。A 的形状是 `[r,in_features]`，B 是 `[out_features,r]`，前向计算为 `x -> xW^T + (alpha/r)(BA)x^T`。训练只更新 A 和 B，因此可训练参数量远小于全量模型。

rank 越大，低秩子空间表达能力通常越强，但可训参数和显存开销也增加。A、B 的初始化应让初始增量为零，使训练开始时模型行为与 base 一致。项目支持 rank 4、16、64，但当前 LoRA 仍在原 TinyStories 分布上微调，rank 差异容易被噪声掩盖，不能直接声称某个 rank 最优。

## 可复现实验

先运行 `python test_model.py`，再运行 `python train.py --max_train_bytes 100000000 --steps 200 --out_dir runs/smoke` 做冒烟测试。正式实验用 `run_ablation.py`。LoRA 示例命令为 `python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 16 --steps 2000 --out_dir runs/lora_r16`。

参考：LoRA: Low-Rank Adaptation of Large Language Models，https://arxiv.org/abs/2106.09685 。
