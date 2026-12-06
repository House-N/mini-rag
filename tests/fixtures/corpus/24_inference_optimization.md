# 推理优化：量化与 MoE

模型部署阶段两大优化方向：

量化（Quantization）：把 fp16 权重压到 int8/int4 甚至更低。训练后量化（PTQ）无需重训，GPTQ、AWQ 是主流算法——用少量校准数据寻找量化误差最小的缩放因子；量化感知训练（QAT）在训练中模拟量化，精度损失更小。int4 量化可把 7B 模型显存从 ~14GB 压到 ~5GB，是消费级显卡本地部署的关键。KV cache 也可量化（KIVI 等），长上下文收益明显。

混合专家（MoE）：把 Transformer 的 FFN 层替换成多个专家，路由器按 token 动态选择 top-k 个专家激活。总参数大、激活参数小——DeepSeek-V3 总参 671B 每次仅激活约 37B，兼顾容量与推理成本。MoE 的工程难点：负载均衡（防止路由塌缩到少数专家）、显存放不下全部专家需要专家并行（EP）、以及训练稳定性。

LLM 推理吞吐的核心指标：TTFT（首 token 延迟）与 TPOT（每 token 时间）。预填充阶段（吃整个 prompt）算力瓶颈，可用 chunked prefill；解码阶段访存瓶颈，continuous batching（vLLM）、PagedAttention、投机解码（小模型起草大模型验证）是主流优化。
