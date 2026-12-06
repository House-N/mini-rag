# 视觉语言模型（VLM）基础

视觉语言模型（Vision-Language Model）把图像与文本统一到一个模型中处理，典型能力：图像描述、视觉问答（VQA）、OCR、图表理解、多模态推理。

主流架构两条路线：
1. 双塔+桥接（CLIP 式）：图像与文本各自编码，通过对齐训练建立关联，擅长检索与打分；
2. 连接器式（LLaVA 式）：视觉编码器（如 ViT/CLIP vision tower）把图像编码为一组视觉 token，经投影层（linear 或 Q-Former）接入 LLM，LLM 负责统一的理解与生成。GPT-4V、Qwen-VL、LLaVA、InternVL 都属此类。

关键技术问题：
- 视觉 token 数量决定成本与分辨率上限：一张高分辨率图切 patch 后 token 数易超千，动态分辨率与 token 压缩（如 Qwen-VL 的动态 patch、InternVL 的 pixel shuffle）是热点；
- 训练分阶段：先对齐（冻结视觉塔训投影层），再联合微调（解冻 LLM），最后指令微调；
- 评测基准：MMMU（学科推理）、MMBench、MathVista（图表数学）等。

与 RAG 的结合即多模态 RAG：文档中的图表、截图先用多模态模型生成文本摘要或直接用多模态 embedding 索引，查询时图文混合检索。
