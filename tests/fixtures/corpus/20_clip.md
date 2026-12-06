# CLIP：对比学习连接图文

CLIP（Contrastive Language-Image Pretraining，OpenAI 2021）用 4 亿图文对做对比学习：图像塔（ViT）与文本塔（Transformer）各自编码，训练目标是让配对的图文相似度高、不配对的低（batch 内负采样 + InfoNCE 损失）。

CLIP 的三大用途：
1. 零样本分类：把类别名写成文本（"a photo of a cat"），图像与所有类别文本算相似度，取最高——无需训练即可分类；
2. 图文检索：以文搜图、以图搜图的基础模型；
3. 多模态模型的视觉塔：LLaVA 等直接用 CLIP 视觉编码器做图像前端。

局限：对细粒度差异（数数、属性绑定）弱；对分布外与对抗样本脆弱；4 亿数据仍以英文网络图文为主，中文场景常用 Chinese-CLIP。

后续演进：SigLIP 用 sigmoid 损失替代 softmax 对比（摆脱全 batch 对角矩阵的限制）、EVA-CLIP 扩大规模、MobileCLIP 压缩端侧部署。CLIP 的思想——"用大规模对齐数据学统一语义空间"——是整个多模态领域的基石。
