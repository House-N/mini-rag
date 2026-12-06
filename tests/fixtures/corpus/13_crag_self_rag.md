# 纠错式 RAG（CRAG）与 Self-RAG

CRAG（Corrective Retrieval Augmented Generation）的核心思想：检索结果不可信时不要硬生成。流程三步：

1. 检索评估器（Retrieval Evaluator）：用轻量模型给每个检索文档与查询的相关性打分；
2. 触发分支：
   - Correct：至少有一个文档高度相关 → 精炼文档（去掉无关句子）后正常生成；
   - Incorrect：全部不相关 → 放弃检索结果，触发 web 搜索兜底；
   - Ambiguous：介于两者之间 → 兜底策略。
3. 分解-重组（Decompose-Recompose）：把文档按句子拆开，过滤无关句子再重组，给 LLM 更干净的上下文。

实现上可以简化：用查询词覆盖率、embedding 相似度阈值或 LLM 打分（"这个文档能否回答问题？yes/no/ambiguous"）做评估器，达到门控效果。核心价值是"宁可拒答，不要编造"。

Self-RAG 则更进一步：训练 LLM 自身生成特殊反射 token（ISREL、ISSUP、ISUSE），自评检索必要性、上下文支持度、答案有用性，按需触发检索。Self-RAG 需要专门训练，CRAG 用现成组件即可拼装，工程落地成本更低。

两者共同回答一个面试高频题："RAG 检索不到相关内容怎么办？"——先门控识别，再兜底（改写重试/web 搜索/拒答），而不是把噪声硬塞给模型。
