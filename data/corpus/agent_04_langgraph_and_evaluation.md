# LangGraph 状态机、断点恢复与 Agent 评测

## 为什么用 LangGraph 包一层

自研 Agent 的执行逻辑清楚，但循环状态隐式分布在变量中。LangGraph 把 plan、act、reflect、finalize 显式画成状态图，让重试和恢复更容易观察。它不替代工具层，也不替代 Planner，而是负责节点之间的状态流转。

## 状态与节点

AgentState 保存问题、历史、尝试次数、最终答案和最后错误等字段。plan 节点调用 Planner，act 节点执行工具并写回 history，reflect 处理失败，finalize 输出结果。路由必须先检查尝试上限，再决定是否继续，否则工具持续失败会造成图递归无法结束。

项目使用 `attempts` 同时约束重试，避免只依赖框架默认 recursion limit。`last_error` 显式保存错误状态，因为并行工具观测拼接后，错误文本未必仍以 ERROR 开头，不能仅靠字符串前缀判断失败。

## Checkpoint 与断点恢复

`InMemorySaver` 保存图状态，`interrupt_before` 可以在 act 前暂停。恢复时从 checkpoint 继续，而不是从头运行。这适合演示人工审批：在工具执行前检查，再决定是否放行。

内存版 checkpointer 只适合单进程演示。生产环境要跨进程恢复，应使用 SQLite、Redis 或数据库等持久化后端，并考虑状态版本、权限和清理策略。项目 roadmap 中已明确把持久化列为后续工作，不能声称已经实现。

## 评测设计

规则基线集 16 题全部成功，但问题与正则高度对应，属于“自己考自己”。挑战集 9 题加入口语改述、安全攻击、跨文档综合和并行调用，规则基线成功 7/9，即 77.8%。这比只报 100% 更有说服力。

评测指标包括任务成功率、工具选择准确率、拒答准确率、错误观测次数、平均步数、p95 延迟和 token 总量。工具选择正确不等于最终答案正确，任务成功必须检查最终结果。规则模式 token 为 0，不能与 LLM 模式只比较平均耗时而不考虑模型成本。

## 三项目联合叙事

mini-GPT 证明理解模型内部，RAG 证明理解检索与评测，MiniAgent 证明理解工具调用和循环工程。联合知识库把三个项目使用的概念整理成真实可检索语料，但评测必须单独设计：Agent 的挑战集不能被 RAG 的文档问答指标替代。

参考：LangGraph 官方文档 https://langchain-ai.github.io/langgraph/ 。
