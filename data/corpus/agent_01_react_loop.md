# MiniAgent 的 ReAct 执行内核

## Agent 与单次 LLM 调用的区别

单次调用根据提示词直接生成文本。Agent 则维护一个循环：根据当前目标和历史观测决定下一步，可以调用工具，再把工具结果放回上下文，直到输出最终答案或触发终止条件。工具让模型获得外部计算和检索能力，循环让模型可以根据结果修正行动。

## Thought、Action、Observation

ReAct 将推理与行动交织。Thought 是对当前状态和下一步的描述，Action 是工具名与参数，Observation 是工具返回结果。下一次决策必须能看到上一次观测，否则 Agent 无法利用环境反馈。项目 `Agent.run` 通过 history 保存 step、tool、args 和 observation。

项目没有把 Planner 和 Agent 执行器写死在一起。Planner 负责产生 Decision，Agent 负责执行工具、维护历史、处理错误和终止。这样 LLMPlanner、RulePlanner 和测试 mock 可以注入同一个执行内核，便于对比策略。

## 并行工具调用

一次决策可以包含多个互不依赖的工具调用。`_execute_calls` 在只有一个调用时同步执行，多调用时使用 ThreadPoolExecutor，并按照原始调用顺序回写观测。并行数受 `MAX_PARALLEL_WORKERS` 限制，单轮调用数受 `MAX_TOOL_CALLS` 限制。

并行执行要求工具彼此独立且线程安全。项目工具主要是只读计算、检索和查询，索引构建后不再修改。若两个工具共享可变状态，需要额外加锁或改串行，不能盲目并发。

## 终止与失败处理

循环设置 `MAX_STEPS` 上限。决策解析失败、既没有 finish 也没有 tool、工具连续报错，都会进入错误处理。超过重试上限时返回 finish_reason=error，并明确告诉用户无法可靠完成。ERROR 观测不能被当作最终答案输出，否则系统会把执行失败转述成事实。

重复调用守卫使用“工具名 + 排序后的 JSON 参数”作为 key。相同调用超过 `MAX_REPEAT_CALLS` 后直接阻止，并写入 ERROR 观测。它放在 Agent 循环而不是工具层，因为只有循环能看到完整历史。

## 轨迹与指标

AgentResult 记录决策轮数、工具调用次数、并行调用数、错误观测数、工具列表、token 用量、端到端耗时和 trace_id。`to_trace` 导出为 JSONL，便于复盘。一次并行决策算一轮，但工具调用次数可能大于一轮，两个指标不能混用。

参考：ReAct: Synergizing Reasoning and Acting in Language Models，https://arxiv.org/abs/2210.03629 。
