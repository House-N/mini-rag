# Function Calling、JSON Schema 与 Planner 降级

## 原生 function calling 的作用

原生 function calling 让模型输出结构化工具调用，而不是由开发者用正则从自由文本里猜工具名。项目把工具名称、描述和参数 schema 一并提供给 DeepSeek，模型返回 tool_calls 后由执行层解析。相比纯文本 ReAct，结构化输出更容易做参数校验和错误处理。

但 function calling 不是“模型一定会正确调用”。模型仍可能选错工具、漏参数、传错类型，因此 schema 校验不可省略。项目使用原生接口失败时降级到 JSON prompt，要求模型输出包含 tool、args 或 finish 的 JSON，再解析成同一个 Decision 对象。

## 工具注册表

`ToolRegistry` 保存工具名、处理函数和 JSON Schema。同一份 schema 同时用于两处：一是告诉模型工具接受什么参数，二是运行时验证参数。校验支持 required、enum、联合类型、minimum 和 maximum 等常用约束。

运行时校验是安全边界，不是提示词建议。即使用户要求计算 `2**100000`，或模型传入字符串代替数字，都应在执行函数前被拦截。校验失败应返回可理解的错误观测，让下一轮决策可以修正参数。

## Planner 的三种来源

LLMPlanner 使用真实模型做决策，RulePlanner 用确定性的正则和规则路由，mock 用于测试。规则基线零成本、可重复，适合做 smoke test 和对照，但它只能覆盖预设问法。挑战集用口语改述、跨文档综合和并行调用暴露规则上限。

## 一个真实 bug 的教训

项目曾使用 `SYSTEM_PROMPT.format(tools=...)` 插入工具列表。提示词中的 JSON 花括号被 format 当作占位符，抛出 KeyError。离线规则评测没有覆盖这条路径，因此问题只在配置 API key 后暴露。修复方式是使用 `str.replace("{tools}", ...)`，只替换明确的占位符。

这说明测试不能只覆盖默认离线路径。真实模型路径还需要契约测试，覆盖提示词渲染、工具清单生成、结构化响应解析和异常降级。

## 轨迹中的决策信息

每次 Planner 决策都附带 model_name 和 token usage。Agent 将 usage 累加到任务级结果，用于成本核算。只有工具调用轨迹而没有模型和用量信息，很难解释“为什么这条任务特别贵”。
