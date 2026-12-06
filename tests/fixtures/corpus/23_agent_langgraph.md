# Agent 与工具调用

Agent 是让 LLM 从"被动回答"升级为"主动完成任务"的范式：模型在循环中决定下一步动作（调用工具、观察结果、继续推理），直到任务完成。

ReAct 模式：Reasoning + Acting 交替——模型先输出思考（Thought），再选择工具调用（Action），获得观察（Observation），循环往复。相比直接回答，ReAct 把推理外化为可检查的中间步骤，显著降低幻觉。

Function Calling 协议：把工具的名称、描述、参数 JSON Schema 注册给模型，模型输出结构化的调用请求，执行端返回结果。现代模型原生支持，协议要点：工具描述质量直接决定调用准确率；参数校验与错误回传让模型能自我修正。

LangGraph 的定位：把 agent 循环显式建模为状态图——节点是动作（retrieve、call_tool、generate），边是路由逻辑，State 在节点间流转。相比 LangChain AgentExecutor 的黑盒循环，图结构可定制（人工中断、并行分支、checkpoint 持久化），是当前 agent 编排的主流。

RAG + Agent 的结合即 Agentic RAG：把"是否检索、检索什么、检索结果够不够"都交给模型决策，支持多轮检索、路由到不同知识源、检索失败时改写重试——比固定 pipeline 灵活，但延迟与成本更高，需按场景取舍。
