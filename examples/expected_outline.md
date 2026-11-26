# Research Outline — How do multi-agent systems coordinate work with LangGraph?

## 1. Background and key concepts: How do multi-agent systems coordinate work with LangGraph?

- LangGraph orchestrates multiple agents as nodes in a graph, with shared state passed between them. [1]
- Effective agent systems combine a language model with orchestration patterns such as orchestrator-workers, where a lead model splits work across sub-agents that run in parallel, and evaluator-optimizer loops that refine an answer over several passes. [2]
- In the supervisor pattern a central agent plans the work and routes each step to the right specialist; in the swarm pattern agents hand off to each other with no centre. [3]
- FastAPI is a Python web framework for building APIs with automatic request validation, OpenAPI documentation, and async support, which makes it a natural fit for serving an agent pipeline behind a single POST endpoint. [4]
- LangChain tools let a language model call out to the world — web search, databases, APIs — and read the results back into its reasoning, which is what turns a chat model into an agent that can gather evidence instead of guessing. [5]

Sources:
- [1] LangGraph: Multi-Agent Workflows — https://langchain-ai.github.io/langgraph/concepts/multi_agent/
- [2] Building effective agents (Anthropic) — https://www.anthropic.com/engineering/building-effective-agents
- [3] LangGraph supervisor and swarm patterns — https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/
- [4] FastAPI: modern, fast web APIs with Python — https://fastapi.tiangolo.com/
- [5] Tool calling with LangChain — https://python.langchain.com/docs/concepts/tools/

## 2. Current approaches, tools and techniques for How do multi-agent systems coordinate work with LangGraph?

- LangGraph orchestrates multiple agents as nodes in a graph, with shared state passed between them. [1]
- Effective agent systems combine a language model with orchestration patterns such as orchestrator-workers, where a lead model splits work across sub-agents that run in parallel, and evaluator-optimizer loops that refine an answer over several passes. [2]
- In the supervisor pattern a central agent plans the work and routes each step to the right specialist; in the swarm pattern agents hand off to each other with no centre. [3]
- LangChain tools let a language model call out to the world — web search, databases, APIs — and read the results back into its reasoning, which is what turns a chat model into an agent that can gather evidence instead of guessing. [4]
- FastAPI is a Python web framework for building APIs with automatic request validation, OpenAPI documentation, and async support, which makes it a natural fit for serving an agent pipeline behind a single POST endpoint. [5]

Sources:
- [1] LangGraph: Multi-Agent Workflows — https://langchain-ai.github.io/langgraph/concepts/multi_agent/
- [2] Building effective agents (Anthropic) — https://www.anthropic.com/engineering/building-effective-agents
- [3] LangGraph supervisor and swarm patterns — https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/
- [4] Tool calling with LangChain — https://python.langchain.com/docs/concepts/tools/
- [5] FastAPI: modern, fast web APIs with Python — https://fastapi.tiangolo.com/

## 3. Trade-offs, limitations and best practices for How do multi-agent systems coordinate work with LangGraph?

- LangGraph orchestrates multiple agents as nodes in a graph, with shared state passed between them. [1]
- Effective agent systems combine a language model with orchestration patterns such as orchestrator-workers, where a lead model splits work across sub-agents that run in parallel, and evaluator-optimizer loops that refine an answer over several passes. [2]
- In the supervisor pattern a central agent plans the work and routes each step to the right specialist; in the swarm pattern agents hand off to each other with no centre. [3]
- FastAPI is a Python web framework for building APIs with automatic request validation, OpenAPI documentation, and async support, which makes it a natural fit for serving an agent pipeline behind a single POST endpoint. [4]
- LangChain tools let a language model call out to the world — web search, databases, APIs — and read the results back into its reasoning, which is what turns a chat model into an agent that can gather evidence instead of guessing. [5]

Sources:
- [1] LangGraph: Multi-Agent Workflows — https://langchain-ai.github.io/langgraph/concepts/multi_agent/
- [2] Building effective agents (Anthropic) — https://www.anthropic.com/engineering/building-effective-agents
- [3] LangGraph supervisor and swarm patterns — https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/
- [4] FastAPI: modern, fast web APIs with Python — https://fastapi.tiangolo.com/
- [5] Tool calling with LangChain — https://python.langchain.com/docs/concepts/tools/
