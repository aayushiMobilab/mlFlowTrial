"""
Agent Setup
===========
Creates the LangGraph ReAct agent with tools and conversation memory.

This follows the same pattern as the multi-agent app:
  - create_react_agent (ReAct loop: think → tool → observe → repeat)
  - MemorySaver checkpointer for conversation persistence
"""

from typing import Optional

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from workshop_agent.config import AgentConfig
from workshop_agent.tools import get_all_tools


def build_model(config: AgentConfig):
    """Instantiate the LLM based on the configured provider."""
    if config.provider == "azure":
        return AzureChatOpenAI(
            azure_endpoint=config.azure_endpoint,
            azure_deployment=config.azure_deployment,
            api_key=config.azure_api_key,
            api_version=config.azure_api_version,
            temperature=config.temperature,
        )
    return ChatOpenAI(
        model=config.model_name,
        api_key=config.openai_api_key,
        temperature=config.temperature,
    )


def create_agent(config: Optional[AgentConfig] = None):
    """Build and return the LangGraph agent.

    Args:
        config: Agent configuration. Uses env-based defaults if not provided.

    Returns:
        A tuple of (agent, checkpointer) — the agent is a compiled LangGraph graph.
    """
    if config is None:
        config = AgentConfig.from_env()

    model = build_model(config)
    tools = get_all_tools()
    checkpointer = MemorySaver()

    agent = create_react_agent(
        model,
        tools=tools,
        prompt=config.system_prompt,
        checkpointer=checkpointer,
    )

    return agent, checkpointer


def chat(agent, message: str, session_id: str = "default") -> str:
    """Send a message to the agent and return the response text.

    Args:
        agent: The compiled LangGraph agent.
        message: User's message.
        session_id: Conversation thread ID (for memory).

    Returns:
        The agent's response as a string.
    """
    result = agent.invoke(
        {"messages": [("user", message)]},
        config={"configurable": {"thread_id": session_id}},
    )

    # The last message in the result is the agent's response
    ai_message = result["messages"][-1]
    return ai_message.content
