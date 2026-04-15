"""
Console Chat App
================
Run with:  python -m workshop_agent
"""

import uuid
import warnings

from dotenv import load_dotenv

# Suppress noisy warnings from dependencies
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*urllib3.*")


from workshop_agent.agent import chat, create_agent
from workshop_agent.config import AgentConfig
from workshop_agent.tracing import configure_mlflow


def main():
    load_dotenv()

    config = AgentConfig.from_env()
    configure_mlflow(config)
    agent, _checkpointer = create_agent(config)
    session_id = uuid.uuid4().hex[:8]

    mlflow_status = "ON (Databricks)" if config.is_mlflow_configured else "OFF"
    print("=" * 60)
    print("  LangGraph Workshop Agent")
    print(f"  MLflow tracing: {mlflow_status}")
    print("  Type 'quit' to exit, 'clear' to reset conversation")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            session_id = uuid.uuid4().hex[:8]
            print("[Conversation cleared — starting fresh]\n")
            continue

        try:
            response = chat(agent, user_input, session_id)
            print(f"\nAgent: {response}\n")
        except Exception as e:
            print(f"\n[Error: {e}]\n")
