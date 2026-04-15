"""
Agent Configuration
===================
All settings for the workshop agent live here.
Change the model, temperature, or provider to experiment.
"""

import os
from dataclasses import dataclass, field

from workshop_agent.prompts import SYSTEM_PROMPT


@dataclass
class AgentConfig:
    """Configuration for the workshop agent.

    Modify these values to experiment with different models and behaviours.
    Environment variables take precedence when loaded via `from_env()`.
    """

    # --- LLM provider: "openai" or "azure" ---
    provider: str = "openai"

    # --- OpenAI settings ---
    openai_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    temperature: float = 1.0  # Some models (e.g. gpt-5.2) only support 1.0

    # --- Azure OpenAI settings (only used when provider="azure") ---
    azure_endpoint: str = ""
    azure_deployment: str = ""
    azure_api_key: str = ""
    azure_api_version: str = "2024-12-01-preview"

    # --- MLflow / Databricks tracing ---
    mlflow_tracking_uri: str = ""
    mlflow_registry_uri: str = ""
    mlflow_experiment_id: str = ""
    databricks_host: str = ""
    databricks_token: str = ""

    # --- Agent behaviour ---
    system_prompt: str = field(default_factory=lambda: SYSTEM_PROMPT)

    @property
    def is_mlflow_configured(self) -> bool:
        return bool(self.mlflow_tracking_uri)

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Create config from environment variables.

        Set these in a `.env` file at the project root:
            OPENAI_API_KEY=sk-...
            # or for Azure:
            AGENT_PROVIDER=azure
            AZURE_OPENAI_ENDPOINT=https://...
            AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
            AZURE_OPENAI_API_KEY=...
            # MLflow / Databricks:
            MLFLOW_TRACKING_URI=databricks
            DATABRICKS_HOST=https://your-workspace.azuredatabricks.net
            DATABRICKS_TOKEN=dapi...
        """
        return cls(
            provider=os.getenv("AGENT_PROVIDER", "openai"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            model_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "1.0")),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""),
            azure_api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            azure_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", ""),
            mlflow_registry_uri=os.getenv("MLFLOW_REGISTRY_URI", ""),
            mlflow_experiment_id=os.getenv("MLFLOW_EXPERIMENT_ID", ""),
            databricks_host=os.getenv("DATABRICKS_HOST", ""),
            databricks_token=os.getenv("DATABRICKS_TOKEN", ""),
        )
