"""
Configuration for VM Management Agent
"""
from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class AzureOpenAIConfig:
    """Azure OpenAI configuration"""
    endpoint: str
    deployment: str
    api_version: str
    api_key: str
    model_name: str = "gpt-4.1-mini"
    temperature: float = 0.3
    
    @classmethod
    def from_env(cls):
        """Load configuration from environment variables"""
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            model_name=os.getenv("MODEL_NAME", "gpt-4.1-mini"),
            temperature=float(os.getenv("TEMPERATURE", "0.3"))
        )

@dataclass
class MLflowConfig:
    """MLflow configuration"""
    experiment_id: str
    registry_uri: str = "databricks"  # or "databricks-uc" for Unity Catalog
    model_name: str = "VM_Agent_Evaluator"
    
    @classmethod
    def from_env(cls):
        return cls(
            experiment_id=os.getenv("MLFLOW_EXPERIMENT_ID", "3594949877619541"),
            registry_uri=os.getenv("MLFLOW_REGISTRY_URI", "databricks"),
            model_name=os.getenv("MODEL_NAME", "VM_Agent_Evaluator")
        )