"""
VM Management Agent Implementation
"""
import mlflow
from openai import AzureOpenAI
import pandas as pd
from typing import List, Dict, Any

from .config import AzureOpenAIConfig
from .prompts import SYSTEM_MESSAGE


class VMManagementAgent(mlflow.pyfunc.PythonModel):
    """
    VM Management Agent - handles VM-related requests
    """
    
    def __init__(self, config: AzureOpenAIConfig):
        self.config = config
        self.system_message = SYSTEM_MESSAGE
    
    def _get_client(self) -> AzureOpenAI:
        """Get Azure OpenAI client"""
        return AzureOpenAI(
            azure_endpoint=self.config.endpoint,
            api_key=self.config.api_key,
            api_version=self.config.api_version
        )
    
    def predict(self, context, model_input: pd.DataFrame) -> List[str]:
        """
        Generate predictions for given prompts
        
        Args:
            context: MLflow context (unused)
            model_input: DataFrame with 'prompt' column
            
        Returns:
            List of response strings
        """
        client = self._get_client()
        responses = []
        
        for prompt in model_input["prompt"]:
            response = client.chat.completions.create(
                model=self.config.deployment,
                temperature=self.config.temperature,
                messages=[
                    {"role": "system", "content": self.system_message},
                    {"role": "user", "content": prompt}
                ]
            )
            responses.append(response.choices[0].message.content)
        
        return responses
    
    def generate_single_response(self, prompt: str) -> str:
        """
        Generate a single response (useful for testing)
        
        Args:
            prompt: User prompt
            
        Returns:
            Agent response string
        """
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.config.deployment,
            temperature=self.config.temperature,
            messages=[
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content