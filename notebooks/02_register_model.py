# Databricks notebook source
# MAGIC %md
# MAGIC # VM Management Agent - Register Model
# MAGIC
# MAGIC This notebook:
# MAGIC 1. Runs a full evaluation experiment
# MAGIC 2. Registers the model as a new version
# MAGIC
# MAGIC Use this when you're ready to create an official model version.

# COMMAND ----------

# MAGIC %pip install mlflow>=3.0.0 flask jinja2 openai pandas tiktoken --upgrade --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import pandas as pd
from datetime import datetime

# Import agent components
from agent.vm_agent import VMManagementAgent
from agent.config import AzureOpenAIConfig, MLflowConfig
from evaluation.test_cases import get_default_test_cases
from evaluation.evaluator import AgentEvaluator

print("✓ Imports successful")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Azure OpenAI Configuration
azure_config = AzureOpenAIConfig(
    endpoint="your_endpoint",
    deployment="your_deployment",
    api_version="your_version",
    api_key="your_key",
    model_name="gpt-4.1-mini",
    temperature=0.3
)

# MLflow Configuration
mlflow_config = MLflowConfig(
    experiment_id="3594949877619541",
    registry_uri="databricks",
    model_name="VM_Agent_Evaluator"
)

# Set experiment
mlflow.set_experiment(experiment_id=mlflow_config.experiment_id)

# Set registry
mlflow.set_registry_uri(mlflow_config.registry_uri)

print("✓ Configuration loaded")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Test Cases

# COMMAND ----------

test_cases = get_default_test_cases()

print(f"✓ Loaded {len(test_cases)} test cases")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Experiment & Register Model

# COMMAND ----------

# Create agent
agent = VMManagementAgent(azure_config)

# Create evaluator
evaluator = AgentEvaluator(agent, test_cases)

# Start parent run
with mlflow.start_run(run_name=f"Registration_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as parent_run:
    
    # Set description
    description = f"""# VM Management Agent - Model Registration Run

**Run Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Purpose**: Official model registration

## Model Configuration
- **Model**: {azure_config.model_name}
- **Temperature**: {azure_config.temperature}
- **Total Test Cases**: {len(test_cases)}
"""
    mlflow.set_tag("mlflow.note.content", description)
    mlflow.set_tag("experiment_type", "registration")
    
    # Log parameters
    mlflow.log_param("model_name", azure_config.model_name)
    mlflow.log_param("temperature", azure_config.temperature)
    mlflow.log_param("total_test_cases", len(test_cases))
    
    # Log initial model
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=agent,
        pip_requirements=["openai>=1.0.0", "pandas", "tiktoken"]
    )
    
    # Run evaluation
    eval_run_id, metrics, results_df = evaluator.run_evaluation(parent_run.info.run_id)
    
    # Log evaluation artifacts
    evaluator.log_evaluation_artifacts(eval_run_id, metrics, results_df)
    
    # ============================================
    # MODEL REGISTRATION
    # ============================================
    print("\n" + "="*60)
    print("REGISTERING MODEL")
    print("="*60)
    
    registered_model = mlflow.register_model(
        model_uri=f"runs:/{eval_run_id}/model",
        name=mlflow_config.model_name,
        tags={
            "evaluation_run_id": eval_run_id,
            "parent_run_id": parent_run.info.run_id,
            "model_type": azure_config.model_name,
            "purpose": "VM Management Response Evaluation",
            "test_cases_count": str(len(test_cases)),
            "registration_date": datetime.now().isoformat()
        }
    )
    
    print(f"\n✅ Model registered: {registered_model.name}")
    print(f"✅ Model version: {registered_model.version}")
    print(f"✅ Source Run (Evaluation): {eval_run_id}")
    
    print("\n" + "="*60)
    print("REGISTRATION COMPLETED")
    print("="*60)
    print(f"📊 Key Metrics:")
    for metric_name, metric_value in list(metrics.items())[:5]:
        print(f"  {metric_name}: {metric_value}")
    
    print(f"\n🔗 View model: https://your_workspace.azuredatabricks.net/explore/data/models/{mlflow_config.model_name}")
    print(f"🔗 View experiment: https://your_workspace.azuredatabricks.net/ml/experiments/{mlflow_config.experiment_id}/runs/{eval_run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## View Results

# COMMAND ----------

display(results_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Model Version Details

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()
latest_version = client.get_latest_versions(mlflow_config.model_name, stages=[])[0]

print(f"Model Name: {latest_version.name}")
print(f"Version: {latest_version.version}")
print(f"Status: {latest_version.status}")
print(f"Source Run: {latest_version.run_id}")
print(f"\nTags:")
for key, value in latest_version.tags.items():
    print(f"  {key}: {value}")