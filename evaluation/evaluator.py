"""
Evaluation logic for VM Management Agent
"""
import mlflow
import pandas as pd
from typing import List, Dict, Any, Optional
import tempfile
import os

from agent.vm_agent import VMManagementAgent
from agent.config import AzureOpenAIConfig
from .test_cases import ChatPrompt
from .metrics import calculate_all_metrics


class AgentEvaluator:
    """Handles agent evaluation workflow"""
    
    def __init__(self, agent: VMManagementAgent, test_cases: List[ChatPrompt]):
        self.agent = agent
        self.test_cases = test_cases
        self.eval_data = self._prepare_eval_data()
    
    def _prepare_eval_data(self) -> pd.DataFrame:
        """Prepare evaluation dataset from test cases"""
        return pd.DataFrame({
            "prompt": [cp.prompt for cp in self.test_cases],
            "expected_behavior": [cp.expected_behavior for cp in self.test_cases],
            "test_id": [cp.test_id for cp in self.test_cases],
            "ground_truth": [cp.ground_truth if cp.ground_truth else cp.expected_behavior 
                           for cp in self.test_cases]
        })
    
    def run_evaluation(self, parent_run_id: str) -> tuple[str, Dict[str, float], pd.DataFrame]:
        """
        Run evaluation and return results
        
        Args:
            parent_run_id: Parent MLflow run ID
            
        Returns:
            Tuple of (eval_run_id, metrics, results_dataframe)
        """
        print("\n🔄 Starting evaluation...")
        
        # Run MLflow evaluation
        eval_results = mlflow.evaluate(
            model=f"runs:/{parent_run_id}/model",
            data=self.eval_data,
            targets="ground_truth",
            model_type="text",
            evaluators="default",
            evaluator_config={
                "col_mapping": {
                    "inputs": "prompt",
                    "targets": "ground_truth"
                }
            }
        )
        
        eval_run_id = eval_results.run_id
        print(f"✅ Evaluation Run ID: {eval_run_id}")
        
        # Calculate manual metrics
        print("\n📊 Calculating metrics...")
        predictions = self.agent.predict(None, self.eval_data[["prompt"]])
        metrics = calculate_all_metrics(predictions, self.eval_data, self.test_cases)
        
        # Create results dataframe
        results_df = pd.DataFrame({
            "test_id": [cp.test_id for cp in self.test_cases],
            "prompt": self.eval_data["prompt"],
            "expected_behavior": self.eval_data["expected_behavior"],
            "prediction": predictions,
            "ground_truth": self.eval_data["ground_truth"]
        })
        
        return eval_run_id, metrics, results_df
    
    def log_evaluation_artifacts(self, eval_run_id: str, metrics: Dict[str, float], 
                                results_df: pd.DataFrame):
        """
        Log evaluation artifacts to MLflow
        
        Args:
            eval_run_id: Evaluation run ID
            metrics: Calculated metrics
            results_df: Results dataframe
        """
        with mlflow.start_run(run_id=eval_run_id):
            
            # Set description
            self._set_evaluation_description()
            
            # Log the agent model
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=self.agent,
                pip_requirements=["openai>=1.0.0", "pandas", "tiktoken"]
            )
            
            # Log metrics
            print("\n📝 Logging metrics...")
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
                print(f"  ✓ {metric_name}: {metric_value}")
            
            # Log results as CSV
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                temp_csv = f.name
                results_df.to_csv(temp_csv, index=False)
            
            mlflow.log_artifact(temp_csv, "evaluation_results.csv")
            os.unlink(temp_csv)
            
            # Log test case metadata
            mlflow.log_dict(
                {
                    "test_cases": [
                        {
                            "test_id": cp.test_id,
                            "prompt": cp.prompt,
                            "expected_behavior": cp.expected_behavior,
                            "has_ground_truth": cp.ground_truth is not None
                        }
                        for cp in self.test_cases
                    ]
                },
                "test_case_metadata.json"
            )
            
            # Log metrics summary
            mlflow.log_dict(metrics, "metrics_summary.json")
        
        print("✅ All artifacts logged!")
    
    def _set_evaluation_description(self):
        """Set evaluation run description"""
        description = f"""# Evaluation Results Summary

## Test Execution Summary
- **Total Tests**: {len(self.test_cases)}
- **Tests with Ground Truth**: {sum(1 for cp in self.test_cases if cp.ground_truth)}

## Artifacts Generated
- `evaluation_results.csv`: Detailed predictions and scores
- `test_case_metadata.json`: Test case definitions
- `metrics_summary.json`: Aggregated metrics
"""
        mlflow.set_tag("mlflow.note.content", description)