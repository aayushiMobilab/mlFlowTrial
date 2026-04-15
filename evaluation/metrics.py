"""
Metrics calculation for agent evaluation
"""
import pandas as pd
from typing import List, Dict, Any
import time


def calculate_basic_metrics(predictions: List[str], eval_data: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate basic metrics for predictions
    
    Args:
        predictions: List of model predictions
        eval_data: Evaluation dataset
        
    Returns:
        Dictionary of metric name -> value
    """
    metrics = {
        "total_predictions": len(predictions),
        "avg_response_length": sum(len(str(p)) for p in predictions) / len(predictions),
        "test_cases_completed": len(predictions),
        "timestamp": time.time()
    }
    
    return metrics


def calculate_token_metrics(predictions: List[str], eval_data: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate token-based metrics
    
    Args:
        predictions: List of model predictions
        eval_data: Evaluation dataset
        
    Returns:
        Dictionary of token metrics
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model("gpt-4")
        
        total_input_tokens = sum(len(encoding.encode(p)) for p in eval_data["prompt"])
        total_output_tokens = sum(len(encoding.encode(str(p))) for p in predictions)
        
        return {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_input_tokens": total_input_tokens / len(predictions),
            "avg_output_tokens": total_output_tokens / len(predictions)
        }
    except Exception as e:
        print(f"⚠️ Could not calculate token metrics: {e}")
        return {}


def calculate_all_metrics(predictions: List[str], eval_data: pd.DataFrame, 
                         test_cases: List) -> Dict[str, float]:
    """
    Calculate all metrics
    
    Args:
        predictions: List of model predictions
        eval_data: Evaluation dataset
        test_cases: List of ChatPrompt objects
        
    Returns:
        Combined dictionary of all metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics.update(calculate_basic_metrics(predictions, eval_data))
    
    # Token metrics
    metrics.update(calculate_token_metrics(predictions, eval_data))
    
    # Ground truth coverage
    ground_truths_exist = sum(1 for cp in test_cases if cp.ground_truth)
    if ground_truths_exist > 0:
        metrics["ground_truth_coverage"] = (ground_truths_exist / len(test_cases)) * 100
    
    return metrics