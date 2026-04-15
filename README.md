# VM Management Agent with MLflow

A sophisticated AI agent for VM management built with Azure OpenAI and MLflow for experiment tracking and model management.

## Overview

This project implements a VM Management Agent that leverages Azure OpenAI (GPT-4 mini) to handle VM-related requests. It includes comprehensive evaluation capabilities, metrics tracking, and model registry integration with MLflow and Databricks.

## Features

- **AI-Powered Agent**: Uses Azure OpenAI's GPT-4 mini for intelligent VM management responses
- **MLflow Integration**: Full experiment tracking and model registry support
- **Comprehensive Evaluation**: Built-in evaluation framework with custom metrics
- **Model Versioning**: Register and manage model versions in Databricks
- **Databricks Notebooks**: Ready-to-use notebooks for experimentation and model registration
- **Type Safety**: Full type hints throughout the codebase

## Project Structure

```
mlFlowTrial/
├── agent/                          # Core agent implementation
│   ├── __init__.py
│   ├── config.py                   # Configuration classes (Azure, MLflow)
│   ├── prompts.py                  # System prompts and prompt templates
│   └── vm_agent.py                 # VMManagementAgent class
├── evaluation/                     # Evaluation framework
│   ├── __init__.py
│   ├── evaluator.py                # AgentEvaluator for running experiments
│   ├── metrics.py                  # Custom metrics calculation
│   └── test_cases.py               # Test case definitions
├── notebooks/                      # Databricks notebooks
│   ├── 01_run_experiment.py        # Run experiments without registration
│   └── 02_register_model.py        # Run experiments and register model
└── requirements.txt                # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8+
- Azure OpenAI API access
- Databricks workspace (for MLflow registry)
- pip

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd mlFlowTrial
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
export AZURE_OPENAI_ENDPOINT="your_endpoint"
export AZURE_OPENAI_DEPLOYMENT="your_deployment"
export AZURE_OPENAI_API_VERSION="your_version"
export AZURE_OPENAI_API_KEY="your_key"
export MLFLOW_EXPERIMENT_ID="your_experiment_id"
export MLFLOW_REGISTRY_URI="databricks"  # or "databricks-uc"
```

Or create a `.env` file:
```
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_DEPLOYMENT=your_deployment
AZURE_OPENAI_API_VERSION=your_version
AZURE_OPENAI_API_KEY=your_key
MLFLOW_EXPERIMENT_ID=your_experiment_id
MLFLOW_REGISTRY_URI=databricks
```

## Usage

### Configuration

The project uses two main configuration classes:

#### AzureOpenAIConfig
```python
from agent.config import AzureOpenAIConfig

config = AzureOpenAIConfig(
    endpoint="https://your-resource.openai.azure.com/",
    deployment="gpt-4-mini",
    api_version="2024-02-15-preview",
    api_key="your-api-key",
    model_name="gpt-4.1-mini",
    temperature=0.3
)

# Or load from environment variables
config = AzureOpenAIConfig.from_env()
```

#### MLflowConfig
```python
from agent.config import MLflowConfig

mlflow_config = MLflowConfig(
    experiment_id="your_experiment_id",
    registry_uri="databricks",
    model_name="VM_Agent_Evaluator"
)

# Or load from environment variables
mlflow_config = MLflowConfig.from_env()
```

### Running the Agent

```python
from agent.vm_agent import VMManagementAgent
from agent.config import AzureOpenAIConfig

# Initialize config and agent
config = AzureOpenAIConfig.from_env()
agent = VMManagementAgent(config)

# Generate a single response
response = agent.generate_single_response("How do I restart a VM?")
print(response)
```

### Running Experiments

#### Option 1: Experiment without Model Registration

Use the `01_run_experiment.py` notebook in Databricks:
- Runs evaluation on test cases
- Logs metrics and artifacts to MLflow
- Does not register the model

```bash
# In Databricks notebook
%run ./notebooks/01_run_experiment.py
```

#### Option 2: Experiment with Model Registration

Use the `02_register_model.py` notebook in Databricks:
- Runs full evaluation
- Automatically registers the model as a new version
- Tags the model with evaluation metadata

```bash
# In Databricks notebook
%run ./notebooks/02_register_model.py
```

### Custom Test Cases

Add your test cases in `evaluation/test_cases.py`:

```python
from evaluation.test_cases import ChatPrompt

test_cases = [
    ChatPrompt(
        test_id="test_001",
        prompt="How do I start a stopped VM?",
        expected_behavior="Provide clear steps to start a VM",
        ground_truth="The response should explain starting a VM via Azure Portal or CLI"
    ),
    # Add more test cases...
]
```

## Architecture

### VMManagementAgent

The core agent class that extends `mlflow.pyfunc.PythonModel`:

- **`predict(context, model_input)`**: Batch prediction on a DataFrame of prompts
- **`generate_single_response(prompt)`**: Generate a single response for a prompt
- **`_get_client()`**: Initialize Azure OpenAI client

### AgentEvaluator

Orchestrates the evaluation workflow:

- Prepares evaluation data from test cases
- Runs MLflow evaluation
- Calculates custom metrics
- Logs artifacts and metadata

### Evaluation Metrics

Custom metrics calculated in `evaluation/metrics.py`:
- Intent Understanding Score
- Completeness Score
- Clarity Score
- Overall Quality Score

## Workflow

```
1. Configure Azure OpenAI and MLflow settings
2. Define test cases (prompts + expected behaviors)
3. Create VMManagementAgent instance
4. Run AgentEvaluator to generate predictions and metrics
5. MLflow logs all artifacts, metrics, and model
6. (Optional) Register model to Databricks registry
7. View results in MLflow/Databricks UI
```

## Output Artifacts

When running experiments, the following artifacts are logged to MLflow:

- `model/`: The serialized VMManagementAgent model
- `evaluation_results.csv`: Detailed predictions and scores
- `test_case_metadata.json`: Test case definitions
- `metrics_summary.json`: Aggregated evaluation metrics

## Dependencies

Key dependencies:

- **mlflow** (≥3.0.0): Experiment tracking and model registry
- **openai** (≥1.0.0): Azure OpenAI API client
- **pandas** (≥2.0.0): Data processing
- **tiktoken** (≥0.5.0): Token counting for LLM costs
- **flask**, **jinja2**: MLflow dependencies
- **python-dotenv** (≥1.0.0): Environment variable management
- **pytest** (≥7.4.0): Testing framework

See `requirements.txt` for complete list.

## Configuration via Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint | Yes |
| `AZURE_OPENAI_DEPLOYMENT` | Deployment name in Azure OpenAI | Yes |
| `AZURE_OPENAI_API_VERSION` | API version (e.g., 2024-02-15-preview) | Yes |
| `AZURE_OPENAI_API_KEY` | API key for authentication | Yes |
| `MODEL_NAME` | Model name (default: gpt-4.1-mini) | No |
| `TEMPERATURE` | Temperature for generation (default: 0.3) | No |
| `MLFLOW_EXPERIMENT_ID` | MLflow experiment ID | No |
| `MLFLOW_REGISTRY_URI` | Registry URI (default: databricks) | No |

## Development

### Running Tests

```bash
pytest evaluation/ -v
```

### Code Quality

```bash
# Format code
black agent/ evaluation/

# Lint
flake8 agent/ evaluation/

# Type checking
mypy agent/ evaluation/
```

## Best Practices

1. **Environment Variables**: Always use environment variables for sensitive data (API keys)
2. **Test Cases**: Define comprehensive test cases with clear expected behaviors
3. **Temperature**: Use lower temperatures (0.1-0.3) for consistent, deterministic responses
4. **Metrics**: Monitor multiple metrics, not just accuracy
5. **Versioning**: Register model versions after validation

## Troubleshooting

### Azure OpenAI Connection Errors
- Verify endpoint and API key are correct
- Check API version is valid
- Ensure deployment name matches your Azure OpenAI instance

### MLflow Registry Issues
- Confirm Databricks workspace credentials are configured
- Check experiment ID is valid
- Verify registry URI matches your setup

### Evaluation Failures
- Ensure test cases are properly formatted
- Check that prompts are not empty
- Verify Azure OpenAI quota is not exceeded

## Contributing

1. Create a feature branch
2. Make your changes
3. Add tests for new functionality
4. Run code quality checks
5. Submit a pull request

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Support

For issues or questions:
1. Check existing issues in the repository
2. Create a new issue with detailed information
3. Include error logs and configuration details (without sensitive data)

## Roadmap

- [ ] Add more evaluation metrics
- [ ] Support multiple LLM providers (OpenAI, Anthropic, etc.)
- [ ] Add prompt optimization module
- [ ] Implement cost tracking for API calls
- [ ] Add advanced evaluation with custom judges
- [ ] Support streaming responses

---

**Last Updated**: April 2026
