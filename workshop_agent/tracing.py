"""
MLflow Tracing
==============
Configures MLflow to trace LangChain/LangGraph calls to Databricks.

When configured, every agent invocation (LLM calls, tool calls, reasoning steps)
is automatically logged as a trace in your Databricks MLflow experiment.
"""

import logging

from workshop_agent.config import AgentConfig


class _MlflowSilencingFilter(logging.Filter):
    """Filter that drops all log records from mlflow.* loggers."""

    def filter(self, record):
        return not record.name.startswith("mlflow")


def _silence_mlflow_logs():
    """Suppress all MLflow log output, including from lazily-created loggers.

    MLflow creates some loggers at runtime (e.g. mlflow.entities.span) after
    autolog() is called. Setting levels on known loggers isn't enough — we also
    install a filter on the root logger to catch anything that propagates up.
    """
    # Silence already-created mlflow loggers
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith("mlflow"):
            logger = logging.getLogger(name)
            logger.setLevel(logging.CRITICAL)
            logger.handlers.clear()
            logger.propagate = False

    root_mlflow = logging.getLogger("mlflow")
    root_mlflow.setLevel(logging.CRITICAL)
    root_mlflow.handlers.clear()
    root_mlflow.addHandler(logging.NullHandler())
    root_mlflow.propagate = False

    # Catch-all: add a filter on the root logger so any mlflow message that
    # slips through (from lazily-created child loggers) is still dropped.
    logging.getLogger().addFilter(_MlflowSilencingFilter())


def configure_mlflow(config: AgentConfig) -> None:
    """Set up MLflow tracking pointed at Databricks.

    Requires these env vars in .env:
        MLFLOW_TRACKING_URI=databricks
        DATABRICKS_HOST=https://your-workspace.azuredatabricks.net
        DATABRICKS_TOKEN=dapi...
        MLFLOW_EXPERIMENT_ID=<experiment-id>
    """
    if not config.is_mlflow_configured:
        return

    try:
        import mlflow

        mlflow.set_tracking_uri(config.mlflow_tracking_uri)

        if config.mlflow_registry_uri:
            mlflow.set_registry_uri(config.mlflow_registry_uri)

        exp_id = (config.mlflow_experiment_id or "").strip()
        if exp_id:
            if exp_id.isdigit():
                mlflow.set_experiment(experiment_id=exp_id)
            else:
                mlflow.set_experiment(experiment_name=exp_id)

        # Auto-trace all LangChain/LangGraph calls
        mlflow.langchain.autolog()

        # Silence MLflow logs AFTER autolog, and install a root filter
        # to catch loggers created lazily at runtime
        _silence_mlflow_logs()

    except Exception as e:
        print(f"  [MLflow] Warning: could not configure tracing: {e}")
