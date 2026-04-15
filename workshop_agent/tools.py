"""
Mock Tools
==========
Each function decorated with @tool becomes available to the LangGraph agent.

To add a new tool:
  1. Write a function with a docstring (the agent reads this to decide when to call it).
  2. Decorate it with @tool.
  3. Add it to the list returned by get_all_tools().
"""

import random

from langchain_core.tools import tool

# ──────────────────────────────────────────────────────────────────────────────
# In-memory task store (resets each run)
# ──────────────────────────────────────────────────────────────────────────────
_tasks = []


# ──────────────────────────────────────────────────────────────────────────────
# Tool definitions
# ──────────────────────────────────────────────────────────────────────────────

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: Name of the city (e.g. "Berlin", "New York").
    """
    # Mock data — replace with a real API call if you like!
    conditions = ["sunny", "cloudy", "rainy", "partly cloudy", "windy"]
    temp = random.randint(-5, 35)
    condition = random.choice(conditions)
    return f"Weather in {city}: {temp}°C, {condition}."


@tool
def manage_task(action: str, task: str = "") -> str:
    """Manage a simple task list. Supports adding, listing, and completing tasks.

    Args:
        action: One of "add", "list", or "complete".
        task: The task description (required for "add" and "complete").
    """
    action = action.lower().strip()

    if action == "add":
        if not task:
            return "Please provide a task description."
        _tasks.append({"task": task, "done": False})
        return f"Added task: '{task}' (total: {len(_tasks)})"

    if action == "list":
        if not _tasks:
            return "No tasks yet. Add one with action='add'."
        lines = []
        for i, t in enumerate(_tasks, 1):
            status = "done" if t["done"] else "todo"
            lines.append(f"  {i}. [{status}] {t['task']}")
        return "Tasks:\n" + "\n".join(lines)

    if action == "complete":
        if not task:
            return "Please specify which task to complete."
        for t in _tasks:
            if task.lower() in t["task"].lower():
                t["done"] = True
                return f"Marked as done: '{t['task']}'"
        return f"No task matching '{task}' found."

    return f"Unknown action '{action}'. Use 'add', 'list', or 'complete'."


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Args:
        expression: A math expression like "2 + 3 * 4" or "sqrt(16)".
    """
    import math

    # Provide common math functions in the eval namespace
    allowed = {
        k: getattr(math, k)
        for k in dir(math)
        if not k.startswith("_")
    }
    allowed["abs"] = abs
    allowed["round"] = round

    try:
        result = eval(expression, {"__builtins__": {}}, allowed)  # noqa: S307
        return f"{expression} = {result}"
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}"


# ──────────────────────────────────────────────────────────────────────────────
# Tool registry — add or remove tools here
# ──────────────────────────────────────────────────────────────────────────────

def get_all_tools() -> list:
    """Return the list of tools available to the agent.

    Workshop exercise: add your own @tool function above, then include it here.
    """
    return [get_weather, manage_task, calculate]
