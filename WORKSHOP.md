# LangGraph Workshop Agent

A simple conversational agent built with [LangGraph](https://langchain-ai.github.io/langgraph/) for hands-on learning.

## Prerequisites

- **Python 3.9+** installed on your machine
- An **OpenAI API key** or **Azure OpenAI** deployment
- **pip** (comes with Python)

## Quick Start

### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements-workshop.txt
```

### 3. Configure your API key

Create a `.env` file in the project root:

**Option A — OpenAI:**

```env
OPENAI_API_KEY=sk-your-key-here
```

**Option B — Azure OpenAI:**

```env
AGENT_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_KEY=your-key-here
```

### 4. Run the agent

```bash
python -m workshop_agent
```

Type messages and chat! Use `quit` to exit or `clear` to reset the conversation.

## Project Structure

```
workshop_agent/
├── config.py      # Model settings and provider config
├── prompts.py     # System prompt — edit this to change personality
├── tools.py       # Mock tools — add your own here
├── agent.py       # LangGraph agent wiring
├── main.py        # Console chat loop
└── __main__.py    # Package entry point
```

## How to Customize

### Change the system prompt

Edit `workshop_agent/prompts.py` — modify the `SYSTEM_PROMPT` string.

### Add a new tool

1. Open `workshop_agent/tools.py`
2. Write a new function with the `@tool` decorator:

```python
@tool
def lookup_user(name: str) -> str:
    """Look up a user by name and return their info."""
    return f"User '{name}' — role: developer, team: platform"
```

3. Add it to `get_all_tools()`:

```python
def get_all_tools() -> list:
    return [get_weather, manage_task, calculate, lookup_user]
```

4. Restart the agent — it will pick up the new tool automatically.

### Change the model

Set `OPENAI_MODEL` in your `.env` file or edit `config.py` directly.

## Environment Variables Reference

| Variable | Default | Description |
| --- | --- | --- |
| `AGENT_PROVIDER` | `openai` | LLM provider: `openai` or `azure` |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `AGENT_TEMPERATURE` | `1.0` | Sampling temperature |
| `AZURE_OPENAI_ENDPOINT` | — | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_DEPLOYMENT` | — | Azure deployment name |
| `AZURE_OPENAI_API_KEY` | — | Azure OpenAI API key |
| `AZURE_OPENAI_API_VERSION` | `2024-12-01-preview` | Azure API version |

## Workshop Exercises

1. **Change the persona** — Make the agent respond as a pirate, a Shakespearean scholar, or a tech support bot. Edit `prompts.py`.

2. **Add a new tool** — Create a `search_docs(query: str)` tool that returns mock search results. Wire it up in `get_all_tools()`.

3. **Restrict the agent** — Update the system prompt so the agent only answers questions about a specific topic (e.g. cooking recipes) and politely declines everything else.

4. **Try a different model** — Switch from `gpt-4o-mini` to `gpt-4o` and compare the quality of tool usage and responses.

5. **Add input validation** — Create a tool that validates user input (e.g. email format, phone numbers) and have the agent use it.
