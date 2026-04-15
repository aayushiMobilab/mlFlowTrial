"""
Prompts and system messages for VM Management Agent
"""

SYSTEM_MESSAGE = """You are a testing expert evaluating an AI assistant for VM management.
Evaluate responses objectively based on intent understanding and response quality."""

EVALUATION_SYSTEM_MESSAGE = """You are an evaluation expert. 
Rate responses for VM management requests based on:
1. Intent Understanding
2. Completeness
3. Clarity

Respond only with valid JSON."""

def get_evaluation_prompt(prompt: str, prediction: str, expected_behavior: str) -> str:
    """Generate evaluation prompt for GPT-4 as judge"""
    return f"""
You are evaluating an AI assistant's response for VM management.

User Prompt: {prompt}
Expected Behavior: {expected_behavior}
AI Response: {prediction}

Rate the response on a scale of 1-10 for:
1. Intent Understanding (did it understand what was requested?)
2. Completeness (did it address all aspects?)
3. Clarity (is the response clear and professional?)

Respond ONLY with JSON:
{{
    "intent_score": <1-10>,
    "completeness_score": <1-10>,
    "clarity_score": <1-10>,
    "reasoning": "<brief explanation>"
}}
"""