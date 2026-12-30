"""Models offered in the UI selector. LiteLLM model strings: '<provider>/<model>'.

Names are from the providers' model docs (checked Dec 2026). Use the sidebar
"Check key and model" button to confirm a name works for your key.
Edit these lists to add or remove models. Provider names must match the key
fields in the UI ('gemini' or 'groq').
"""

GEMINI_MODELS: list[str] = [
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.7-flash",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
]

GROQ_MODELS: list[str] = [
    "groq/llama-3.3-70b-versatile",
    "groq/llama-3.1-8b-instant",
    "groq/openai/gpt-oss-120b",
]

MODEL_OPTIONS: list[str] = GEMINI_MODELS + GROQ_MODELS

# Groq free-tier limits per model, as published in Groq's rate-limit docs and
# third-party summaries (Dec 2026). Limits are per organization and change often;
# check your account's limits page for the current values.
GROQ_FREE_TIER_LIMITS: dict[str, str] = {
    "groq/llama-3.3-70b-versatile": "30 requests/min, 12,000 tokens/min",
    "groq/llama-3.1-8b-instant": "14,400 requests/day",
    "groq/openai/gpt-oss-120b": "30 requests/min, 1,000 requests/day, 8,000 tokens/min",
}
