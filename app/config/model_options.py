"""Models offered in the UI selector. LiteLLM model strings: '<provider>/<model>'.

Edit this list to add or remove models. Provider names must match the key fields
in the UI ('gemini' or 'groq').
"""

GEMINI_MODELS: list[str] = [
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-pro",
]

GROQ_MODELS: list[str] = [
    "groq/llama-3.3-70b-versatile",
    "groq/llama-3.1-8b-instant",
]

MODEL_OPTIONS: list[str] = GEMINI_MODELS + GROQ_MODELS
