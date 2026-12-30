"""Per-request LLM configuration: the chosen model and the API key for each provider.

The Streamlit UI lets each visitor pick a model and type their own keys. These values
are stored in ``ContextVar``s for the duration of one request (one Streamlit run), so
concurrent visitors on the same server never see each other's keys. Nothing here
writes keys to disk or to logs.
"""

from contextvars import ContextVar

_request_keys: ContextVar[dict[str, str] | None] = ContextVar("request_keys", default=None)
_request_model: ContextVar[str | None] = ContextVar("request_model", default=None)


def provider_of(model: str) -> str:
    """Return the LiteLLM provider prefix, e.g. 'groq' for 'groq/llama-3.3-70b-versatile'."""
    return model.split("/", 1)[0].lower() if "/" in model else "gemini"


def set_request_llm(model: str | None, api_keys: dict[str, str | None]) -> None:
    """Set the model and per-provider keys for the current request.

    Empty keys are dropped. Passing None for the model keeps the configured default.
    """
    cleaned = {
        provider.lower(): key.strip()
        for provider, key in api_keys.items()
        if key and key.strip()
    }
    _request_keys.set(cleaned)
    _request_model.set((model or "").strip() or None)


def get_request_model() -> str | None:
    """Return the model chosen for this request, or None to use the default."""
    return _request_model.get()


def get_request_api_key(provider: str) -> str | None:
    """Return the key the visitor entered for a provider in this request, if any."""
    return (_request_keys.get() or {}).get(provider.lower())


def get_all_request_keys() -> list[str]:
    """Return every key the visitor entered in this request (used by the leak guardrail)."""
    return list((_request_keys.get() or {}).values())
