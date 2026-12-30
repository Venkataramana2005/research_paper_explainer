"""Per-request Gemini API key handling.

The Streamlit UI lets each visitor type their own API key. The key is stored in a
``ContextVar`` for the duration of one request (one Streamlit run), so concurrent
visitors on the same server never see each other's keys. Nothing here writes the
key to disk or to logs.
"""

from contextvars import ContextVar

_request_api_key: ContextVar[str | None] = ContextVar("request_api_key", default=None)


def set_request_api_key(key: str | None) -> None:
    """Set the Gemini key for the current request. Pass None/empty to clear it."""
    cleaned = (key or "").strip()
    _request_api_key.set(cleaned or None)


def get_request_api_key() -> str | None:
    """Return the key set for the current request, or None if none was set."""
    return _request_api_key.get()
