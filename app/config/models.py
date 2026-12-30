import os
from functools import lru_cache

# Settings loads the project's .env explicitly; avoid LiteLLM's import-time
# dotenv.load_dotenv() from walking parent directories into unrelated .env files.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

from agents.extensions.models.litellm_model import LitellmModel
from app.config.request_key import get_request_api_key
from app.config.settings import get_settings


class RequestScopedLitellmModel(LitellmModel):
    """LitellmModel that uses the per-request UI key when one is set.

    The agents are created once at import time and hold a reference to this model,
    so the key cannot be fixed at construction. LiteLLM reads ``self.api_key`` on
    every call, so resolving it here lets each request use its own key.
    """

    @property
    def api_key(self) -> str | None:  # type: ignore[override]
        return get_request_api_key() or self._default_api_key

    @api_key.setter
    def api_key(self, value: str | None) -> None:
        # LitellmModel.__init__ assigns self.api_key; store it as the server default.
        self._default_api_key = value


@lru_cache(maxsize=1)
def get_default_model() -> LitellmModel:
    """Create and cache the shared default LiteLLM model instance."""
    settings = get_settings()
    default_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    return RequestScopedLitellmModel(model=settings.gemini_model, api_key=default_key)


def has_gemini_api_key() -> bool:
    """True if a key is available for this request (UI-entered or server-configured)."""
    if get_request_api_key():
        return True
    try:
        settings = get_settings()
    except Exception:
        return False
    return settings.gemini_api_key is not None and bool(
        settings.gemini_api_key.get_secret_value().strip()
    )
