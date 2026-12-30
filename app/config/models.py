import os
from functools import lru_cache

# Settings loads the project's .env explicitly; avoid LiteLLM's import-time
# dotenv.load_dotenv() from walking parent directories into unrelated .env files.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

from agents.extensions.models.litellm_model import LitellmModel
from app.config.request_key import get_request_api_key, get_request_model, provider_of
from app.config.settings import get_settings


def _server_key(provider: str) -> str | None:
    """Return the server-configured key (env / secrets) for a provider, if any."""
    settings = get_settings()
    secret = {"gemini": settings.gemini_api_key, "groq": settings.groq_api_key}.get(provider)
    if secret is None:
        return None
    value = secret.get_secret_value().strip()
    return value or None


def resolve_api_key(model: str) -> str | None:
    """Key to use for a model: the visitor's key for its provider, else the server key."""
    provider = provider_of(model)
    return get_request_api_key(provider) or _server_key(provider)


def has_api_key_for(model: str) -> bool:
    """True if a key is available for this model in the current request."""
    return resolve_api_key(model) is not None


class RequestScopedLitellmModel(LitellmModel):
    """LitellmModel that uses the model and key chosen for the current request.

    The agents are created once at import time and hold a reference to this model,
    so neither the model name nor the key can be fixed at construction. LiteLLM reads
    ``self.model`` and ``self.api_key`` on every call, so resolving them here lets each
    request use its own choice.
    """

    @property
    def model(self) -> str:  # type: ignore[override]
        return get_request_model() or self._default_model

    @model.setter
    def model(self, value: str) -> None:
        # LitellmModel.__init__ assigns self.model; keep it as the default.
        self._default_model = value

    @property
    def api_key(self) -> str | None:  # type: ignore[override]
        return resolve_api_key(self.model)

    @api_key.setter
    def api_key(self, value: str | None) -> None:
        # Keys are resolved per call from the request or server settings; ignore the constructor value.
        pass


@lru_cache(maxsize=1)
def get_default_model() -> LitellmModel:
    """Create and cache the shared LiteLLM model instance used by every agent."""
    settings = get_settings()
    return RequestScopedLitellmModel(model=settings.gemini_model)
