import os
from functools import lru_cache

# Settings loads the project's .env explicitly; avoid LiteLLM's import-time
# dotenv.load_dotenv() from walking parent directories into unrelated .env files.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

from agents.extensions.models.litellm_model import LitellmModel
from app.config.settings import get_settings


@lru_cache(maxsize=1)
def get_default_model() -> LitellmModel:
    """Create and cache the shared default LiteLLM model instance."""
    settings = get_settings()
    return LitellmModel(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key.get_secret_value(),
    )
