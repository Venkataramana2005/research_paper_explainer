from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
STORAGE_DIR = PROJECT_ROOT / "storage"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr = Field(description="API key for Gemini API")
    groq_api_key: SecretStr | None = Field(
        default=None,
        description="Optional Groq API key (checked by secret-leak output guardrail)",
    )
    gemini_model: str = "gemini/gemini-3.1-flash-lite"
    storage_dir: Path = STORAGE_DIR


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as err:
        raise RuntimeError(f"Configuration Error: {err}") from err


if __name__ == "__main__":
    print(get_settings().model_dump_json(indent=4))
