import pytest

from app.config.model_options import MODEL_OPTIONS
from app.config.models import RequestScopedLitellmModel, has_api_key_for
from app.config.request_key import (
    get_all_request_keys,
    get_request_api_key,
    provider_of,
    set_request_llm,
)
from app.guardrails.output_guardrails import contains_secret


@pytest.fixture(autouse=True)
def _clear_request_config(monkeypatch):
    # Isolate from any real keys in the environment or .env.
    monkeypatch.setattr("app.config.models._server_key", lambda provider: None)
    set_request_llm(None, {})
    yield
    set_request_llm(None, {})


def test_provider_of_model_strings():
    assert provider_of("groq/llama-3.3-70b-versatile") == "groq"
    assert provider_of("gemini/gemini-2.5-flash") == "gemini"


def test_model_defaults_to_constructor_value_when_no_request_model():
    model = RequestScopedLitellmModel(model="gemini/gemini-3.1-flash-lite")
    assert model.model == "gemini/gemini-3.1-flash-lite"


def test_request_model_overrides_default():
    model = RequestScopedLitellmModel(model="gemini/gemini-3.1-flash-lite")
    set_request_llm("groq/llama-3.1-8b-instant", {})
    assert model.model == "groq/llama-3.1-8b-instant"


def test_key_is_chosen_by_the_selected_models_provider():
    model = RequestScopedLitellmModel(model="gemini/gemini-3.1-flash-lite")
    set_request_llm("gemini/gemini-2.5-flash", {"gemini": " gem-key-123 ", "groq": "groq-key-456"})
    assert model.api_key == "gem-key-123"

    set_request_llm("groq/llama-3.3-70b-versatile", {"gemini": "gem-key-123", "groq": "groq-key-456"})
    assert model.api_key == "groq-key-456"


def test_empty_keys_are_dropped():
    set_request_llm("groq/llama-3.3-70b-versatile", {"groq": "   ", "gemini": None})
    assert get_request_api_key("groq") is None
    assert not has_api_key_for("groq/llama-3.3-70b-versatile")


def test_missing_key_for_selected_provider_is_reported():
    # A Gemini key must not be used for a Groq model.
    set_request_llm("groq/llama-3.3-70b-versatile", {"gemini": "gem-key-123"})
    assert not has_api_key_for("groq/llama-3.3-70b-versatile")
    set_request_llm("gemini/gemini-2.5-flash", {"gemini": "gem-key-123"})
    assert has_api_key_for("gemini/gemini-2.5-flash")


def test_request_config_does_not_leak_between_runs():
    set_request_llm("groq/llama-3.3-70b-versatile", {"groq": "groq-key-456"})
    set_request_llm(None, {})
    assert get_all_request_keys() == []


def test_model_options_cover_both_providers():
    providers = {provider_of(m) for m in MODEL_OPTIONS}
    assert providers == {"gemini", "groq"}


def test_output_guardrail_blocks_either_request_key_echo():
    set_request_llm("groq/llama-3.3-70b-versatile", {"gemini": "visitorGeminiKey123", "groq": "visitorGroqKey4567"})
    assert contains_secret("leaked: visitorGroqKey4567")
    assert contains_secret("leaked: visitorGeminiKey123")
    assert not contains_secret("a normal answer about attention")


def test_check_model_reports_missing_key_without_calling_provider():
    import asyncio

    from app.services.model_check import check_model

    status, _ = asyncio.run(check_model("groq/llama-3.1-8b-instant", None))
    assert status == "no_key"
