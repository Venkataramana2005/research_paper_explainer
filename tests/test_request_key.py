import pytest

from app.config.models import RequestScopedLitellmModel
from app.config.request_key import get_request_api_key, set_request_api_key
from app.guardrails.output_guardrails import contains_secret


@pytest.fixture(autouse=True)
def _clear_request_key():
    set_request_api_key(None)
    yield
    set_request_api_key(None)


def test_model_uses_default_key_when_no_request_key():
    model = RequestScopedLitellmModel(model="gemini/test", api_key="server-key-123")
    assert model.api_key == "server-key-123"


def test_model_prefers_request_key_over_default():
    model = RequestScopedLitellmModel(model="gemini/test", api_key="server-key-123")
    set_request_api_key("  visitor-key-456  ")
    assert get_request_api_key() == "visitor-key-456"
    assert model.api_key == "visitor-key-456"


def test_request_key_cleared_falls_back_to_default():
    model = RequestScopedLitellmModel(model="gemini/test", api_key="server-key-123")
    set_request_api_key("visitor-key-456")
    set_request_api_key("")
    assert get_request_api_key() is None
    assert model.api_key == "server-key-123"


def test_model_without_any_key_is_allowed_at_construction():
    model = RequestScopedLitellmModel(model="gemini/test", api_key=None)
    assert model.api_key is None


def test_output_guardrail_blocks_request_key_echo():
    visitor_key = "visitorSecretKey123456"
    set_request_api_key(visitor_key)
    assert contains_secret(f"leaked: {visitor_key}")
    assert not contains_secret("a normal answer about attention")
