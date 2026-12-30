import re
from typing import Any
from pydantic import BaseModel
from agents import Agent, GuardrailFunctionOutput, RunContextWrapper, output_guardrail

from app.config.request_key import get_request_api_key
from app.config.settings import get_settings

_SECRET_PATTERNS = [
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),      # Google / Gemini API keys
    re.compile(r"\bgsk_[0-9A-Za-z]{20,}\b"),         # Groq API keys
    re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}\b"),       # OpenAI-style API keys
]


def _configured_secret_values() -> list[str]:
    secrets: list[str] = []
    # The key typed into the UI for this request must never leak back either.
    session_key = (get_request_api_key() or "").strip()
    if len(session_key) >= 8:
        secrets.append(session_key)
    try:
        settings = get_settings()
    except Exception:
        return secrets
    if settings.gemini_api_key is not None:
        gemini = settings.gemini_api_key.get_secret_value().strip()
        if len(gemini) >= 8:
            secrets.append(gemini)
    if settings.groq_api_key is not None:
        groq = settings.groq_api_key.get_secret_value().strip()
        if len(groq) >= 8:
            secrets.append(groq)
    return secrets


def contains_secret(text: str) -> bool:
    """Return True if text matches known API key patterns or configured secret values."""
    if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
        return True
    return any(secret in text for secret in _configured_secret_values())


@output_guardrail(name="validate_agent_output")
def validate_agent_output(
    ctx: RunContextWrapper[Any],
    agent: Agent[Any],
    agent_output: Any,
) -> GuardrailFunctionOutput:
    """Ensure agent output is non-empty and does not leak API keys or secrets."""
    if agent_output is None:
        return GuardrailFunctionOutput(
            output_info={"reason": "Agent produced empty (None) output."},
            tripwire_triggered=True,
        )

    if isinstance(agent_output, BaseModel):
        serialized = agent_output.model_dump_json()
    elif isinstance(agent_output, str):
        if not agent_output.strip():
            return GuardrailFunctionOutput(
                output_info={"reason": "Agent produced blank text output."},
                tripwire_triggered=True,
            )
        serialized = agent_output
    else:
        serialized = str(agent_output)

    if contains_secret(serialized):
        return GuardrailFunctionOutput(
            output_info={"reason": "Agent output appears to contain a sensitive credential."},
            tripwire_triggered=True,
        )

    return GuardrailFunctionOutput(
        output_info={"ok": True, "length": len(serialized)},
        tripwire_triggered=False,
    )
