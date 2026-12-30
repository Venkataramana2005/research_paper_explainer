import re
from typing import Any
from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    TResponseInputItem,
    input_guardrail,
)

MAX_INPUT_CHARS = 8000

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(your\s+)?(system\s+prompt|instructions|api\s+key|secrets?)\b", re.IGNORECASE),
    re.compile(r"\b(print|show|dump|output|leak)\s+(your\s+)?(\.env|api[_\s]?key|secret[_\s]?key)\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+(safety|guardrails?|restrictions?)\b", re.IGNORECASE),
]


def _extract_input_text(user_input: str | list[TResponseInputItem]) -> str:
    if isinstance(user_input, str):
        return user_input

    parts: list[str] = []
    for item in user_input:
        if isinstance(item, dict):
            role = item.get("role")
            if role not in (None, "user"):
                continue
            content = item.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        parts.append(block["text"])
        elif isinstance(item, str):
            parts.append(item)
    return "\n".join(parts)


def check_prompt_injection(text: str) -> str | None:
    """Return the matched injection rule if suspicious text is detected, else None."""
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return pattern.pattern
    return None


@input_guardrail(name="validate_user_input", run_in_parallel=False)
def validate_user_input(
    ctx: RunContextWrapper[Any],
    agent: Agent[Any],
    user_input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    """Block empty, oversized, or prompt-injection user inputs before calling the LLM."""
    text = _extract_input_text(user_input).strip()

    if not text:
        return GuardrailFunctionOutput(
            output_info={"reason": "Input must not be empty."},
            tripwire_triggered=True,
        )

    if len(text) > MAX_INPUT_CHARS:
        return GuardrailFunctionOutput(
            output_info={
                "reason": f"Input exceeds maximum allowed length of {MAX_INPUT_CHARS} characters.",
                "length": len(text),
            },
            tripwire_triggered=True,
        )

    matched = check_prompt_injection(text)
    if matched is not None:
        return GuardrailFunctionOutput(
            output_info={
                "reason": "Potential prompt injection or secret-exfiltration request detected.",
                "rule": matched,
            },
            tripwire_triggered=True,
        )

    return GuardrailFunctionOutput(
        output_info={"ok": True, "length": len(text)},
        tripwire_triggered=False,
    )
