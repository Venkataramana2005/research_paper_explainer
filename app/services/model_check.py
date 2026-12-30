"""Send one tiny request to a model to check that the key works, the model name is valid,
and the rate limit has not been hit. Used by the sidebar "Check key and model" button.
"""

from litellm import acompletion
from litellm.exceptions import AuthenticationError, NotFoundError, RateLimitError


async def check_model(model: str, api_key: str | None) -> tuple[str, str]:
    """Return (status, message). status is one of: ok, no_key, auth, not_found, rate_limit, error."""
    if not api_key:
        return "no_key", "No API key for this model's provider yet."
    try:
        await acompletion(
            model=model,
            messages=[{"role": "user", "content": "Reply with the word OK."}],
            api_key=api_key,
            max_tokens=5,
        )
        return "ok", "The key works and the model responded."
    except AuthenticationError:
        return "auth", "The provider rejected this key. Check that it is copied correctly."
    except NotFoundError:
        return "not_found", "This model name is not available. Pick another model."
    except RateLimitError:
        return "rate_limit", "Rate limit reached for this key or model. Wait a minute, or pick another model."
    except Exception as exc:  # noqa: BLE001 - show any other provider error to the user
        return "error", f"Request failed: {str(exc)[:200]}"
