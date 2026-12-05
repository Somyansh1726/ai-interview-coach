import re
from collections.abc import Callable
from typing import Any, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "qwen2.5:1.5b"
T = TypeVar("T", bound=BaseModel)


def strip_code_fences(text: str) -> str:
    """Remove accidental markdown code fences around JSON or text."""
    cleaned = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def _extract_content(response: Any) -> str:
    """Safely read message text from an Ollama response object or dict."""
    if isinstance(response, dict):
        return str(response.get("message", {}).get("content", "")).strip()
    message = getattr(response, "message", None)
    return str(getattr(message, "content", "")).strip()


class OllamaClient:
    """Thin wrapper around Ollama with Pydantic validation and auto-retry."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        chat_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.model = model
        self._chat = chat_fn or ollama.chat

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> str:
        """Generate a plain text response (used for asking interview questions)."""
        response = self._chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature},
        )
        return _extract_content(response)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
        max_retries: int = 1,
    ) -> T:
        """Generate JSON matching a Pydantic schema, retrying once on bad output."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        schema = response_model.model_json_schema()
        last_error: Exception | None = None

        for _ in range(max_retries + 1):
            response = self._chat(
                model=self.model,
                messages=messages,
                format=schema,
                options={"temperature": temperature},
            )
            raw_text = strip_code_fences(_extract_content(response))

            try:
                return response_model.model_validate_json(raw_text)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed validation: {exc}. "
                            "Return ONLY valid JSON matching the required schema."
                        ),
                    }
                )

        raise ValueError(
            f"Model failed to return valid {response_model.__name__} "
            f"after {max_retries + 1} attempts: {last_error}"
        )