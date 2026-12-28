import re
from collections.abc import Callable
from typing import Any, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_HOST = "http://127.0.0.1:11434"
T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached or errors out."""


class LLMOutputError(RuntimeError):
    """Raised when the model repeatedly fails to return valid structured output."""


def strip_code_fences(text: str) -> str:
    """Extract content inside markdown code fences even if extra chatter surrounds it."""
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def _extract_content(response: Any) -> str:
    """Safely read message text from an Ollama response object or dict."""
    if isinstance(response, dict):
        return str(response.get("message", {}).get("content", "")).strip()
    message = getattr(response, "message", None)
    return str(getattr(message, "content", "")).strip()


def _extract_model_names(response: Any) -> list[str]:
    """Read model names safely from either an Ollama ListResponse object or dict."""
    models = (
        response.get("models", [])
        if isinstance(response, dict)
        else getattr(response, "models", [])
    )
    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            name = item.get("model") or item.get("name") or ""
        else:
            name = getattr(item, "model", "") or getattr(item, "name", "") or ""
        if name:
            names.append(str(name))
    return names


class OllamaClient:
    """Thin wrapper around Ollama with timeouts, health check, and Pydantic retry."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: float = 60.0,
        chat_fn: Callable[..., Any] | None = None,
        health_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.timeout = timeout
        self._health_fn = health_fn
        if chat_fn is not None:
            self._chat = chat_fn
        else:
            client = ollama.Client(host=host, timeout=timeout)
            self._chat = client.chat

    def check_health(self) -> dict[str, Any]:
        """Check whether local Ollama is reachable and has the configured model."""
        if self._health_fn is not None:
            return self._health_fn()
        try:
            probe = ollama.Client(host=self.host, timeout=2.0)
            response = probe.list()
            names = _extract_model_names(response)
            model_ready = any(self.model in name for name in names)
            return {
                "ollama_online": True,
                "model_ready": model_ready,
                "model": self.model,
            }
        except Exception:
            return {
                "ollama_online": False,
                "model_ready": False,
                "model": self.model,
            }

    def _call_chat(self, **kwargs: Any) -> Any:
        try:
            return self._chat(**kwargs)
        except (ConnectionError, TimeoutError, OSError, ollama.ResponseError) as exc:
            raise LLMUnavailableError(
                f"Local Ollama server could not respond ({exc}). "
                f"Make sure Ollama is running with '{self.model}'."
            ) from exc
        except Exception as exc:
            # httpx timeout/connect exceptions don't inherit from ConnectionError
            if type(exc).__module__.startswith("httpx"):
                raise LLMUnavailableError(
                    f"Local Ollama connection failed ({exc}). "
                    f"Check that Ollama is running at {self.host}."
                ) from exc
            raise

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> str:
        """Generate a plain text response (used for asking interview questions)."""
        response = self._call_chat(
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
            response = self._call_chat(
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

        raise LLMOutputError(
            f"Model failed to return valid {response_model.__name__} "
            f"after {max_retries + 1} attempts: {last_error}"
        )