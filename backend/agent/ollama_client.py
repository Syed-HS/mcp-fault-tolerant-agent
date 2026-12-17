import httpx
from backend.config import (
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SEC,
)


class OllamaTimeoutError(TimeoutError):
    """Retryable timeout when communicating with Ollama."""


def call_ollama_chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    timeout_sec: float | None = None,
) -> dict:
    target_model = model or OLLAMA_MODEL
    effective_timeout = timeout_sec if timeout_sec is not None else OLLAMA_TIMEOUT_SEC

    payload: dict = {
        "model": target_model,
        "messages": messages,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    if tools:
        payload["tools"] = tools

    try:
        with httpx.Client(timeout=effective_timeout) as client:
            resp = client.post(f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()
    except httpx.TimeoutException as exc:
        raise OllamaTimeoutError(
            f"Ollama request timed out after {effective_timeout:.1f}s for model '{target_model}'"
        ) from exc
