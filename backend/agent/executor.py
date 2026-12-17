import time
from backend.agent.ollama_client import OllamaTimeoutError, call_ollama_chat
from backend.config import OLLAMA_FALLBACK_MODEL, OLLAMA_MAX_RETRIES, OLLAMA_TIMEOUT_SEC


def invoke_model_with_recovery(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    recovery_enabled: bool = True,
) -> dict:
    max_attempts = (OLLAMA_MAX_RETRIES + 1) if recovery_enabled else 1
    current_model = model
    current_timeout = OLLAMA_TIMEOUT_SEC
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return call_ollama_chat(
                messages=messages,
                tools=tools,
                model=current_model,
                timeout_sec=current_timeout,
            )
        except OllamaTimeoutError as exc:
            last_exc = exc
            if not recovery_enabled or attempt == max_attempts:
                raise
            current_timeout = min(current_timeout * 1.5, 300.0)
            if attempt >= 2 and OLLAMA_FALLBACK_MODEL:
                current_model = OLLAMA_FALLBACK_MODEL
            time.sleep(min(1.0 * attempt, 3.0))

    raise RuntimeError(f"Model invocation failed: {last_exc}")
