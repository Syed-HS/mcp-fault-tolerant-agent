from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from backend.config import AgentConfig, default_config


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class OllamaChatResponse:
    ok: bool
    model: str
    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    latency_ms: float = 0.0
    error_code: str | None = None
    error_detail: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class OllamaClient:
    """Client for interacting with a local or EC2-hosted Ollama instance with tool calling."""

    def __init__(self, config: AgentConfig = default_config) -> None:
        self.config = config
        self.base_url = config.ollama_base_url
        self.timeout_sec = config.ollama_timeout_sec

    def list_models(self) -> tuple[bool, list[str], str | None]:
        try:
            with httpx.Client(timeout=min(self.timeout_sec, 10.0)) as client:
                resp = client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            models = [
                m.get("name", "")
                for m in data.get("models", [])
                if isinstance(m, dict) and m.get("name")
            ]
            return True, models, None
        except httpx.TimeoutException as exc:
            return False, [], f"Ollama /api/tags timed out: {exc}"
        except httpx.RequestError as exc:
            return False, [], f"Could not connect to Ollama at {self.base_url}: {exc}"
        except Exception as exc:
            return False, [], f"Failed parsing /api/tags response: {exc}"

    def is_model_available(self, model_name: str) -> tuple[bool, list[str], str | None]:
        ok, models, err = self.list_models()
        if not ok:
            return False, models, err
        target = model_name.strip().lower()
        found = any(
            m.lower() == target or m.lower().split(":")[0] == target.split(":")[0]
            for m in models
        )
        return found, models, None

    @staticmethod
    def _parse_tool_calls(raw_calls: Any) -> list[ToolCallRequest]:
        if not isinstance(raw_calls, list):
            return []
        parsed: list[ToolCallRequest] = []
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = str(fn.get("name") or "").strip()
            if not name:
                continue

            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(args_dict, dict):
                        args_dict = {"_raw_non_dict": args_dict}
                except json.JSONDecodeError:
                    args_dict = {"_raw_arguments_json_error": raw_args}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}

            call_id = str(item.get("id") or f"call_{idx + 1}_{uuid.uuid4().hex[:6]}")
            parsed.append(ToolCallRequest(id=call_id, name=name, arguments=args_dict))
        return parsed

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> OllamaChatResponse:
        chosen_model = (model or self.config.primary_model).strip()
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            if resp.status_code >= 500:
                return OllamaChatResponse(
                    ok=False,
                    model=chosen_model,
                    content="",
                    latency_ms=latency_ms,
                    error_code="upstream_5xx",
                    error_detail=f"Ollama HTTP {resp.status_code}: {resp.text[:250]}",
                )
            if resp.status_code >= 400:
                return OllamaChatResponse(
                    ok=False,
                    model=chosen_model,
                    content="",
                    latency_ms=latency_ms,
                    error_code="client_4xx",
                    error_detail=f"Ollama HTTP {resp.status_code}: {resp.text[:250]}",
                )

            data = resp.json()
            msg = data.get("message")
            if not isinstance(msg, dict):
                return OllamaChatResponse(
                    ok=False,
                    model=chosen_model,
                    content="",
                    latency_ms=latency_ms,
                    error_code="malformed_response",
                    error_detail="Missing 'message' object in Ollama /api/chat response",
                    raw=data if isinstance(data, dict) else {},
                )

            content = str(msg.get("content") or "")
            tool_calls = self._parse_tool_calls(msg.get("tool_calls"))

            return OllamaChatResponse(
                ok=True,
                model=chosen_model,
                content=content,
                tool_calls=tool_calls,
                latency_ms=latency_ms,
                raw=data,
            )
        except httpx.TimeoutException as exc:
            return OllamaChatResponse(
                ok=False,
                model=chosen_model,
                content="",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                error_code="timeout",
                error_detail=f"Ollama request timed out after {self.timeout_sec}s: {exc}",
            )
        except httpx.RequestError as exc:
            return OllamaChatResponse(
                ok=False,
                model=chosen_model,
                content="",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                error_code="network_error",
                error_detail=f"Ollama connection error: {exc}",
            )
        except ValueError as exc:
            return OllamaChatResponse(
                ok=False,
                model=chosen_model,
                content="",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                error_code="malformed_response",
                error_detail=f"Invalid JSON from Ollama: {exc}",
            )
