from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

FaultMode = Literal[
    "timeout",
    "upstream_5xx",
    "malformed_response",
    "bad_sql",
    "empty_result",
    "database_locked",
]

VALID_FAULT_MODES: set[str] = {
    "timeout",
    "upstream_5xx",
    "malformed_response",
    "bad_sql",
    "empty_result",
    "database_locked",
}


@dataclass
class FaultRule:
    mode: FaultMode
    fail_attempts: int = 1
    target_id: str | None = None


class FaultHarness:
    """
    Deterministic fault injector tracking call counts per (tool_name, target_id, mode)
    so single calls, retries, and benchmark runs behave repeatably.
    """

    def __init__(self) -> None:
        self._call_counts: dict[tuple[str, str, str], int] = {}
        self._rules: dict[tuple[str, str], FaultRule] = {}

    def set_rule(
        self,
        tool_name: str,
        mode: FaultMode,
        fail_attempts: int = 1,
        target_id: str | None = None,
        reset_counter: bool = True,
    ) -> None:
        key = (tool_name, target_id or "*")
        self._rules[key] = FaultRule(
            mode=mode,
            fail_attempts=max(0, fail_attempts),
            target_id=target_id,
        )
        if reset_counter:
            self._call_counts[(tool_name, target_id or "*", mode)] = 0

    def clear_rules(self) -> None:
        self._rules.clear()
        self._call_counts.clear()

    def should_inject(
        self,
        tool_name: str,
        explicit_mode: FaultMode | None = None,
        target_id: str | None = None,
    ) -> FaultMode | None:
        if explicit_mode is not None:
            counter_key = (tool_name, target_id or "*", explicit_mode)
            count = self._call_counts.get(counter_key, 0) + 1
            self._call_counts[counter_key] = count
            rule = self._rules.get((tool_name, target_id or "*")) or self._rules.get((tool_name, "*"))
            limit = rule.fail_attempts if (rule and rule.mode == explicit_mode) else 1
            return explicit_mode if count <= limit else None

        # Match target-specific rule if target_id contains or equals rule.target_id
        matched_rule: FaultRule | None = None
        for (r_tool, r_target), rule in self._rules.items():
            if r_tool != tool_name or r_target == "*":
                continue
            if target_id and (r_target.lower() in target_id.lower() or target_id.lower() in r_target.lower()):
                matched_rule = rule
                break

        if matched_rule is None:
            matched_rule = self._rules.get((tool_name, "*"))

        if matched_rule is not None:
            counter_key = (tool_name, matched_rule.target_id or "*", matched_rule.mode)
            count = self._call_counts.get(counter_key, 0) + 1
            self._call_counts[counter_key] = count
            return matched_rule.mode if count <= matched_rule.fail_attempts else None

        env_fault = (os.getenv("MCP_FAULT_MODE") or "").strip()
        if env_fault in VALID_FAULT_MODES:
            mode: FaultMode = env_fault  # type: ignore[assignment]
            counter_key = (tool_name, target_id or "*", mode)
            count = self._call_counts.get(counter_key, 0) + 1
            self._call_counts[counter_key] = count
            return mode if count <= 1 else None

        return None


default_fault_harness = FaultHarness()
