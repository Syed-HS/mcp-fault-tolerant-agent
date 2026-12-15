from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ToolErrorPayload(BaseModel):
    ok: Literal[False] = False
    error_code: Literal[
        "missing_file",
        "timeout",
        "upstream_5xx",
        "client_4xx",
        "malformed_response",
        "bad_sql",
        "forbidden_operation",
        "approval_required",
        "invalid_argument",
        "empty_result",
        "internal_error",
    ]
    retryable: bool
    repair_hint: str
    details: dict[str, Any] = Field(default_factory=dict)


# --- Retinal Triage Schemas ---
class TriageImageInput(BaseModel):
    image_path: str
    timeout_sec: float = Field(default=10.0, gt=0.1, le=120.0)
    fault_mode: Literal["timeout", "upstream_5xx", "malformed_response"] | None = None


class TriageImageOutput(BaseModel):
    ok: Literal[True] = True
    image_id: str
    triage_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)


class BatchEvalInput(BaseModel):
    manifest_path: str
    max_retries: int = Field(default=2, ge=0, le=5)
    fault_mode: Literal["timeout", "upstream_5xx", "malformed_response"] | None = None


class BatchEvalOutput(BaseModel):
    ok: Literal[True] = True
    run_id: str
    total_images: int
    succeeded: int
    recovered: int
    failed: int
    label_agreement: float | None = None
    log_path: str


# --- Guarded SQLite Schemas ---
class SqliteReadInput(BaseModel):
    sql: str = Field(min_length=1)
    params: list[Any] | None = None
    max_rows: int = Field(default=100, ge=1, le=500)


class SqliteReadOutput(BaseModel):
    ok: Literal[True] = True
    columns: list[str]
    rows: list[list[Any]]
    row_count: int


class UpsertTriageInput(BaseModel):
    scan_id: str = Field(min_length=1)
    patient_id: str = Field(min_length=1)
    triage_label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    status: str = Field(min_length=1)
    model_version: str = Field(default="triage-v1")
    approved: bool = False


class UpsertTriageOutput(BaseModel):
    ok: Literal[True] = True
    scan_id: str
    updated: bool
    requires_approval: bool


class EnqueueReviewInput(BaseModel):
    scan_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    priority: Literal["low", "medium", "high"]
    approved: bool = False


class EnqueueReviewOutput(BaseModel):
    ok: Literal[True] = True
    queue_id: int | None = None
    status: str
    requires_approval: bool


# --- Hybrid Notes Search Schemas ---
class NotesSearchInput(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    tag_filter: str | None = None


class NoteCitationMatch(BaseModel):
    file_path: str
    section_heading: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    score: float
    snippet: str


class NotesSearchOutput(BaseModel):
    ok: Literal[True] = True
    matches: list[NoteCitationMatch]
