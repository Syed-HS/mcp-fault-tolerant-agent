from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AgentConfig:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    primary_model: str = os.getenv("OLLAMA_PRIMARY_MODEL", "qwen3:4b")
    secondary_model: str = os.getenv("OLLAMA_SECONDARY_MODEL", "llama3.1:8b")
    ollama_timeout_sec: float = float(os.getenv("OLLAMA_TIMEOUT_SEC", "60.0"))
    max_steps_per_task: int = int(os.getenv("AGENT_MAX_STEPS", "8"))
    max_retries_per_call: int = int(os.getenv("AGENT_MAX_RETRIES", "2"))
    retry_backoff_sec: float = float(os.getenv("AGENT_RETRY_BACKOFF_SEC", "0.4"))
    db_path: Path = Path(os.getenv("TRIAGE_DB_PATH", "data/triage.db"))
    notes_dir: Path = Path(os.getenv("NOTES_DIR_PATH", "data/notes"))
    manifest_path: Path = Path(os.getenv("IMAGE_MANIFEST_PATH", "evals/image_batch_manifest.csv"))
    traces_dir: Path = Path(os.getenv("TRACES_DIR_PATH", "logs"))


default_config = AgentConfig()
