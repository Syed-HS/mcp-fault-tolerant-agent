from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_FALLBACK_MODEL: str = os.getenv("OLLAMA_FALLBACK_MODEL", "qwen3:4b")
OLLAMA_TIMEOUT_SEC: float = float(os.getenv("OLLAMA_TIMEOUT_SEC", "180.0"))
OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
OLLAMA_MAX_RETRIES: int = int(os.getenv("OLLAMA_MAX_RETRIES", "2"))


@dataclass
class AgentConfig:
    ollama_base_url: str = field(default_factory=lambda: OLLAMA_BASE_URL)
    ollama_model: str = field(default_factory=lambda: OLLAMA_MODEL)
    ollama_fallback_model: str = field(default_factory=lambda: OLLAMA_FALLBACK_MODEL)
    ollama_timeout_sec: float = field(default_factory=lambda: OLLAMA_TIMEOUT_SEC)
    ollama_keep_alive: str = field(default_factory=lambda: OLLAMA_KEEP_ALIVE)
    ollama_max_retries: int = field(default_factory=lambda: OLLAMA_MAX_RETRIES)
    db_path: Path = field(default_factory=lambda: Path(os.getenv("TRIAGE_DB_PATH", "data/triage.db")))
    notes_dir: Path = field(default_factory=lambda: Path(os.getenv("NOTES_DIR", "data/notes")))
    images_batch_dir: Path = field(default_factory=lambda: Path(os.getenv("IMAGES_BATCH_DIR", "data/images_batch")))
    logs_dir: Path = field(default_factory=lambda: Path(os.getenv("LOGS_DIR", "logs")))
    traces_dir: Path = field(default_factory=lambda: Path(os.getenv("TRACES_DIR", os.getenv("LOGS_DIR", "logs"))))

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        self.notes_dir = Path(self.notes_dir)
        self.images_batch_dir = Path(self.images_batch_dir)
        self.logs_dir = Path(self.logs_dir)
        self.traces_dir = Path(self.traces_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name: str):
        return os.getenv(name.upper(), None)


default_config = AgentConfig()
