"""Runtime configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:  # optional convenience
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    # Postgres in production (docker-compose). SQLite is only a zero-config dev/test fallback.
    database_url: str = "sqlite:///interviewmate.db"
    llm_provider: str = "anthropic"  # "anthropic" | "fake"
    model: str = "claude-sonnet-5-5"
    anthropic_api_key: str | None = None
    # Evaluator runs at this temperature. If the model rejects it, the client drops it automatically.
    eval_temperature: float = 0.0
    # Interview shape. Fixed length keeps reports comparable across sessions.
    max_questions: int = 8
    max_followups: int = 2  # per topic
    strong_threshold: float = 4.0  # turn score at/above which we "stretch" instead of moving on
    max_input_chars: int = 30_000

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql", "postgres"))

    @property
    def demo_mode(self) -> bool:
        return self.llm_provider == "fake"

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            database_url=os.getenv("DATABASE_URL", d.database_url),
            llm_provider=os.getenv("LLM_PROVIDER", d.llm_provider).lower(),
            model=os.getenv("INTERVIEWMATE_MODEL", d.model),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            eval_temperature=float(os.getenv("EVAL_TEMPERATURE", d.eval_temperature)),
            max_questions=int(os.getenv("MAX_QUESTIONS", d.max_questions)),
            max_followups=int(os.getenv("MAX_FOLLOWUPS", d.max_followups)),
            strong_threshold=float(os.getenv("STRONG_THRESHOLD", d.strong_threshold)),
            max_input_chars=int(os.getenv("MAX_INPUT_CHARS", d.max_input_chars)),
        )
