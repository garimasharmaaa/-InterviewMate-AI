"""PostgreSQL (or SQLite for dev/tests) persistence via SQLAlchemy 2.0.

Two stores, deliberately separate:
  * LangGraph checkpointer  - in-flight agent state, used only to resume a paused interview.
  * These tables            - the read model: history, scores and LLM call logs that the dashboard queries.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine, func,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

JsonType = JSON().with_variant(JSONB(), "postgresql")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    status: Mapped[str] = mapped_column(String(16), default="running")
    candidate_name: Mapped[str] = mapped_column(String(120), default="")
    job_title: Mapped[str] = mapped_column(String(200), default="")
    max_questions: Mapped[int] = mapped_column(Integer, default=8)
    questions_answered: Mapped[int] = mapped_column(Integer, default=0)
    resume_text: Mapped[str] = mapped_column(Text, default="")
    jd_text: Mapped[str] = mapped_column(Text, default="")
    profile: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    requirements: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    plan: Mapped[list | None] = mapped_column(JsonType, nullable=True)
    current_question: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    report: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class TurnRow(Base):
    __tablename__ = "turns"
    __table_args__ = (UniqueConstraint("session_id", "idx", name="uq_turn_session_idx"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    topic: Mapped[str] = mapped_column(String(120))
    mode: Mapped[str] = mapped_column(String(16))
    difficulty: Mapped[int] = mapped_column(Integer)
    question: Mapped[str] = mapped_column(Text)
    expected_concepts: Mapped[list] = mapped_column(JsonType, default=list)
    probe_target: Mapped[str] = mapped_column(String(200), default="")
    answer: Mapped[str] = mapped_column(Text)
    correctness: Mapped[int] = mapped_column(Integer)
    depth: Mapped[int] = mapped_column(Integer)
    clarity: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)
    evidence: Mapped[str] = mapped_column(Text, default="")
    evidence_verified: Mapped[bool] = mapped_column(Boolean, default=True)
    missing_concepts: Mapped[list] = mapped_column(JsonType, default=list)
    follow_up_worthy: Mapped[bool] = mapped_column(Boolean, default=False)
    feedback: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SkillScoreRow(Base):
    __tablename__ = "skill_scores"
    __table_args__ = (UniqueConstraint("session_id", "skill", name="uq_skill_session"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    skill: Mapped[str] = mapped_column(String(120))
    importance: Mapped[str] = mapped_column(String(8))
    claimed: Mapped[bool] = mapped_column(Boolean)
    avg_score: Mapped[float] = mapped_column(Float)
    questions: Mapped[int] = mapped_column(Integer)
    verdict: Mapped[str] = mapped_column(String(16))
    finding: Mapped[str] = mapped_column(String(24))
    missed_concepts: Mapped[list] = mapped_column(JsonType, default=list)


class LLMCallRow(Base):
    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    name: Mapped[str] = mapped_column(String(48))
    model: Mapped[str] = mapped_column(String(80))
    prompt: Mapped[str] = mapped_column(Text)
    output: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


# --------------------------------------------------------------------------- repository


def to_sqlalchemy_url(url: str) -> str:
    """Plain postgresql:// URLs use the psycopg (v3) driver, the same one LangGraph's checkpointer uses."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def to_psycopg_url(url: str) -> str:
    """Strip any SQLAlchemy '+driver' suffix so psycopg / LangGraph accept the URL."""
    import re

    return re.sub(r"^postgres(?:ql)?(?:\+\w+)?://", "postgresql://", url)


def make_engine(url: str):
    url = to_sqlalchemy_url(url)
    if url.startswith("sqlite"):
        kwargs: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url or url in ("sqlite://", "sqlite:///"):
            kwargs["poolclass"] = StaticPool
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=10)


class Repo:
    def __init__(self, url: str):
        self.url = url
        self.engine = make_engine(url)
        self._Session = sessionmaker(self.engine, expire_on_commit=False)
        # graph branches run in threads and SQLite allows one writer; a process-level lock keeps it simple.
        self._write_lock = threading.Lock()

    def init_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def dispose(self) -> None:
        self.engine.dispose()

    # ---- writes
    def create_session(self, sid: str, resume_text: str, jd_text: str, max_questions: int) -> None:
        with self._write_lock, self._Session.begin() as s:
            s.add(SessionRow(id=sid, resume_text=resume_text, jd_text=jd_text, max_questions=max_questions))

    def update_session(self, sid: str, **fields: Any) -> None:
        with self._write_lock, self._Session.begin() as s:
            row = s.get(SessionRow, sid)
            if row is None:
                raise KeyError(sid)
            for k, v in fields.items():
                setattr(row, k, v)

    def sync_turns(self, sid: str, turns: list[dict[str, Any]]) -> None:
        """Insert turns that are not stored yet (idempotent: unique on session_id + idx)."""
        with self._write_lock, self._Session.begin() as s:
            have = set(s.scalars(select(TurnRow.idx).where(TurnRow.session_id == sid)))
            for t in turns:
                if t["idx"] in have:
                    continue
                ev = t["evaluation"]
                s.add(
                    TurnRow(
                        session_id=sid, idx=t["idx"], topic=t["topic"], mode=t["mode"], difficulty=t["difficulty"],
                        question=t["question"], expected_concepts=t["expected_concepts"],
                        probe_target=t.get("probe_target", ""), answer=t["answer"],
                        correctness=ev["correctness"], depth=ev["depth"], clarity=ev["clarity"], score=t["score"],
                        evidence=ev["evidence"], evidence_verified=t.get("evidence_verified", True),
                        missing_concepts=ev["missing_concepts"], follow_up_worthy=ev["follow_up_worthy"],
                        feedback=ev["feedback"],
                    )
                )

    def save_skill_scores(self, sid: str, results: list[dict[str, Any]]) -> None:
        with self._write_lock, self._Session.begin() as s:
            for old in s.scalars(select(SkillScoreRow).where(SkillScoreRow.session_id == sid)):
                s.delete(old)
            s.flush()
            for r in results:
                s.add(
                    SkillScoreRow(
                        session_id=sid, skill=r["skill"], importance=r["importance"], claimed=r["claimed"],
                        avg_score=r["avg_score"], questions=r["questions"], verdict=r["verdict"],
                        finding=r["finding"], missed_concepts=r["missed_concepts"],
                    )
                )

    def log_llm_call(self, rec: dict[str, Any]) -> None:
        with self._write_lock, self._Session.begin() as s:
            s.add(LLMCallRow(**rec))

    # ---- reads (return plain dicts so callers never touch ORM objects)
    @staticmethod
    def _row_dict(row: Any) -> dict[str, Any]:
        return {c.name: getattr(row, c.name) for c in row.__table__.columns}

    def get_session(self, sid: str) -> dict[str, Any] | None:
        with self._Session() as s:
            row = s.get(SessionRow, sid)
            return self._row_dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._Session() as s:
            rows = s.scalars(select(SessionRow).order_by(SessionRow.created_at.desc()).limit(limit))
            return [self._row_dict(r) for r in rows]

    def get_turns(self, sid: str) -> list[dict[str, Any]]:
        with self._Session() as s:
            rows = s.scalars(select(TurnRow).where(TurnRow.session_id == sid).order_by(TurnRow.idx))
            return [self._row_dict(r) for r in rows]

    def get_skill_scores(self, sid: str) -> list[dict[str, Any]]:
        with self._Session() as s:
            rows = s.scalars(select(SkillScoreRow).where(SkillScoreRow.session_id == sid).order_by(SkillScoreRow.id))
            return [self._row_dict(r) for r in rows]

    def llm_stats(self, sid: str) -> dict[str, float]:
        with self._Session() as s:
            n, ms = s.execute(
                select(func.count(LLMCallRow.id), func.coalesce(func.sum(LLMCallRow.latency_ms), 0)).where(
                    LLMCallRow.session_id == sid
                )
            ).one()
            return {"calls": int(n), "seconds": round(float(ms) / 1000, 2)}

    def get_llm_calls(self, sid: str) -> list[dict[str, Any]]:
        with self._Session() as s:
            rows = s.scalars(select(LLMCallRow).where(LLMCallRow.session_id == sid).order_by(LLMCallRow.id))
            return [self._row_dict(r) for r in rows]
