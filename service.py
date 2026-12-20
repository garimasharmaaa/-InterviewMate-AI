"""Application service: runs the graph, persists results, builds the views the API/UI/CLI consume."""

from __future__ import annotations

import threading
import uuid
from collections import defaultdict
from typing import Any, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from .config import Settings
from .db import Repo, to_psycopg_url
from .graph import NoTopicsError, build_graph
from .llm import LLM, LoggedLLM, build_llm
from .parsing import InputError
from .report import compute_skill_results, overall_score, unassessed_requirements
from .schemas import (
    Dashboard, FinalReport, QuestionView, SessionSummary, SessionView, SkillResult, Topic, TurnView,
)


class NotFound(LookupError):
    pass


class Conflict(RuntimeError):
    pass


def _pct(score: float | None) -> int | None:
    return None if score is None else round((score - 1) / 4 * 100)


def _turn_view(t: dict[str, Any]) -> TurnView:
    """Accepts either a DB row dict (flat) or a graph turn dict (nested evaluation)."""
    ev = t.get("evaluation")
    return TurnView(
        idx=t["idx"], topic=t["topic"], mode=t["mode"], difficulty=t["difficulty"], question=t["question"],
        answer=t["answer"], score=t["score"], evidence_verified=t.get("evidence_verified", True),
        correctness=ev["correctness"] if ev else t["correctness"],
        depth=ev["depth"] if ev else t["depth"],
        clarity=ev["clarity"] if ev else t["clarity"],
        evidence=ev["evidence"] if ev else t["evidence"],
        missing_concepts=ev["missing_concepts"] if ev else t["missing_concepts"],
        feedback=ev["feedback"] if ev else t["feedback"],
    )


def _as_graph_turn(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "evaluation": {"missing_concepts": row["missing_concepts"]}}


class InterviewService:
    def __init__(self, settings: Settings, llm: LLM, repo: Repo, checkpointer: BaseCheckpointSaver | None,
                 closer: Callable[[], None] | None = None):
        self.settings = settings
        self.repo = repo
        self.llm = llm
        self.checkpointer = checkpointer
        self.graph = build_graph(llm, settings, checkpointer)
        self._closer = closer
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_settings(cls, settings: Settings, llm: LLM | None = None) -> "InterviewService":
        repo = Repo(settings.database_url)
        repo.init_schema()
        if llm is None:
            llm = build_llm(settings, sink=repo.log_llm_call)
        closer: Callable[[], None] | None = None
        if settings.is_postgres:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                conninfo=to_psycopg_url(settings.database_url), max_size=10, open=True,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
            saver = PostgresSaver(pool)  # type: ignore[arg-type]
            saver.setup()
            checkpointer: BaseCheckpointSaver = saver
            closer = pool.close
        else:
            checkpointer = MemorySaver()  # dev/test only: in-flight sessions don't survive a restart
        return cls(settings, llm, repo, checkpointer, closer)

    def close(self) -> None:
        if self._closer:
            self._closer()
        self.repo.dispose()

    @property
    def checkpointer_kind(self) -> str:
        return type(self.checkpointer).__name__

    def _lock(self, sid: str) -> threading.Lock:
        with self._guard:
            return self._locks[sid]

    @staticmethod
    def _cfg(sid: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": sid}}

    # ------------------------------------------------------------------ commands
    def start(self, resume_text: str, jd_text: str, max_questions: int | None = None) -> SessionView:
        resume_text, jd_text = resume_text.strip(), jd_text.strip()
        if not resume_text or not jd_text:
            raise InputError("Both the resume and the job description are required.")
        mq = max_questions or self.settings.max_questions
        sid = uuid.uuid4().hex
        self.repo.create_session(sid, resume_text, jd_text, mq)
        cfg = self._cfg(sid)
        try:
            self.graph.invoke(
                {"session_id": sid, "resume_text": resume_text, "jd_text": jd_text, "max_questions": mq,
                 "max_followups": self.settings.max_followups},
                cfg,
            )
        except NoTopicsError as e:
            self.repo.update_session(sid, status="error", error=str(e))
            raise InputError(str(e)) from e
        except Exception as e:
            self.repo.update_session(sid, status="error", error=f"{type(e).__name__}: {e}")
            raise
        self._persist(sid)
        return self.view(sid)

    def answer(self, sid: str, text: str) -> SessionView:
        text = text.strip()
        row = self.repo.get_session(sid)
        if row is None:
            raise NotFound(sid)
        if row["status"] == "finished":
            raise Conflict("This interview is already finished.")
        if row["status"] == "error":
            raise Conflict("This session failed during setup and cannot continue. Start a new one.")
        with self._lock(sid):
            cfg = self._cfg(sid)
            snap = self.graph.get_state(cfg)
            if not snap.values or not snap.next:
                raise Conflict(
                    "This session's in-flight state is gone (the server restarted without a persistent "
                    "checkpointer). Start a new interview."
                )
            pending = snap.next[0]
            if pending == "await_answer":
                self.graph.invoke(Command(resume=text), cfg)
            elif pending == "evaluate_answer":
                # a previous attempt failed after the answer was recorded: retry grading (answer may be edited)
                if snap.values.get("answer") != text:
                    self.graph.update_state(cfg, {"answer": text})
                self.graph.invoke(None, cfg)
            else:
                # failed after grading (e.g. while writing the next question): just finish that step
                self.graph.invoke(None, cfg)
            self._persist(sid)
        return self.view(sid)

    # ------------------------------------------------------------------ persistence of the read model
    def _persist(self, sid: str) -> None:
        values = self.graph.get_state(self._cfg(sid)).values
        turns = values.get("turns", [])
        status = values.get("status", "running")
        fields: dict[str, Any] = {
            "status": status,
            "questions_answered": len(turns),
            "current_question": values.get("current_question"),
            "plan": values.get("topics"),
            "profile": values.get("profile"),
            "requirements": values.get("requirements"),
            "candidate_name": (values.get("profile") or {}).get("name", "")[:120],
            "job_title": (values.get("requirements") or {}).get("title", "")[:200],
        }
        report = values.get("report")
        if status == "finished" and report:
            fields["report"] = report
            fields["overall_score"] = report["overall_score"]
        self.repo.sync_turns(sid, turns)
        self.repo.update_session(sid, **fields)
        if status == "finished" and report:
            self.repo.save_skill_scores(sid, report["skills"])

    # ------------------------------------------------------------------ queries
    def view(self, sid: str) -> SessionView:
        row = self.repo.get_session(sid)
        if row is None:
            raise NotFound(sid)
        turns = [_turn_view(t) for t in self.repo.get_turns(sid)]
        cq = row["current_question"]
        question = (
            QuestionView(text=cq["text"], topic=cq["topic"], mode=cq["mode"], difficulty=cq["difficulty"],
                         number=row["questions_answered"] + 1)
            if cq and row["status"] == "running" else None
        )
        return SessionView(
            session_id=sid, status=row["status"], candidate_name=row["candidate_name"], job_title=row["job_title"],
            max_questions=row["max_questions"], questions_answered=row["questions_answered"],
            plan=[Topic.model_validate(t) for t in (row["plan"] or [])], current_question=question, turns=turns,
            last_turn=turns[-1] if turns else None,
            report=FinalReport.model_validate(row["report"]) if row["report"] else None,
        )

    def list_sessions(self, limit: int = 50) -> list[SessionSummary]:
        return [self._summary(r) for r in self.repo.list_sessions(limit)]

    @staticmethod
    def _summary(r: dict[str, Any]) -> SessionSummary:
        return SessionSummary(
            session_id=r["id"], created_at=r["created_at"].isoformat() if r["created_at"] else "", status=r["status"],
            candidate_name=r["candidate_name"], job_title=r["job_title"], questions_answered=r["questions_answered"],
            overall_score=r["overall_score"], overall_pct=_pct(r["overall_score"]),
        )

    def dashboard(self, sid: str) -> Dashboard:
        row = self.repo.get_session(sid)
        if row is None:
            raise NotFound(sid)
        turn_rows = self.repo.get_turns(sid)
        if row["report"]:
            report = FinalReport.model_validate(row["report"])
            skills, overall, unassessed = report.skills, report.overall_score, report.unassessed
        else:  # provisional numbers while the interview is still running
            skills = compute_skill_results(row["plan"] or [], [_as_graph_turn(t) for t in turn_rows])
            overall = overall_score(skills) if skills else None
            unassessed = unassessed_requirements(row["requirements"] or {}, row["plan"] or [], turn_rows)
        stats = self.repo.llm_stats(sid)
        return Dashboard(
            session_id=sid, status=row["status"], overall_score=overall, overall_pct=_pct(overall),
            skills=list(skills), turns=[_turn_view(t) for t in turn_rows], unassessed=unassessed,
            llm_calls=int(stats["calls"]), llm_seconds=stats["seconds"],
            history=[s for s in self.list_sessions(30) if s.overall_score is not None][::-1],
        )

    def report(self, sid: str) -> FinalReport | None:
        row = self.repo.get_session(sid)
        if row is None:
            raise NotFound(sid)
        return FinalReport.model_validate(row["report"]) if row["report"] else None


__all__ = ["InterviewService", "NotFound", "Conflict", "SkillResult", "LoggedLLM"]
