"""The interview agent as a LangGraph state graph.

    START -> parse_resume --\
                             >-> plan_interview -> generate_question -> await_answer(interrupt)
    START -> parse_jd ------/                              ^                    |
                                                           |                    v
                       mark_probe / mark_stretch / mark_next_topic <-(router)- evaluate_answer
                                                                                |
                                                                             (finish)
                                                                                v
                                                                          final_report -> END

State is plain JSON-able dicts so any LangGraph checkpointer (memory, Postgres) can persist it.
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import prompts as P
from .config import Settings
from .llm import LLM
from .report import build_report
from .schemas import (
    CandidateProfile,
    Evaluation,
    GeneratedQuestion,
    JobRequirements,
    Question,
    Topic,
    Turn,
    turn_score,
)
from .skills import plan_topics, topic_budget

Action = Literal["probe", "stretch", "next_topic", "finish"]


class InterviewState(TypedDict, total=False):
    session_id: str
    resume_text: str
    jd_text: str
    max_questions: int
    max_followups: int
    profile: dict
    requirements: dict
    topics: list[dict]
    core_count: int
    topic_idx: int
    followups_used: int
    mode: str  # initial | probe | stretch
    probe_target: str
    current_question: dict | None
    answer: str | None
    turns: list[dict]
    status: str  # running | finished
    report: dict | None


class NoTopicsError(ValueError):
    """Neither the job description nor the resume contained anything to interview on."""


# --------------------------------------------------------------------------- pure helpers (unit-tested)

_NON_ANSWER = re.compile(
    r"^\W*(i\s*(do\s*not|don'?t)\s*know|idk|no\s*idea|not\s*sure|pass|skip|n/?a|no|nothing|dunno|\?+)\W*$", re.I
)


def is_non_answer(text: str) -> bool:
    t = (text or "").strip()
    return len(t) < 3 or not re.search(r"[A-Za-z0-9]", t) or bool(_NON_ANSWER.match(t))


def _squash(s: str) -> str:
    s = s.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip(" \"'")


def evidence_is_verbatim(evidence: str, answer: str) -> bool:
    """The evaluator must quote the candidate. '...' may elide text between quoted fragments."""
    pieces = [p for p in re.split(r"\.\.\.|\u2026", evidence) if len(_squash(p)) >= 3]
    a = _squash(answer)
    return bool(pieces) and all(_squash(p) in a for p in pieces)


def next_difficulty(state: InterviewState, mode: str) -> int:
    turns = state.get("turns", [])
    if mode == "probe" and turns:
        return turns[-1]["difficulty"]
    if mode == "stretch" and turns:
        return min(5, turns[-1]["difficulty"] + 1)
    base = {"junior": 2, "mid": 3, "senior": 4}.get(state["requirements"].get("seniority", "unknown"), 3)
    recent = [t["score"] for t in turns[-2:]]
    if recent:
        avg = sum(recent) / len(recent)
        base += 1 if avg >= 4.0 else -1 if avg <= 2.5 else 0
    return max(1, min(5, base))


def decide_next(state: InterviewState, strong_threshold: float = 4.0) -> Action:
    """Router. Follow up on partial answers, stretch strong ones, move on from no-attempts, never overrun the budget.

    A follow-up is only allowed while `remaining > core_left`, i.e. it never starves a core topic that has not
    been asked yet.
    """
    turns = state["turns"]
    remaining = state["max_questions"] - len(turns)
    if remaining <= 0:
        return "finish"
    topics_left = len(state["topics"]) - (state["topic_idx"] + 1)
    # only the "core" topics are protected from starvation; the rest of the queue is reserve that
    # is used when answers are short or non-answers leave budget unspent, so length stays fixed.
    core_left = max(0, state.get("core_count", len(state["topics"])) - (state["topic_idx"] + 1))
    last = turns[-1]
    ev = last["evaluation"]
    can_follow = state["followups_used"] < state["max_followups"] and remaining > core_left

    if can_follow:
        if ev["follow_up_worthy"] and ev["missing_concepts"]:
            return "probe"
        if last["score"] >= strong_threshold and last["difficulty"] < 5:
            return "stretch"
    if topics_left > 0:
        return "next_topic"
    # no untouched topics left; spend remaining budget on the current one if the answer invites it
    if state["followups_used"] < state["max_followups"]:
        if ev["follow_up_worthy"] and ev["missing_concepts"]:
            return "probe"
        if last["score"] >= strong_threshold and last["difficulty"] < 5:
            return "stretch"
    return "finish"


# --------------------------------------------------------------------------- graph factory


def build_graph(llm: LLM, settings: Settings, checkpointer: BaseCheckpointSaver | None):
    def sid(state: InterviewState) -> str | None:
        return state.get("session_id")

    # ---- parsing (two nodes run in parallel)
    def parse_resume(state: InterviewState) -> dict[str, Any]:
        text = state["resume_text"][: settings.max_input_chars]
        profile = llm.structured(
            CandidateProfile, system=P.PARSE_RESUME_SYSTEM, user=P.resume_user(text),
            name="parse_resume", session_id=sid(state), context={"resume_text": text},
        )
        return {"profile": profile.model_dump()}

    def parse_jd(state: InterviewState) -> dict[str, Any]:
        text = state["jd_text"][: settings.max_input_chars]
        reqs = llm.structured(
            JobRequirements, system=P.PARSE_JD_SYSTEM, user=P.jd_user(text),
            name="parse_jd", session_id=sid(state), context={"jd_text": text},
        )
        return {"requirements": reqs.model_dump()}

    # ---- planning
    def plan_interview(state: InterviewState) -> dict[str, Any]:
        profile = CandidateProfile.model_validate(state["profile"])
        reqs = JobRequirements.model_validate(state["requirements"])
        # queue up to max_questions topics: the first `core_count` are guaranteed a question, the rest is reserve
        topics = plan_topics(profile, reqs, state["max_questions"])
        if not topics:
            raise NoTopicsError(
                "Couldn't find any skills to interview on. Check that the resume and job description "
                "contain readable text that names technologies or skills."
            )
        return {
            "topics": [t.model_dump() for t in topics],
            "core_count": min(topic_budget(state["max_questions"]), len(topics)),
            "topic_idx": 0,
            "followups_used": 0,
            "mode": "initial",
            "probe_target": "",
            "turns": [],
            "status": "running",
            "report": None,
        }

    # ---- ask
    def generate_question(state: InterviewState) -> dict[str, Any]:
        topic = state["topics"][state["topic_idx"]]
        mode = state["mode"]
        difficulty = next_difficulty(state, mode)
        history = state["turns"]
        user = P.question_user(
            topic=topic, mode=mode, difficulty=difficulty, history=history,
            probe_target=state.get("probe_target", ""),
            job_title=state["requirements"].get("title", "Role"),
            candidate_name=state["profile"].get("name", "Candidate"),
        )
        ctx = {"topic": topic, "mode": mode, "difficulty": difficulty, "history": history,
               "probe_target": state.get("probe_target", "")}
        asked = {re.sub(r"\W+", " ", t["question"].lower()).strip() for t in history}
        gen = None
        for attempt in range(2):
            gen = llm.structured(
                GeneratedQuestion, system=P.QUESTION_SYSTEM,
                user=user if attempt == 0 else user + "\n\nYour previous question repeated an earlier one. Ask something different.",
                name="generate_question", session_id=sid(state), context=ctx,
            )
            if re.sub(r"\W+", " ", gen.text.lower()).strip() not in asked:
                break
        assert gen is not None
        q = Question(
            text=gen.text, expected_concepts=gen.expected_concepts,
            topic=topic["skill"], mode=mode, difficulty=difficulty,  # type: ignore[arg-type]
            probe_target=state.get("probe_target", "") if mode == "probe" else "",
        )
        return {"current_question": q.model_dump(), "answer": None}

    def await_answer(state: InterviewState) -> dict[str, Any]:
        # Pauses the graph. The caller resumes with Command(resume=<answer text>). Nothing above this line
        # in the node may have side effects, because the node re-runs from the top on resume.
        answer = interrupt(
            {"question": state["current_question"], "number": len(state["turns"]) + 1,
             "of": state["max_questions"]}
        )
        return {"answer": str(answer)}

    # ---- grade
    def evaluate_answer(state: InterviewState) -> dict[str, Any]:
        q = Question.model_validate(state["current_question"])
        answer = state["answer"] or ""
        verified = True
        if is_non_answer(answer):
            ev = Evaluation(
                correctness=1, depth=1, clarity=1, evidence=answer.strip()[:200] or "(no answer)",
                missing_concepts=q.expected_concepts[:3], follow_up_worthy=False,
                feedback="No real attempt on this one. Even a partial answer or stating your assumptions gives an interviewer something to work with.",
            )
        else:
            user = P.eval_user(question=q.text, expected=q.expected_concepts, answer=answer,
                               topic=q.topic, difficulty=q.difficulty)
            ctx = {"question": q.text, "expected_concepts": q.expected_concepts, "answer": answer}
            ev = llm.structured(Evaluation, system=P.EVAL_SYSTEM, user=user, name="evaluate_answer",
                                session_id=sid(state), context=ctx, temperature=settings.eval_temperature)
            verified = evidence_is_verbatim(ev.evidence, answer)
            if not verified:
                ev = llm.structured(Evaluation, system=P.EVAL_SYSTEM, user=user + P.EVIDENCE_REMINDER,
                                    name="evaluate_answer", session_id=sid(state), context=ctx,
                                    temperature=settings.eval_temperature)
                verified = evidence_is_verbatim(ev.evidence, answer)
            if ev.follow_up_worthy and not ev.missing_concepts:
                ev = ev.model_copy(update={"follow_up_worthy": False})
        turns = list(state["turns"])
        turns.append(
            Turn(
                idx=len(turns), topic=q.topic, mode=q.mode, difficulty=q.difficulty, question=q.text,
                expected_concepts=q.expected_concepts, probe_target=q.probe_target, answer=answer,
                evaluation=ev, evidence_verified=verified, score=turn_score(ev),
            ).model_dump()
        )
        return {"turns": turns}

    # ---- routing nodes: each one only mutates routing state
    def mark_probe(state: InterviewState) -> dict[str, Any]:
        missing = state["turns"][-1]["evaluation"]["missing_concepts"]
        return {"mode": "probe", "probe_target": missing[0], "followups_used": state["followups_used"] + 1}

    def mark_stretch(state: InterviewState) -> dict[str, Any]:
        return {"mode": "stretch", "probe_target": "", "followups_used": state["followups_used"] + 1}

    def mark_next_topic(state: InterviewState) -> dict[str, Any]:
        return {"mode": "initial", "probe_target": "", "followups_used": 0, "topic_idx": state["topic_idx"] + 1}

    def router(state: InterviewState) -> Action:
        return decide_next(state, settings.strong_threshold)

    # ---- finish
    def final_report(state: InterviewState) -> dict[str, Any]:
        report = build_report(dict(state), llm)
        return {"report": report.model_dump(), "status": "finished", "current_question": None}

    g = StateGraph(InterviewState)
    g.add_node("parse_resume", parse_resume)
    g.add_node("parse_jd", parse_jd)
    g.add_node("plan_interview", plan_interview)
    g.add_node("generate_question", generate_question)
    g.add_node("await_answer", await_answer)
    g.add_node("evaluate_answer", evaluate_answer)
    g.add_node("mark_probe", mark_probe)
    g.add_node("mark_stretch", mark_stretch)
    g.add_node("mark_next_topic", mark_next_topic)
    g.add_node("final_report", final_report)

    g.add_edge(START, "parse_resume")
    g.add_edge(START, "parse_jd")
    g.add_edge(["parse_resume", "parse_jd"], "plan_interview")
    g.add_edge("plan_interview", "generate_question")
    g.add_edge("generate_question", "await_answer")
    g.add_edge("await_answer", "evaluate_answer")
    g.add_conditional_edges(
        "evaluate_answer", router,
        {"probe": "mark_probe", "stretch": "mark_stretch", "next_topic": "mark_next_topic", "finish": "final_report"},
    )
    for n in ("mark_probe", "mark_stretch", "mark_next_topic"):
        g.add_edge(n, "generate_question")
    g.add_edge("final_report", END)
    return g.compile(checkpointer=checkpointer)


MERMAID = """flowchart TD
    R[Resume] --> PR[parse_resume]
    J[Job description] --> PJ[parse_jd]
    PR --> PL[plan_interview<br/>JD vs resume diff]
    PJ --> PL
    PL --> GQ[generate_question]
    GQ --> AA[await_answer<br/>interrupt]
    AA --> EV[evaluate_answer]
    EV --> RT{router}
    RT -->|partial answer| MP[mark_probe] --> GQ
    RT -->|strong answer| MS[mark_stretch] --> GQ
    RT -->|move on| MN[mark_next_topic] --> GQ
    RT -->|budget used| FR[final_report]
"""
