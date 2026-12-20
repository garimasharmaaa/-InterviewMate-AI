"""Final report: numbers and gap findings are computed in code; only the prose comes from the LLM."""

from __future__ import annotations

from typing import Any

from . import prompts as P
from .llm import LLM
from .schemas import FinalReport, ReportNarrative, SkillResult, Topic
from .skills import canon

WEIGHT = {"must": 2.0, "nice": 1.0, "extra": 0.5}
PROBE_RESOLVED_AT = 3.0


def verdict_for(score: float) -> str:
    if score >= 4.0:
        return "strong"
    if score >= 3.0:
        return "adequate"
    if score >= 2.0:
        return "weak"
    return "critical"


def finding_for(verdict: str, claimed: bool) -> str:
    if verdict == "strong":
        return "verified_strength" if claimed else "unlisted_strength"
    if verdict == "adequate":
        return "adequate"
    return "overstated_claim" if claimed else "missing_skill"


def _missed_concepts(turns: list[dict[str, Any]]) -> list[str]:
    """Concepts missed on a skill, minus those a later probe resolved (probe answered with score >= 3)."""
    resolved = {
        t["probe_target"]
        for t in turns
        if t.get("probe_target")
        and t["score"] >= PROBE_RESOLVED_AT
        and t["probe_target"] not in t["evaluation"]["missing_concepts"]
    }
    seen: list[str] = []
    for t in turns:
        for c in t["evaluation"]["missing_concepts"]:
            if c not in resolved and c not in seen:
                seen.append(c)
    return seen


def gap_statement(topic: Topic, avg: float, n: int, missed: list[str]) -> str:
    need = {"must": "a must-have", "nice": "a nice-to-have", "extra": "not required by the JD"}[topic.importance]
    resume = f'resume says "{topic.resume_evidence[:90]}"' if topic.claimed and topic.resume_evidence else (
        "resume claims it" if topic.claimed else "not on the resume"
    )
    tail = f"; missed: {', '.join(missed[:4])}" if missed else ""
    return f"JD: {need}. Resume: {resume}. Interview: {avg:.1f}/5 over {n} question{'s' if n != 1 else ''}{tail}."


def compute_skill_results(topics: list[dict[str, Any]], turns: list[dict[str, Any]]) -> list[SkillResult]:
    results: list[SkillResult] = []
    for raw in topics:
        topic = Topic.model_validate(raw)
        ts = [t for t in turns if t["topic"] == topic.skill]
        if not ts:
            continue
        avg = round(sum(t["score"] for t in ts) / len(ts), 2)
        v = verdict_for(avg)
        missed = _missed_concepts(ts)
        results.append(
            SkillResult(
                skill=topic.skill,
                importance=topic.importance,
                claimed=topic.claimed,
                resume_evidence=topic.resume_evidence,
                avg_score=avg,
                questions=len(ts),
                verdict=v,  # type: ignore[arg-type]
                finding=finding_for(v, topic.claimed),  # type: ignore[arg-type]
                missed_concepts=missed,
                gap_statement=gap_statement(topic, avg, len(ts), missed),
            )
        )
    return results


def overall_score(results: list[SkillResult]) -> float:
    if not results:
        return 1.0
    total_w = sum(WEIGHT[r.importance] for r in results)
    return round(sum(r.avg_score * WEIGHT[r.importance] for r in results) / total_w, 2)


def unassessed_requirements(requirements: dict[str, Any], topics: list[dict[str, Any]], turns: list[dict[str, Any]]) -> list[str]:
    asked = {canon(t["topic"]) for t in turns}
    out, seen = [], set()
    for r in requirements.get("requirements", []):
        k = canon(r["skill"])
        if k not in asked and k not in seen:
            seen.add(k)
            out.append(r["skill"])
    return out


def build_report(state: dict[str, Any], llm: LLM) -> FinalReport:
    topics, turns = state["topics"], state["turns"]
    results = compute_skill_results(topics, turns)
    overall = overall_score(results)
    unassessed = unassessed_requirements(state["requirements"], topics, turns)
    res_dicts = [r.model_dump(include={"skill", "importance", "claimed", "avg_score", "verdict", "finding", "missed_concepts"}) for r in results]
    job_title = state["requirements"].get("title", "Role")
    name = state["profile"].get("name", "Candidate")
    narrative = llm.structured(
        ReportNarrative,
        system=P.NARRATIVE_SYSTEM,
        user=P.narrative_user(job_title=job_title, candidate_name=name, overall=overall, results=res_dicts, unassessed=unassessed),
        name="report_narrative",
        session_id=state.get("session_id"),
        context={"results": res_dicts, "overall": overall, "job_title": job_title},
    )
    return FinalReport(
        overall_score=overall,
        overall_pct=round((overall - 1) / 4 * 100),
        questions_asked=len(turns),
        skills=results,
        unassessed=unassessed,
        narrative=narrative,
    )
