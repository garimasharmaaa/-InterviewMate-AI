"""Pydantic models: LLM structured outputs, graph records, report, and API views.

Design rule: the LLM only fills fields it is good at (extraction, wording, judgement).
Routing fields (topic, difficulty, mode, scores) are set in code so the model cannot steer the flow.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- parsing

Seniority = Literal["junior", "mid", "senior", "unknown"]


class SkillClaim(BaseModel):
    name: str = Field(description="Short skill name, e.g. 'PostgreSQL'")
    evidence: str = Field(
        default="", description="Short verbatim snippet from the resume that supports this skill"
    )
    years: Optional[float] = Field(default=None, description="Years of use if stated")


class CandidateProfile(BaseModel):
    name: str = "Candidate"
    headline: str = ""
    skills: list[SkillClaim] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    experience_highlights: list[str] = Field(default_factory=list)


class JobRequirement(BaseModel):
    skill: str = Field(description="Short canonical skill name, e.g. 'Kubernetes'")
    importance: Literal["must", "nice"] = "must"
    context: str = Field(default="", description="The job-description phrase it came from")


class JobRequirements(BaseModel):
    title: str = "Role"
    seniority: Seniority = "unknown"
    requirements: list[JobRequirement] = Field(default_factory=list)


# --------------------------------------------------------------------------- planning


class Topic(BaseModel):
    skill: str
    key: str  # canonical key, used to match resume vs JD
    category: Literal["verify", "gap", "depth"]
    importance: Literal["must", "nice", "extra"]
    claimed: bool
    resume_evidence: str = ""
    jd_context: str = ""


# --------------------------------------------------------------------------- questions

QuestionMode = Literal["initial", "probe", "stretch"]


class GeneratedQuestion(BaseModel):
    """What the LLM returns."""

    text: str = Field(description="The question, phrased as a spoken interview question")
    expected_concepts: list[str] = Field(
        min_length=2,
        max_length=6,
        description="3-5 short phrases (<=6 words) a strong answer would touch on",
    )


class Question(GeneratedQuestion):
    """What the graph stores: the LLM output plus code-controlled routing fields."""

    topic: str
    mode: QuestionMode = "initial"
    difficulty: int = Field(ge=1, le=5, default=3)
    probe_target: str = ""  # the missing concept this probe aims at


# --------------------------------------------------------------------------- evaluation


class Evaluation(BaseModel):
    """What the evaluator LLM returns."""

    correctness: int = Field(ge=1, le=5, description="1 wrong ... 5 fully correct and precise")
    depth: int = Field(ge=1, le=5, description="1 buzzwords ... 5 trade-offs, failure modes, experience")
    clarity: int = Field(ge=1, le=5, description="1 incoherent ... 5 structured and concise")
    evidence: str = Field(description="Quote copied verbatim from the candidate's answer that justifies the scores")
    missing_concepts: list[str] = Field(
        default_factory=list,
        description="Expected concepts the candidate did not cover (use the exact phrases given)",
    )
    follow_up_worthy: bool = Field(
        description="True if the answer was partly right with specific missing ideas worth probing"
    )
    feedback: str = Field(description="<=2 sentences to the candidate: what was good, one concrete improvement")


def turn_score(ev: Evaluation) -> float:
    """Weighted 1-5 score for a single answer."""
    return round(0.5 * ev.correctness + 0.3 * ev.depth + 0.2 * ev.clarity, 2)


class Turn(BaseModel):
    idx: int
    topic: str
    mode: QuestionMode
    difficulty: int
    question: str
    expected_concepts: list[str]
    probe_target: str = ""
    answer: str
    evaluation: Evaluation
    evidence_verified: bool = True
    score: float


# --------------------------------------------------------------------------- report

Verdict = Literal["strong", "adequate", "weak", "critical"]
Finding = Literal[
    "verified_strength", "unlisted_strength", "adequate", "overstated_claim", "missing_skill"
]


class SkillResult(BaseModel):
    skill: str
    importance: Literal["must", "nice", "extra"]
    claimed: bool
    resume_evidence: str = ""
    avg_score: float
    questions: int
    verdict: Verdict
    finding: Finding
    missed_concepts: list[str] = Field(default_factory=list)
    gap_statement: str


class StudyItem(BaseModel):
    skill: str
    actions: list[str] = Field(description="2-3 concrete things to practice, specific to the missed concepts")


class ReportNarrative(BaseModel):
    """What the narrative LLM returns. Numbers come from code, never from this model."""

    summary: str = Field(description="3-4 sentences, honest and specific")
    strengths: list[str] = Field(default_factory=list, max_length=4)
    priorities: list[str] = Field(default_factory=list, max_length=3)
    study_plan: list[StudyItem] = Field(default_factory=list, max_length=5)


class FinalReport(BaseModel):
    overall_score: float  # 1-5
    overall_pct: int  # 0-100
    questions_asked: int
    skills: list[SkillResult]
    unassessed: list[str] = Field(
        default_factory=list, description="JD requirements that ran out of question budget"
    )
    narrative: ReportNarrative


# --------------------------------------------------------------------------- API views


class StartRequest(BaseModel):
    resume_text: str = Field(min_length=40)
    jd_text: str = Field(min_length=40)
    max_questions: Optional[int] = Field(default=None, ge=2, le=20)


class AnswerRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=8000)


class TurnView(BaseModel):
    idx: int
    topic: str
    mode: QuestionMode
    difficulty: int
    question: str
    answer: str
    correctness: int
    depth: int
    clarity: int
    score: float
    evidence: str
    evidence_verified: bool
    missing_concepts: list[str]
    feedback: str


class QuestionView(BaseModel):
    text: str
    topic: str
    mode: QuestionMode
    difficulty: int
    number: int  # 1-based position in the interview


class SessionView(BaseModel):
    session_id: str
    status: Literal["running", "finished", "error"]
    candidate_name: str = ""
    job_title: str = ""
    max_questions: int
    questions_answered: int
    plan: list[Topic] = Field(default_factory=list)
    current_question: Optional[QuestionView] = None
    turns: list[TurnView] = Field(default_factory=list)
    last_turn: Optional[TurnView] = None
    report: Optional[FinalReport] = None


class SessionSummary(BaseModel):
    session_id: str
    created_at: str
    status: str
    candidate_name: str
    job_title: str
    questions_answered: int
    overall_score: Optional[float] = None
    overall_pct: Optional[int] = None


class Dashboard(BaseModel):
    session_id: str
    status: str
    overall_score: Optional[float]
    overall_pct: Optional[int]
    skills: list[SkillResult]
    turns: list[TurnView]
    unassessed: list[str]
    llm_calls: int
    llm_seconds: float
    history: list[SessionSummary] = Field(default_factory=list)
