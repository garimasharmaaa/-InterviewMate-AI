"""Skill normalisation and the interview planner (the JD-vs-resume three-way diff).

`canon()` makes "Postgres", "PostgreSQL" and "postgresql" the same key so the planner can
compare what the JD asks for against what the resume claims, regardless of how the LLM spelled it.
"""

from __future__ import annotations

import math
import re

from .schemas import CandidateProfile, JobRequirements, Topic

# canonical key -> aliases (all lowercase). Ambiguous words ("go", "rest", "py") are deliberately absent.
SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "sql": ["sql"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "fastapi": ["fastapi", "fast api"],
    "flask": ["flask"],
    "django": ["django"],
    "rest apis": ["rest api", "rest apis", "restful", "restful api", "restful apis"],
    "langgraph": ["langgraph"],
    "langchain": ["langchain"],
    "llm": ["llm", "llms", "large language model", "large language models"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "prompt engineering": ["prompt engineering"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "mlops": ["mlops"],
    "statistics": ["statistics", "statistical analysis"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "git": ["git"],
    "ci/cd": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "linux": ["linux"],
    "system design": ["system design"],
    "data structures and algorithms": ["data structures", "algorithms", "dsa"],
    "apache spark": ["spark", "pyspark", "apache spark"],
    "airflow": ["airflow", "apache airflow"],
    "kafka": ["kafka", "apache kafka"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines"],
    "data warehousing": ["data warehouse", "data warehousing"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "streamlit": ["streamlit"],
    "pydantic": ["pydantic"],
    "sqlalchemy": ["sqlalchemy"],
    "javascript": ["javascript"],
    "typescript": ["typescript"],
    "react": ["react", "reactjs", "react.js"],
    "node.js": ["node.js", "nodejs"],
    "java": ["java"],
    "c++": ["c++"],
    "figma": ["figma"],
    "photoshop": ["photoshop"],
    "illustrator": ["illustrator"],
}

DISPLAY: dict[str, str] = {
    "sql": "SQL", "postgresql": "PostgreSQL", "mysql": "MySQL", "mongodb": "MongoDB",
    "fastapi": "FastAPI", "rest apis": "REST APIs", "langgraph": "LangGraph", "llm": "LLMs",
    "rag": "RAG", "nlp": "NLP", "mlops": "MLOps", "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn", "aws": "AWS", "gcp": "GCP", "ci/cd": "CI/CD", "etl": "ETL",
    "power bi": "Power BI", "javascript": "JavaScript", "typescript": "TypeScript",
    "node.js": "Node.js", "c++": "C++", "apache spark": "Apache Spark", "sqlalchemy": "SQLAlchemy",
    "pydantic": "Pydantic", "streamlit": "Streamlit", "langchain": "LangChain", "numpy": "NumPy",
    "kubernetes": "Kubernetes", "docker": "Docker", "git": "Git", "linux": "Linux",
    "data structures and algorithms": "Data Structures & Algorithms",
}

_ALIAS_TO_KEY: dict[str, str] = {a: k for k, aliases in SKILLS.items() for a in aliases}
_ALIAS_TO_KEY.update({k: k for k in SKILLS})


def canon(name: str) -> str:
    """Canonical comparison key for a skill name."""
    s = re.sub(r"\s+", " ", name.strip().lower())
    if s in _ALIAS_TO_KEY:
        return _ALIAS_TO_KEY[s]
    s2 = re.sub(r"[^a-z0-9+#./ -]", "", s).strip()
    return _ALIAS_TO_KEY.get(s2, s2)


def display(key: str) -> str:
    return DISPLAY.get(key, key.title() if key.islower() else key)


_PATTERNS: list[tuple[str, re.Pattern[str]]] = []
for _key, _aliases in SKILLS.items():
    _alt = "|".join(re.escape(a) for a in sorted(_aliases, key=len, reverse=True))
    _PATTERNS.append((_key, re.compile(rf"(?<![A-Za-z0-9])(?:{_alt})(?![A-Za-z0-9])", re.IGNORECASE)))


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def extract_skills(text: str) -> list[tuple[str, str]]:
    """Vocabulary-based skill extraction -> [(canonical key, evidence sentence)]. Used by the offline fake LLM."""
    sentences = _sentences(text)
    found: dict[str, str] = {}
    for key, pat in _PATTERNS:
        hits = [s for s in sentences if pat.search(s)]
        if not hits:
            continue
        # prefer a real sentence (project/experience) over a bare comma-separated skills list
        prose = [s for s in hits if s.count(",") < 4]
        found[key] = (prose or hits)[0][:200]
    return list(found.items())


# --------------------------------------------------------------------------- planner

_RISK = {("must", "gap"): 4, ("must", "verify"): 3, ("nice", "gap"): 2, ("nice", "verify"): 1}


def topic_budget(max_questions: int) -> int:
    """How many distinct topics to cover. ~2 questions per topic leaves room for a probe/stretch."""
    return max(1, math.ceil(max_questions / 2))


def plan_topics(profile: CandidateProfile, reqs: JobRequirements, max_topics: int) -> list[Topic]:
    """Three-way diff of JD skills vs resume skills -> ordered topic queue.

    * JD requirement the resume claims      -> "verify" (is the claim real?)
    * JD requirement the resume lacks       -> "gap"    (do they know it anyway / can they reason about it?)
    * Resume skill the JD never mentions    -> "depth"  (filler only if the queue is short)

    Order: risk first (must-have gaps, must-have claims, nice gaps, nice claims), except the interview
    opens with a claimed skill as a warm-up when one exists.
    """
    resume = {}
    for s in profile.skills:
        resume.setdefault(canon(s.name), s)

    # dedupe JD requirements; "must" beats "nice"
    jd: dict[str, tuple[str, str, str]] = {}  # key -> (display name, importance, context)
    for r in reqs.requirements:
        key = canon(r.skill)
        if not key:
            continue
        if key not in jd or (r.importance == "must" and jd[key][1] == "nice"):
            jd[key] = (r.skill.strip(), r.importance, r.context)

    candidates: list[Topic] = []
    for key, (name, importance, context) in jd.items():
        claim = resume.get(key)
        candidates.append(
            Topic(
                skill=name,
                key=key,
                category="verify" if claim else "gap",
                importance=importance,  # type: ignore[arg-type]
                claimed=claim is not None,
                resume_evidence=(claim.evidence if claim else ""),
                jd_context=context,
            )
        )
    order = {id(t): i for i, t in enumerate(candidates)}
    candidates.sort(key=lambda t: (-_RISK[(t.importance, t.category)], order[id(t)]))  # type: ignore[index]
    selected = candidates[:max_topics]

    if len(selected) < max_topics:  # pad with resume-only depth topics, most experienced first
        extras = [
            (k, c) for k, c in resume.items() if k not in jd
        ]
        extras.sort(key=lambda kc: -(kc[1].years or 0))
        for k, c in extras[: max_topics - len(selected)]:
            selected.append(
                Topic(
                    skill=c.name.strip(),
                    key=k,
                    category="depth",
                    importance="extra",
                    claimed=True,
                    resume_evidence=c.evidence,
                )
            )

    # warm-up: open with a claimed skill if the queue would otherwise start with a gap
    if selected and not selected[0].claimed:
        for i, t in enumerate(selected):
            if t.claimed:
                selected.insert(0, selected.pop(i))
                break
    return selected
