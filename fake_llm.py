"""Offline, deterministic stand-in for a real LLM.

It exists so the whole system (graph, routing, persistence, API, UI, tests) runs without an API key.
It is NOT a measure of interview quality: question text comes from a small bank and the "grader" is a
keyword-coverage heuristic. Use a real model for real practice, and calibrate it (scripts/calibrate_evaluator.py).
"""

from __future__ import annotations

import math
import re
from typing import Any, TypeVar

from pydantic import BaseModel

from . import schemas as S
from .skills import canon, display, extract_skills

T = TypeVar("T", bound=BaseModel)

# skill key -> mode -> (question, expected concepts)
BANK: dict[str, dict[str, tuple[str, list[str]]]] = {
    "python": {
        "initial": ("How do Python generators differ from lists, and when would you pick one over the other?",
                    ["lazy evaluation", "memory efficiency", "single pass iteration", "yield keyword"]),
        "stretch": ("How would you handle errors and backpressure in a generator-based data pipeline?",
                    ["exception handling in generators", "closing generators", "batching", "streaming with itertools"]),
    },
    "sql": {
        "initial": ("Explain INNER JOIN versus LEFT JOIN and give a case where the difference changes a report's numbers.",
                    ["inner join drops unmatched rows", "left join keeps left rows", "null for missing matches", "double counting pitfalls"]),
        "stretch": ("Why can a WHERE filter on the right table silently turn a LEFT JOIN into an inner join?",
                    ["where filters after join", "null comparison fails", "move condition to on clause", "left join semantics"]),
    },
    "postgresql": {
        "initial": ("How do indexes work in PostgreSQL, and when can an index hurt performance?",
                    ["btree structure", "faster reads", "write overhead", "selectivity", "composite index column order"]),
        "stretch": ("How would you diagnose a slow query in PostgreSQL?",
                    ["explain analyze", "sequential scan versus index scan", "statistics and vacuum", "query rewriting or new index"]),
    },
    "docker": {
        "initial": ("What is the difference between a Docker image and a container, and how do layers affect build times?",
                    ["image is immutable template", "container is running instance", "layer caching", "instruction order matters"]),
        "stretch": ("How would you shrink and harden a production image?",
                    ["multi-stage builds", "slim base image", "non-root user", "dependency pinning"]),
    },
    "kubernetes": {
        "initial": ("What happens between kubectl apply and a pod actually serving traffic?",
                    ["api server stores desired state", "scheduler assigns node", "kubelet starts containers", "service routes traffic", "readiness probe"]),
        "stretch": ("A deployment rollout stalls halfway. How do you investigate and recover?",
                    ["rollout status", "pod events and logs", "readiness probe failing", "rollback"]),
    },
    "pytorch": {
        "initial": ("Walk me through a PyTorch training loop and what each step does.",
                    ["forward pass", "loss computation", "zero gradients", "backward pass", "optimizer step"]),
        "stretch": ("Your model's loss is not decreasing. How do you debug it?",
                    ["learning rate", "data or label bugs", "overfit a small batch", "gradient checks"]),
    },
    "machine learning": {
        "initial": ("How do you detect and handle overfitting?",
                    ["train versus validation gap", "regularization", "cross-validation", "more data or simpler model"]),
        "stretch": ("How do you choose metrics for an imbalanced classification problem?",
                    ["precision and recall", "pr curve over accuracy", "class weights or resampling", "threshold selection"]),
    },
    "fastapi": {
        "initial": ("How do dependency injection and Pydantic validation work in FastAPI?",
                    ["depends function", "request validation via pydantic", "automatic openapi docs", "reusable dependencies"]),
        "stretch": ("How do you handle long-running work without blocking requests in FastAPI?",
                    ["background tasks", "task queue like celery", "async versus sync endpoints", "status polling"]),
    },
    "rest apis": {
        "initial": ("How do you design a REST API for idempotent operations, and which status codes would you use?",
                    ["put and delete idempotent", "idempotency keys for post", "status codes 200 201 204 409", "retry safety"]),
        "stretch": ("How would you version and evolve a public REST API without breaking clients?",
                    ["versioning strategy", "backward compatible changes", "deprecation policy", "contract tests"]),
    },
    "system design": {
        "initial": ("Design a URL shortener. What are the key components and trade-offs?",
                    ["id generation", "key value store", "caching hot links", "read heavy scaling", "collision handling"]),
        "stretch": ("How would your URL shortener survive a 100x traffic spike?",
                    ["horizontal scaling", "cache hit rate", "rate limiting", "database sharding"]),
    },
    "langgraph": {
        "initial": ("What problem does a state graph solve compared with a simple chain of LLM calls?",
                    ["explicit shared state", "conditional edges and loops", "checkpointing", "human in the loop interrupts"]),
        "stretch": ("How would you make a LangGraph agent resumable after a crash mid-run?",
                    ["persistent checkpointer", "thread id", "idempotent nodes", "resume from last checkpoint"]),
    },
    "llm": {
        "initial": ("How do you reduce hallucinations in an LLM-powered feature?",
                    ["grounding with retrieved context", "structured outputs", "evaluation set", "citations or verification", "lower temperature"]),
        "stretch": ("How would you evaluate an LLM feature before shipping it?",
                    ["golden dataset", "llm as judge calibration", "regression tests", "human review sample"]),
    },
    "rag": {
        "initial": ("Describe a RAG pipeline and where it typically fails.",
                    ["chunking", "embeddings and vector search", "retrieval quality", "reranking", "context window limits"]),
        "stretch": ("Retrieval returns plausible but wrong passages. How do you improve it?",
                    ["hybrid search", "reranker", "chunk size tuning", "query rewriting"]),
    },
    "git": {
        "initial": ("When would you rebase instead of merge, and what are the risks?",
                    ["linear history", "rewrites commits", "never rebase shared branches", "conflict resolution"]),
        "stretch": ("You pushed a bad commit to main. How do you undo it safely?",
                    ["revert instead of reset", "shared history", "communicate with team", "hotfix branch"]),
    },
    "aws": {
        "initial": ("How would you securely give an application access to an S3 bucket?",
                    ["iam role not access keys", "least privilege policy", "block public access", "encryption at rest"]),
        "stretch": ("How would you audit who accessed that bucket last month?",
                    ["cloudtrail", "s3 access logs", "athena queries", "alerts on anomalies"]),
    },
    "pandas": {
        "initial": ("How do you handle a dataframe that is too large for memory?",
                    ["chunked reading", "dtype downcasting", "select only needed columns", "dask or polars or database"]),
        "stretch": ("Why is iterating over DataFrame rows slow, and what do you do instead?",
                    ["vectorization", "apply overhead", "numpy operations", "groupby aggregation"]),
    },
}

_STOP = {"the", "and", "for", "with", "that", "this", "from", "into", "over", "like", "than", "then", "are", "its",
         "use", "using", "vs", "versus", "not", "any", "all"}
_REASONING = ("because", "trade-off", "tradeoff", "however", "instead", "whereas", "since", "which means",
              "so that", "downside", "cost", "unlike", "otherwise", "depends", "when ", "if ")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+# ]+", " ", s.lower().replace("-", ""))


def _sig_tokens(concept: str) -> list[str]:
    return [w for w in _norm(concept).split() if len(w) >= 3 and w not in _STOP]


def _covered(concept: str, answer_stems: set[str]) -> bool:
    toks = _sig_tokens(concept)
    if not toks:
        return False
    need = max(1, math.ceil(len(toks) / 2))
    return sum(1 for w in toks if w[:5] in answer_stems) >= need


class FakeLLM:
    model = "fake-heuristic-v1"

    def structured(self, schema: type[T], *, system: str, user: str, name: str, session_id: str | None = None,
                   context: dict[str, Any] | None = None, temperature: float | None = None) -> T:
        ctx = context or {}
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise NotImplementedError(f"FakeLLM has no handler for {name!r}")
        return schema.model_validate(handler(ctx))

    # ------------------------------------------------------------------ parsing
    def _parse_resume(self, ctx: dict[str, Any]) -> dict[str, Any]:
        text = ctx["resume_text"]
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Candidate")
        skills = []
        for key, evidence in extract_skills(text):
            m = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", evidence, re.I)
            skills.append({"name": display(key), "evidence": evidence, "years": float(m.group(1)) if m else None})
        return {"name": first[:60], "headline": "", "skills": skills[:25], "projects": [], "experience_highlights": []}

    def _parse_jd(self, ctx: dict[str, Any]) -> dict[str, Any]:
        text = ctx["jd_text"]
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title = lines[0][:80] if lines else "Role"
        low = text.lower()
        seniority = "senior" if "senior" in low else "junior" if re.search(r"junior|intern|entry[- ]level", low) else "mid"
        importance = "must"
        reqs: dict[str, dict[str, str]] = {}
        for ln in lines[1:]:
            l = ln.lower()
            if re.search(r"nice to have|preferred|bonus|good to have|plus", l) and len(l) < 60:
                importance = "nice"
                continue
            if re.search(r"requirements|must have|required|responsibilities|qualifications", l) and len(l) < 60:
                importance = "must"
                continue
            line_imp = "nice" if re.search(r"nice to have|preferred|bonus|a plus", l) else importance
            for key, _ev in extract_skills(ln):
                if key not in reqs or (line_imp == "must" and reqs[key]["importance"] == "nice"):
                    reqs[key] = {"skill": display(key), "importance": line_imp, "context": ln[:200]}
        return {"title": title, "seniority": seniority, "requirements": list(reqs.values())[:20]}

    # ------------------------------------------------------------------ questions
    def _generate_question(self, ctx: dict[str, Any]) -> dict[str, Any]:
        topic, mode = ctx["topic"], ctx["mode"]
        skill = topic["skill"]
        key = canon(skill)
        entry = BANK.get(key)
        if mode == "probe":
            missing = ctx["probe_target"] or "the key trade-offs"
            return {
                "text": f"You didn't touch on {missing}. How does it come into play with {skill}?",
                "expected_concepts": [missing, "a concrete example", "trade-offs"],
            }
        if entry:
            q, concepts = entry["stretch" if mode == "stretch" else "initial"]
            asked = {t["question"] for t in ctx.get("history", [])}
            if q in asked:  # bank exhausted for this skill
                q, concepts = entry["initial" if mode == "stretch" else "stretch"]
            return {"text": q, "expected_concepts": concepts}
        if mode == "stretch":
            return {
                "text": f"Tell me about the hardest {skill} problem you have debugged. What was the root cause and how did you find it?",
                "expected_concepts": ["specific symptom", "debugging approach", "root cause", "how it was fixed"],
            }
        if topic["category"] == "gap":
            return {
                "text": f"This role relies on {skill}. How would you approach learning it and applying it to a real problem?",
                "expected_concepts": ["core concepts", "typical use cases", "common pitfalls", "how to validate results"],
            }
        return {
            "text": f"Tell me about a time you used {skill}. What were you solving, what choices did you make, and what would you change?",
            "expected_concepts": ["concrete problem context", "design choices", "trade-offs considered", "measurable outcome"],
        }

    # ------------------------------------------------------------------ evaluation
    def _evaluate_answer(self, ctx: dict[str, Any]) -> dict[str, Any]:
        answer: str = ctx["answer"]
        concepts: list[str] = ctx["expected_concepts"]
        norm = _norm(answer)
        stems = {w[:5] for w in norm.split()}
        covered = [c for c in concepts if _covered(c, stems)]
        missing = [c for c in concepts if c not in covered]
        coverage = len(covered) / max(1, len(concepts))
        words = len(norm.split())

        correctness = max(1, min(5, round(1 + 4 * coverage)))
        markers = sum(1 for m in _REASONING if m in answer.lower())
        depth = 1 if words < 8 else 2 + (markers >= 1) + (markers >= 3) + (coverage >= 0.75 and words >= 40)
        depth = max(1, min(5, depth, correctness + 1))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
        avg_len = words / max(1, len(sentences))
        if words < 5:
            clarity = 1
        elif words > 250:
            clarity = 2
        elif len(sentences) >= 2 and 8 <= avg_len <= 30:
            clarity = 4
        else:
            clarity = 3

        evidence = sentences[0] if sentences else answer.strip()
        for s in sentences:
            if any(_covered(c, {w[:5] for w in _norm(s).split()}) for c in covered):
                evidence = s
                break
        evidence = evidence[:200]
        feedback = f"You covered {len(covered)} of {len(concepts)} key ideas."
        if missing:
            feedback += f" Next time also address: {', '.join(missing[:2])}."
        return {
            "correctness": correctness,
            "depth": depth,
            "clarity": clarity,
            "evidence": evidence,
            "missing_concepts": missing,
            "follow_up_worthy": bool(missing) and 0.25 <= coverage < 0.85,
            "feedback": feedback,
        }

    # ------------------------------------------------------------------ report
    def _report_narrative(self, ctx: dict[str, Any]) -> dict[str, Any]:
        results = ctx["results"]
        good = [r for r in results if r["verdict"] in ("strong", "adequate")]
        bad = sorted([r for r in results if r["verdict"] in ("weak", "critical")], key=lambda r: r["avg_score"])
        best = max(results, key=lambda r: r["avg_score"]) if results else None
        summary = f"Overall {ctx['overall']}/5 for {ctx['job_title']}."
        if best:
            summary += f" Strongest area: {best['skill']} ({best['avg_score']}/5)."
        if bad:
            summary += f" Biggest risk: {bad[0]['skill']} ({bad[0]['avg_score']}/5)."
        return {
            "summary": summary,
            "strengths": [f"{r['skill']} ({r['avg_score']}/5)" for r in good][:4],
            "priorities": [
                f"{r['skill']}: " + (", ".join(r["missed_concepts"][:2]) or "revisit fundamentals") for r in bad
            ][:3],
            "study_plan": [
                {"skill": r["skill"], "actions": [f"Write a short explanation of {c} in your own words" for c in r["missed_concepts"][:3]]
                 or [f"Build a small project that uses {r['skill']}"]}
                for r in bad
            ][:5],
        }
