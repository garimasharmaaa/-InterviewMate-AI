"""Terminal interview. Build and debug the agent loop here before touching the UI.

    python -m interviewmate.cli --resume data/sample_resume.txt --jd data/sample_jd.txt --provider fake
    python -m interviewmate.cli --resume me.pdf --jd jd.txt            # needs ANTHROPIC_API_KEY
    python -m interviewmate.cli ... --answers-file answers.txt         # non-interactive, one answer per line
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from .config import Settings
from .parsing import InputError, extract_text
from .schemas import FinalReport, SessionView
from .service import InterviewService

BAR = "─" * 72


def _read(path: str) -> str:
    return extract_text(Path(path).name, Path(path).read_bytes())


def print_report(r: FinalReport) -> None:
    print(f"\n{BAR}\nFINAL REPORT  overall {r.overall_score}/5 ({r.overall_pct}/100) over {r.questions_asked} questions\n{BAR}")
    print(r.narrative.summary)
    print("\nPer-skill results")
    for s in sorted(r.skills, key=lambda s: s.avg_score):
        print(f"  {s.skill:<22} {s.avg_score:>4.1f}/5  {s.verdict:<9} {s.finding}")
        print(f"      {s.gap_statement}")
    if r.unassessed:
        print(f"\nNot assessed (out of question budget): {', '.join(r.unassessed)}")
    if r.narrative.priorities:
        print("\nPriorities")
        for p in r.narrative.priorities:
            print(f"  - {p}")
    for item in r.narrative.study_plan:
        print(f"\nStudy plan: {item.skill}")
        for a in item.actions:
            print(f"  - {a}")


def run(view: SessionView, svc: InterviewService, answers: list[str] | None) -> SessionView:
    queue = list(answers) if answers is not None else None
    while view.status == "running" and view.current_question:
        q = view.current_question
        print(f"\n{BAR}\nQ{q.number}/{view.max_questions}  [{q.topic} · {q.mode} · difficulty {q.difficulty}/5]\n{q.text}")
        if queue is not None:
            if not queue:
                print("(no more scripted answers)")
                return view
            ans = queue.pop(0)
            print(f"> {ans}")
        else:
            try:
                ans = input("> ").strip()
            except EOFError:
                print("\n(input closed)")
                return view
        view = svc.answer(view.session_id, ans or "I don't know")
        t = view.last_turn
        if t:
            print(f"  score {t.score}/5  (correctness {t.correctness}, depth {t.depth}, clarity {t.clarity})")
            print(f"  feedback: {t.feedback}")
            if t.missing_concepts:
                print(f"  missed: {', '.join(t.missing_concepts)}")
    return view


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="InterviewMate AI terminal interview")
    ap.add_argument("--resume", required=True, help="resume file (pdf/txt/md)")
    ap.add_argument("--jd", required=True, help="job description file (txt/md)")
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--provider", choices=["anthropic", "fake"], default=None)
    ap.add_argument("--db", default=None, help="DATABASE_URL (default: in-memory SQLite)")
    ap.add_argument("--answers-file", default=None, help="one answer per line; makes the run non-interactive")
    args = ap.parse_args(argv)

    base = Settings.from_env()
    settings = dataclasses.replace(
        base,
        llm_provider=args.provider or base.llm_provider,
        database_url=args.db or "sqlite://",
        max_questions=args.questions or base.max_questions,
    )
    try:
        svc = InterviewService.from_settings(settings)
        if settings.demo_mode:
            print("[demo mode: offline fake LLM, heuristic grading, not a real model]\n")
        view = svc.start(_read(args.resume), _read(args.jd), args.questions)
    except (InputError, RuntimeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"Interviewing {view.candidate_name or 'candidate'} for: {view.job_title}")
    print("Plan: " + " → ".join(f"{t.skill} ({t.category})" for t in view.plan[: max(1, (view.max_questions + 1) // 2)]))
    answers = Path(args.answers_file).read_text().splitlines() if args.answers_file else None
    view = run(view, svc, answers)
    if view.report:
        print_report(view.report)
    svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
