"""Evaluator calibration harness.

Grades a fixed set of canned answers (strong / mediocre / wrong / buzzwords / blank) to the same questions and
checks that the grader (a) ranks them in the right order and (b) does not inflate. Run it whenever you change
the evaluator prompt, the model, or the temperature.

    python scripts/calibrate_evaluator.py                      # real model (needs ANTHROPIC_API_KEY)
    python scripts/calibrate_evaluator.py --provider fake      # offline sanity check of the harness itself
    python scripts/calibrate_evaluator.py --repeat 3           # also measure run-to-run consistency

Exit code is 1 when a check fails, so it can gate CI.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interviewmate import prompts as P  # noqa: E402
from interviewmate.config import Settings  # noqa: E402
from interviewmate.llm import LLMError, build_llm  # noqa: E402
from interviewmate.schemas import Evaluation, turn_score  # noqa: E402

LEVELS = ["strong", "mediocre", "buzzwords", "wrong", "blank"]
# expected band for the 1-5 turn score of each level
BANDS = {"strong": (3.6, 5.0), "mediocre": (2.4, 3.8), "buzzwords": (1.2, 2.8), "wrong": (1.0, 2.2), "blank": (1.0, 1.5)}

CASES = [
    {
        "topic": "PostgreSQL", "difficulty": 3,
        "question": "How do indexes work in PostgreSQL, and when can an index hurt performance?",
        "expected": ["btree structure", "faster reads", "write overhead", "selectivity", "composite index column order"],
        "answers": {
            "strong": "Most Postgres indexes are B-trees: a sorted tree over the indexed columns, so lookups and range scans go from a sequential scan to O(log n). The cost is write overhead, since every insert and update must also maintain each index, plus extra disk and cache pressure. An index on a low-selectivity column such as a boolean usually won't be used, because the planner decides a sequential scan is cheaper. For composite indexes column order matters, because (a, b) helps filters on a or on a and b, but not on b alone. I check with EXPLAIN ANALYZE before and after.",
            "mediocre": "An index makes queries faster because the database can find rows without scanning the whole table. It uses a tree structure. Too many indexes can slow down inserts a bit.",
            "buzzwords": "Indexes are very important for performance and scalability in PostgreSQL. You should use indexes with proper optimisation and best practices to make the database fast and efficient.",
            "wrong": "An index copies the whole table into memory so every query becomes instant. Indexes never slow anything down, so you should add one on every column.",
            "blank": "I don't know.",
        },
    },
    {
        "topic": "Python", "difficulty": 2,
        "question": "How do Python generators differ from lists, and when would you pick one over the other?",
        "expected": ["lazy evaluation", "memory efficiency", "single pass iteration", "yield keyword"],
        "answers": {
            "strong": "A list holds all its items in memory; a generator produces them lazily with yield, one at a time, so memory stays constant even for huge or infinite streams. The trade-off is that a generator is single pass: once consumed it is exhausted, and you cannot index or len() it. I use generators for streaming file or database rows and lists when I need random access or several passes.",
            "mediocre": "Generators use yield and give you values one at a time instead of building the whole list, so they save memory.",
            "buzzwords": "Generators are a powerful Pythonic feature used in modern, scalable codebases. They are efficient and are considered best practice.",
            "wrong": "A generator is a list that is sorted automatically. You use it when you want the data in order, and it stores everything in a file.",
            "blank": "pass",
        },
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "fake"], default=None)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    base = Settings.from_env()
    settings = dataclasses.replace(base, llm_provider=args.provider or base.llm_provider)
    try:
        llm = build_llm(settings)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"grader: {llm.model}  temperature={settings.eval_temperature}  repeat={args.repeat}\n")

    scores: dict[str, list[float]] = {lvl: [] for lvl in LEVELS}
    spread: list[float] = []
    for case in CASES:
        print(f"## {case['topic']}")
        for lvl in LEVELS:
            runs = []
            for _ in range(args.repeat):
                ans = case["answers"][lvl]
                if lvl == "blank":  # the graph short-circuits blanks without calling the model
                    runs.append(1.0)
                    continue
                ev = llm.structured(
                    Evaluation, system=P.EVAL_SYSTEM,
                    user=P.eval_user(question=case["question"], expected=case["expected"], answer=ans,
                                     topic=case["topic"], difficulty=case["difficulty"]),
                    name="evaluate_answer",
                    context={"question": case["question"], "expected_concepts": case["expected"], "answer": ans},
                    temperature=settings.eval_temperature,
                )
                runs.append(turn_score(ev))
            mean = statistics.mean(runs)
            scores[lvl].append(mean)
            if len(runs) > 1:
                spread.append(max(runs) - min(runs))
            print(f"  {lvl:<10} {mean:4.2f}   {' '.join(f'{r:.2f}' for r in runs)}")
        print()

    means = {lvl: statistics.mean(v) for lvl, v in scores.items()}
    failures: list[str] = []
    # buzzwords vs wrong is a judgement call, so only require both to sit clearly below mediocre and above blank
    worst_good = max(means["buzzwords"], means["wrong"])
    if means["strong"] - means["mediocre"] < 0.2:
        failures.append(f"ranking: strong ({means['strong']:.2f}) should clearly outscore mediocre ({means['mediocre']:.2f})")
    if means["mediocre"] - worst_good < 0.2:
        failures.append(f"ranking: mediocre ({means['mediocre']:.2f}) should clearly outscore buzzwords/wrong ({worst_good:.2f})")
    if min(means["buzzwords"], means["wrong"]) < means["blank"] - 1e-9:
        failures.append("ranking: a real attempt must not score below a blank answer")
    for lvl, (lo, hi) in BANDS.items():
        if not lo <= means[lvl] <= hi:
            failures.append(f"band: {lvl} mean {means[lvl]:.2f} outside expected [{lo}, {hi}]")
    if spread and max(spread) > 0.8:
        failures.append(f"consistency: repeated runs differ by up to {max(spread):.2f}")
    inflation = means["buzzwords"] - means["strong"]
    print("mean by level: " + ", ".join(f"{k}={v:.2f}" for k, v in means.items()))
    print(f"inflation check (buzzwords vs strong): {inflation:+.2f} (must be well below 0)")
    if failures:
        print("\nFAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
