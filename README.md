# InterviewMate AI

An agentic interview coach. Give it a resume and a job description. It plans an interview around the gap between them, asks questions one at a time, grades each answer against a rubric, follows up on what you actually missed, and ends with a skill-gap report and dashboard.

**Stack:** Python · LangGraph · FastAPI · PostgreSQL · Streamlit · Pydantic · Anthropic API

```mermaid
flowchart TD
    R[Resume] --> PR[parse_resume]
    J[Job description] --> PJ[parse_jd]
    PR --> PL["plan_interview<br/>JD vs resume diff"]
    PJ --> PL
    PL --> GQ[generate_question]
    GQ --> AA["await_answer<br/>(interrupt)"]
    AA --> EV[evaluate_answer]
    EV --> RT{router}
    RT -->|partial answer| MP[mark_probe] --> GQ
    RT -->|strong answer| MS[mark_stretch] --> GQ
    RT -->|move on| MN[mark_next_topic] --> GQ
    RT -->|budget used| FR[final_report]
```

## Quick start

### 1. Zero setup, offline demo (no API key, no Postgres)

```bash
pip install -r requirements.txt
python -m interviewmate.cli --resume data/sample_resume.txt --jd data/sample_jd.txt --provider fake
```

`--provider fake` uses a deterministic keyword heuristic instead of a model. It exists so everything else (graph, routing, DB, API, UI, tests) runs anywhere. **Its questions and grades are not meaningful.** Use a real model for real practice.

### 2. Real interview in the terminal

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python -m interviewmate.cli --resume my_resume.pdf --jd jd.txt
```

### 3. Full stack (Postgres + API + UI)

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY
docker compose up --build
# UI  http://localhost:8501     API docs  http://localhost:8000/docs
```

Without Docker: run Postgres yourself, set `DATABASE_URL`, then
`uvicorn interviewmate.api:app` and `streamlit run ui/app.py`.

## How it works

| Node | Job |
|---|---|
| `parse_resume`, `parse_jd` | Run in parallel. Resume and JD become Pydantic `CandidateProfile` / `JobRequirements` via forced tool-call structured output. |
| `plan_interview` | **Plain code, not an LLM.** Skill names are normalised (`Postgres` = `PostgreSQL`), then a three-way diff makes a topic queue: *verify* (JD asks, resume claims), *gap* (JD asks, resume lacks), *depth* (resume only). Ordered by risk, opening with a claimed skill as warm-up. |
| `generate_question` | Takes topic, mode (`initial` / `probe` / `stretch`), difficulty and history. Repeats are detected and regenerated. |
| `await_answer` | LangGraph `interrupt()`. The graph pauses and is resumed with the answer, so there is no polling or hand-rolled state machine. |
| `evaluate_answer` | Structured `Evaluation` (correctness, depth, clarity, verbatim evidence quote, missing concepts, follow-up flag, feedback). |
| router | Pure function `decide_next()`: probe a missed concept, stretch a strong answer, move on, or finish. Unit-tested. |
| `final_report` | **Numbers and verdicts are computed in code.** The LLM only writes the prose (summary, priorities, study plan). |

### Decisions worth knowing about

- **The LLM can't steer the flow.** Topic, mode, difficulty and scores are set in code; the model only fills fields it's good at.
- **Follow-ups come from what you missed.** The router probes `missing_concepts[0]`, capped at 2 follow-ups per topic.
- **Fixed length.** Default 8 questions. Follow-ups can never starve a core topic that hasn't been asked yet, so reports are comparable across sessions.
- **Grounded gaps.** Each skill reports JD importance, resume claim and measured performance, e.g. *"JD: a must-have. Resume: resume says '…PyTorch…'. Interview: 1.7/5 over 1 question; missed: forward pass, zero gradients"*. Verdicts: `verified_strength`, `unlisted_strength`, `adequate`, `overstated_claim`, `missing_skill`.
- **Grader guardrails.** Anchored rubric with a level description per score, temperature 0, and the evidence quote must appear verbatim in the answer (otherwise it re-grades once, then flags the turn). Blank / "idk" answers are scored 1 without calling the model.
- **Two stores, on purpose.** The LangGraph Postgres checkpointer holds in-flight state (resume after a restart). `sessions`, `turns`, `skill_scores` and `llm_calls` tables hold the read model for the dashboard.
- **Every LLM call is logged** (prompt, output, latency, tokens, error) to `llm_calls`.
- **Failures are recoverable.** If the model call fails mid-answer, the session stays at the same question; submitting again retries.

## Calibrating the grader

LLM graders inflate. Before trusting scores, run:

```bash
python scripts/calibrate_evaluator.py --repeat 3
```

It grades canned strong / mediocre / buzzword / wrong / blank answers to the same questions, then checks ranking, score bands, run-to-run spread and inflation. Exit code 1 on failure, so it can gate CI. Re-run after changing the prompt, model or temperature. Add your own cases in the `CASES` list.

## API

| Method | Path | |
|---|---|---|
| POST | `/sessions` | `{resume_text, jd_text, max_questions?}` starts an interview, returns the first question |
| POST | `/sessions/upload` | multipart: `resume` (pdf/txt/md) + `jd_text` |
| POST | `/sessions/{id}/answer` | `{answer}` returns graded turn and next question (or the report) |
| GET | `/sessions`, `/sessions/{id}` | history, session state |
| GET | `/sessions/{id}/report`, `/sessions/{id}/dashboard` | final report, chart data |
| GET | `/health` | provider, model, checkpointer |

## Configuration (env vars)

`DATABASE_URL` (Postgres in production; defaults to local SQLite with an in-memory checkpointer, dev only) · `LLM_PROVIDER` (`anthropic` | `fake`) · `ANTHROPIC_API_KEY` · `INTERVIEWMATE_MODEL` · `MAX_QUESTIONS` · `MAX_FOLLOWUPS` · `EVAL_TEMPERATURE` · `STRONG_THRESHOLD`

## Tests

```bash
pytest                                                          # 36 tests, no network
TEST_DATABASE_URL=postgresql://user@localhost/db pytest         # adds the Postgres restart/resume test
```

Covers planner, router, evidence check, full graph runs, failure and retry, API, the Anthropic client (stubbed), and a Postgres checkpointer restart.

## Limitations

- **Not yet run against the live Anthropic API.** It was built and verified offline with the stubbed client and the fake provider. Run the calibration script first and expect to tune `prompts.py`.
- No auth or multi-user accounts: a session ID is the only handle. Don't expose it publicly as is.
- Resume and JD are not RAG'd; they're truncated at 30k characters. Scanned or image-only PDFs aren't supported (paste the text).
- Prompt-injection is mitigated (untrusted text is tagged and the grader is told to treat embedded instructions as wrong answers) but not eliminated.
- With SQLite or the in-memory checkpointer, in-flight interviews don't survive a restart. Use Postgres.
- Text only: no voice or video.
- Resume and JD text is sent to the Anthropic API. Don't use real candidate data without consent.
