import dataclasses

import pytest

from interviewmate.fake_llm import FakeLLM
from interviewmate.parsing import InputError
from interviewmate.service import Conflict, InterviewService, NotFound

STRONG = {
    "python": "Generators are lazy so they yield one value at a time, which keeps memory use low because nothing is stored. You can only iterate once, and the yield keyword pauses the function.",
    "default": "I would start from the core concepts, apply it to a concrete example, and weigh the trade-offs because the right choice depends on the workload.",
}


def run_to_end(svc, view, answer_fn):
    guard = 0
    while view.status == "running":
        view = svc.answer(view.session_id, answer_fn(view.current_question))
        guard += 1
        assert guard <= 30, "interview did not terminate"
    return view


def test_full_interview_respects_budget_and_persists(svc, texts):
    view = svc.start(*texts, max_questions=6)
    assert view.status == "running" and view.current_question.number == 1
    assert view.plan[0].claimed  # warm-up
    view = run_to_end(svc, view, lambda q: STRONG["default"])
    assert view.status == "finished"
    assert view.questions_answered == 6 == len(view.turns)  # fixed length
    assert view.report and 1 <= view.report.overall_score <= 5
    assert all(t.evidence_verified for t in view.turns)
    # read model matches
    dash = svc.dashboard(view.session_id)
    assert dash.llm_calls > 6 and len(dash.turns) == 6
    assert {s.skill for s in dash.skills} == {t.topic for t in view.turns}


def test_probe_targets_the_missed_concept(svc, texts):
    view = svc.start(*texts, max_questions=6)
    view = svc.answer(view.session_id, STRONG["python"])
    assert view.last_turn.missing_concepts  # fake grader found a gap
    q = view.current_question
    assert q.mode == "probe" and q.topic == view.last_turn.topic
    assert view.last_turn.missing_concepts[0] in q.text


def test_no_attempt_scores_one_and_moves_on(svc, texts):
    view = svc.start(*texts, max_questions=6)
    first_topic = view.current_question.topic
    view = svc.answer(view.session_id, "idk")
    assert view.last_turn.score == 1.0
    assert view.current_question.topic != first_topic  # no probing a blank answer


def test_gap_report_is_grounded(svc, texts):
    view = svc.start(*texts, max_questions=6)
    view = run_to_end(svc, view, lambda q: "idk")
    by = {s.skill: s for s in view.report.skills}
    assert by["Airflow"].finding == "missing_skill"  # in JD, not on resume
    claimed = [s for s in view.report.skills if s.claimed]
    assert claimed and all(s.finding == "overstated_claim" for s in claimed)
    assert "Resume:" in by["Airflow"].gap_statement and "Interview:" in by["Airflow"].gap_statement
    assert view.report.overall_pct == 0


def test_unassessed_requirements_listed(svc, texts):
    view = svc.start(*texts, max_questions=4)
    view = run_to_end(svc, view, lambda q: STRONG["default"])
    assert view.report.unassessed  # sample JD has more requirements than a 4-question budget covers


def test_errors(svc, texts):
    with pytest.raises(NotFound):
        svc.answer("nope", "hello")
    with pytest.raises(InputError):
        svc.start("   ", texts[1])
    with pytest.raises(InputError):  # nothing recognisable to interview on
        svc.start("zzz qqq www " * 10, "lorem ipsum dolor sit amet " * 6)
    view = run_to_end(svc, svc.start(*texts, max_questions=2), lambda q: "idk")
    with pytest.raises(Conflict):
        svc.answer(view.session_id, "more")


class FlakyOnce:
    """Fails the first evaluate_answer call, then behaves."""

    def __init__(self):
        self.inner, self.model, self.failed = FakeLLM(), "flaky", False

    def structured(self, schema, **kw):
        if kw["name"] == "evaluate_answer" and not self.failed:
            self.failed = True
            raise RuntimeError("boom")
        return self.inner.structured(schema, **kw)


def test_llm_failure_keeps_session_and_retry_works(settings, texts):
    svc = InterviewService.from_settings(settings, llm=FlakyOnce())
    view = svc.start(*texts, max_questions=4)
    with pytest.raises(RuntimeError):
        svc.answer(view.session_id, STRONG["default"])
    # the session is still alive and the question is unchanged
    again = svc.view(view.session_id)
    assert again.status == "running" and again.questions_answered == 0
    view = svc.answer(view.session_id, STRONG["default"])  # retry succeeds
    assert view.questions_answered == 1
    svc.close()


def test_postgres_end_to_end_with_persistent_checkpointer(pg_url, texts):
    s = dataclasses.replace(
        __import__("interviewmate.config", fromlist=["Settings"]).Settings(),
        llm_provider="fake", database_url=pg_url, max_questions=4,
    )
    svc = InterviewService.from_settings(s)
    view = svc.start(*texts, max_questions=4)
    sid = view.session_id
    view = svc.answer(sid, STRONG["python"])
    svc.close()

    # simulate a server restart: brand-new service, same database
    svc2 = InterviewService.from_settings(s)
    assert svc2.checkpointer_kind == "PostgresSaver"
    resumed = svc2.view(sid)
    assert resumed.questions_answered == 1 and resumed.current_question.text == view.current_question.text
    view = run_to_end(svc2, resumed, lambda q: STRONG["default"])
    assert view.status == "finished" and view.questions_answered == 4
    assert svc2.dashboard(sid).llm_calls > 0
    svc2.close()
