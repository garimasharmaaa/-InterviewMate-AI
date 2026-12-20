from interviewmate.graph import decide_next, evidence_is_verbatim, is_non_answer, next_difficulty


def turn(score=3.0, difficulty=3, worthy=False, missing=()):
    return {
        "score": score, "difficulty": difficulty,
        "evaluation": {"follow_up_worthy": worthy, "missing_concepts": list(missing)},
    }


def state(turns, *, topics=4, topic_idx=0, followups=0, max_q=8, core=None, max_f=2, seniority="mid"):
    return {
        "turns": turns, "topics": [{}] * topics, "topic_idx": topic_idx, "followups_used": followups,
        "max_questions": max_q, "max_followups": max_f, "core_count": core if core is not None else topics,
        "requirements": {"seniority": seniority},
    }


def test_partial_answer_probes():
    assert decide_next(state([turn(2.8, worthy=True, missing=["x"])])) == "probe"


def test_strong_answer_stretches():
    assert decide_next(state([turn(4.5)])) == "stretch"


def test_weak_non_probe_moves_on():
    assert decide_next(state([turn(1.0)])) == "next_topic"


def test_followup_cap_per_topic():
    s = state([turn(2.8, worthy=True, missing=["x"])], followups=2)
    assert decide_next(s) == "next_topic"


def test_budget_exhausted_finishes():
    assert decide_next(state([turn()] * 8, max_q=8)) == "finish"


def test_followup_never_starves_core_topics():
    # 3 turns left, 3 core topics still untouched -> must move on rather than probe
    s = state([turn(2.8, worthy=True, missing=["x"])] * 5, topics=4, topic_idx=0, core=4, max_q=8)
    assert decide_next(s) == "next_topic"


def test_last_topic_spends_leftover_budget_then_finishes():
    s = state([turn(2.8, worthy=True, missing=["x"])], topics=1, topic_idx=0, max_q=4)
    assert decide_next(s) == "probe"
    s2 = state([turn(2.8, worthy=True, missing=["x"])], topics=1, topic_idx=0, followups=2, max_q=4)
    assert decide_next(s2) == "finish"


def test_difficulty_adapts_and_is_clamped():
    assert next_difficulty(state([], seniority="junior"), "initial") == 2
    assert next_difficulty(state([], seniority="senior"), "initial") == 4
    assert next_difficulty(state([turn(4.5, 3), turn(4.5, 3)]), "initial") == 4
    assert next_difficulty(state([turn(1.0, 1), turn(1.0, 1)], seniority="junior"), "initial") == 1
    assert next_difficulty(state([turn(4.5, 5)]), "stretch") == 5
    assert next_difficulty(state([turn(3.0, 3)]), "probe") == 3


def test_non_answers():
    for t in ["", "  ", "idk", "I don't know", "Not sure.", "pass", "??", "no"]:
        assert is_non_answer(t), t
    assert not is_non_answer("It uses a B-tree.")


def test_evidence_must_be_verbatim():
    ans = "Generators are lazy, so they yield values one at a time and save memory."
    assert evidence_is_verbatim("they yield values one at a time", ans)
    assert evidence_is_verbatim("Generators are lazy ... save memory", ans)
    assert evidence_is_verbatim("GENERATORS ARE LAZY", ans)  # case-insensitive
    assert not evidence_is_verbatim("Generators use constant memory", ans)
    assert not evidence_is_verbatim("", ans)
