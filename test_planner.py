from interviewmate.schemas import CandidateProfile, JobRequirement, JobRequirements, SkillClaim
from interviewmate.skills import canon, extract_skills, plan_topics, topic_budget


def profile(*names):
    return CandidateProfile(skills=[SkillClaim(name=n, evidence=f"used {n}") for n in names])


def jd(*pairs):
    return JobRequirements(requirements=[JobRequirement(skill=s, importance=i) for s, i in pairs])


def test_canon_merges_aliases():
    assert canon("Postgres") == canon("PostgreSQL") == canon(" postgresql ") == "postgresql"
    assert canon("K8s") == "kubernetes"
    assert canon("scikit learn") == "scikit-learn"
    assert canon("Totally Unknown Tool") == "totally unknown tool"


def test_three_way_diff_categories():
    topics = plan_topics(profile("Python", "Figma"), jd(("Python", "must"), ("Kubernetes", "must")), 6)
    by = {t.key: t for t in topics}
    assert by["python"].category == "verify" and by["python"].claimed
    assert by["kubernetes"].category == "gap" and not by["kubernetes"].claimed
    assert by["figma"].category == "depth" and by["figma"].importance == "extra"


def test_postgres_alias_matches_resume():
    topics = plan_topics(profile("Postgres"), jd(("PostgreSQL", "must")), 3)
    assert topics[0].category == "verify"


def test_risk_ordering_with_claimed_warmup():
    topics = plan_topics(
        profile("Python", "Docker"),
        jd(("Docker", "nice"), ("Kubernetes", "must"), ("Python", "must"), ("AWS", "nice")),
        4,
    )
    # warm-up: first topic is a claimed skill even though a must-have gap outranks it
    assert topics[0].claimed
    keys = [t.key for t in topics]
    assert keys.index("kubernetes") < keys.index("aws")  # must-have gap before nice-to-have gap


def test_must_beats_nice_when_duplicated():
    topics = plan_topics(profile(), jd(("SQL", "nice"), ("sql", "must")), 3)
    assert len(topics) == 1 and topics[0].importance == "must"


def test_budget_caps_topics_and_empty_inputs():
    reqs = jd(*[(f"skill{i}", "must") for i in range(12)])
    assert len(plan_topics(profile(), reqs, 5)) == 5
    assert plan_topics(profile(), jd(), 5) == []


def test_depth_padding_prefers_experience():
    p = CandidateProfile(skills=[SkillClaim(name="A", years=1), SkillClaim(name="B", years=4)])
    topics = plan_topics(p, jd(("Kubernetes", "must")), 2)
    # the one free slot goes to the most experienced resume-only skill; the claimed skill opens as warm-up
    assert [t.skill for t in topics] == ["B", "Kubernetes"]


def test_topic_budget():
    assert topic_budget(8) == 4 and topic_budget(7) == 4 and topic_budget(1) == 1


def test_extract_skills_word_boundaries():
    found = dict(extract_skills("I like Go and rest. Wrote Java and JavaScript. Used scikit-learn."))
    assert "java" in found and "javascript" in found and "scikit-learn" in found
    assert "go" not in found  # ambiguous words are not in the vocabulary
