"""Streamlit front end. Talks to the FastAPI backend only (no direct DB or LLM access).

    streamlit run ui/app.py        (API_URL defaults to http://localhost:8000)
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
VERDICT_COLOR = {"strong": "#2e9e6b", "adequate": "#3b82c4", "weak": "#e0a030", "critical": "#d6453d"}
FINDING_LABEL = {
    "verified_strength": "Verified strength",
    "unlisted_strength": "Strong, but not on your resume",
    "adequate": "Adequate",
    "overstated_claim": "Resume claim not backed up",
    "missing_skill": "Required skill missing",
}

st.set_page_config(page_title="InterviewMate AI", page_icon="🎙️", layout="wide")


# --------------------------------------------------------------------------- API helpers


class ApiError(Exception):
    pass


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=180, **kw)
    except httpx.HTTPError as e:
        raise ApiError(f"Can't reach the backend at {API_URL} ({type(e).__name__}). Is the API running?") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        if isinstance(detail, list):  # pydantic validation errors
            detail = "; ".join(d.get("msg", "invalid input") for d in detail)
        raise ApiError(str(detail))
    return r.json()


@st.cache_data(ttl=30)
def health() -> dict | None:
    try:
        return httpx.get(f"{API_URL}/health", timeout=5).json()
    except Exception:
        return None


# --------------------------------------------------------------------------- charts


def radar(skills: list[dict]):
    if len(skills) < 3:
        return None
    names = [s["skill"] for s in skills]
    vals = [s["avg_score"] for s in skills]
    fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", name="Score"))
    fig.update_layout(polar={"radialaxis": {"range": [0, 5], "tickvals": [1, 2, 3, 4, 5]}}, showlegend=False,
                      margin={"l": 80, "r": 80, "t": 20, "b": 20}, height=380)
    return fig


def turn_chart(turns: list[dict]):
    df = pd.DataFrame(turns)
    fig = go.Figure(go.Bar(x=[f"Q{i + 1}" for i in df["idx"]], y=df["score"],
                           marker_color=[VERDICT_COLOR[_verdict(v)] for v in df["score"]],
                           text=df["topic"], hovertemplate="%{text}<br>score %{y}<extra></extra>"))
    fig.update_layout(yaxis={"range": [0, 5], "title": "Score (1-5)"}, margin={"l": 40, "r": 10, "t": 10, "b": 30},
                      height=300)
    return fig


def _verdict(score: float) -> str:
    return "strong" if score >= 4 else "adequate" if score >= 3 else "weak" if score >= 2 else "critical"


def trend_chart(history: list[dict]):
    if len(history) < 2:
        return None
    fig = go.Figure(go.Scatter(x=list(range(1, len(history) + 1)), y=[h["overall_score"] for h in history],
                               mode="lines+markers", text=[h["job_title"] for h in history]))
    fig.update_layout(xaxis={"title": "Practice session", "dtick": 1}, yaxis={"range": [1, 5], "title": "Overall"},
                      margin={"l": 40, "r": 10, "t": 10, "b": 30}, height=260)
    return fig


# --------------------------------------------------------------------------- views


def render_turn_feedback(t: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{t['score']}/5")
    c2.metric("Correctness", t["correctness"])
    c3.metric("Depth", t["depth"])
    c4.metric("Clarity", t["clarity"])
    st.write(t["feedback"])
    if t["missing_concepts"]:
        st.caption("Missed: " + ", ".join(t["missing_concepts"]))
    if t["evidence"]:
        note = "" if t["evidence_verified"] else "  (grader's quote could not be matched to your answer)"
        st.caption(f"Graded on: “{t['evidence']}”{note}")


def page_setup():
    st.subheader("Start a practice interview")
    h = health()
    if h is None:
        st.error(f"Backend not reachable at {API_URL}. Start it with `uvicorn interviewmate.api:app`.")
        return
    if h["demo_mode"]:
        st.warning("Demo mode: an offline heuristic stands in for the AI, so questions and grading are not real. "
                   "Set ANTHROPIC_API_KEY and LLM_PROVIDER=anthropic for the real thing.")
    col1, col2 = st.columns(2)
    with col1:
        up = st.file_uploader("Resume (PDF, TXT or MD)", type=["pdf", "txt", "md"])
        pasted = st.text_area("…or paste resume text", height=220)
    with col2:
        jd = st.text_area("Job description", height=300)
    n = st.slider("Number of questions", 4, 14, h.get("max_questions", 8))
    if st.button("Start interview", type="primary"):
        if not jd.strip() or not (up or pasted.strip()):
            st.error("Add a resume and a job description first.")
            return
        with st.spinner("Reading the resume and job description, planning questions…"):
            try:
                if up is not None:
                    view = api("POST", "/sessions/upload", files={"resume": (up.name, up.getvalue())},
                               data={"jd_text": jd, "max_questions": n})
                else:
                    view = api("POST", "/sessions", json={"resume_text": pasted, "jd_text": jd, "max_questions": n})
            except ApiError as e:
                st.error(str(e))
                return
        st.session_state.sid = view["session_id"]
        st.session_state.pop("flash", None)
        st.rerun()


def page_interview(view: dict):
    st.subheader(f"{view['job_title']}")
    st.progress(view["questions_answered"] / view["max_questions"],
                text=f"{view['questions_answered']} of {view['max_questions']} answered")
    flash = st.session_state.get("flash")
    if flash:
        with st.container(border=True):
            st.markdown(f"**Feedback on your last answer** ({flash['topic']})")
            render_turn_feedback(flash)
    q = view["current_question"]
    if view["status"] == "finished":
        st.session_state.pop("flash", None)
        st.success("Interview complete. Open the Report tab.")
        return
    if not q:
        st.info("No active question.")
        return
    with st.chat_message("assistant"):
        st.caption(f"Question {q['number']} · {q['topic']} · "
                   f"{'follow-up' if q['mode'] == 'probe' else 'harder follow-up' if q['mode'] == 'stretch' else 'new topic'}"
                   f" · difficulty {q['difficulty']}/5")
        st.write(q["text"])
    ans = st.chat_input("Your answer")
    if ans:
        with st.spinner("Grading your answer…"):
            try:
                new = api("POST", f"/sessions/{view['session_id']}/answer", json={"answer": ans})
            except ApiError as e:
                st.error(str(e))
                return
        st.session_state.flash = new["last_turn"]
        st.rerun()


def page_report(sid: str):
    try:
        d = api("GET", f"/sessions/{sid}/dashboard")
        view = api("GET", f"/sessions/{sid}")
    except ApiError as e:
        st.error(str(e))
        return
    done = d["status"] == "finished"
    if not done:
        st.info("Interview still in progress. Numbers below are provisional.")
    if d["overall_score"] is None:
        st.write("Answer at least one question to see results.")
        return
    top = st.columns(4)
    top[0].metric("Overall", f"{d['overall_score']}/5")
    top[1].metric("Readiness", f"{d['overall_pct']}/100")
    top[2].metric("Questions", len(d["turns"]))
    top[3].metric("LLM calls", f"{d['llm_calls']} · {d['llm_seconds']}s")
    report = view.get("report")
    if report:
        st.markdown(report["narrative"]["summary"])

    left, right = st.columns(2)
    with left:
        st.markdown("**Skill radar**")
        fig = radar(d["skills"])
        if fig:
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("Radar needs at least 3 assessed skills.")
    with right:
        st.markdown("**Score by question**")
        st.plotly_chart(turn_chart(d["turns"]), width="stretch")

    st.markdown("**Skill-gap analysis** — JD requirement vs resume claim vs interview performance")
    rows = [{
        "Skill": s["skill"], "JD": {"must": "must-have", "nice": "nice-to-have", "extra": "not in JD"}[s["importance"]],
        "On resume": "yes" if s["claimed"] else "no", "Interview": s["avg_score"], "Verdict": s["verdict"],
        "Finding": FINDING_LABEL[s["finding"]], "Missed concepts": ", ".join(s["missed_concepts"][:4]),
    } for s in sorted(d["skills"], key=lambda s: s["avg_score"])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if d["unassessed"]:
        st.caption("Not assessed (ran out of questions): " + ", ".join(d["unassessed"]))

    if report:
        n = report["narrative"]
        c1, c2 = st.columns(2)
        with c1:
            if n["strengths"]:
                st.markdown("**Strengths**")
                for s in n["strengths"]:
                    st.write(f"- {s}")
        with c2:
            if n["priorities"]:
                st.markdown("**Fix first**")
                for s in n["priorities"]:
                    st.write(f"- {s}")
        if n["study_plan"]:
            st.markdown("**Study plan**")
            for item in n["study_plan"]:
                with st.expander(item["skill"]):
                    for a in item["actions"]:
                        st.write(f"- {a}")

    trend = trend_chart(d["history"])
    if trend:
        st.markdown("**Progress across sessions**")
        st.plotly_chart(trend, width="stretch")

    with st.expander("Full transcript"):
        for t in d["turns"]:
            st.markdown(f"**Q{t['idx'] + 1} · {t['topic']}** ({t['mode']}, d{t['difficulty']}): {t['question']}")
            st.write(f"> {t['answer']}")
            render_turn_feedback(t)
            st.divider()


def sidebar() -> str:
    st.sidebar.title("🎙️ InterviewMate AI")
    try:
        sessions = api("GET", "/sessions?limit=15")
    except ApiError:
        sessions = []
    if st.sidebar.button("New interview", width="stretch"):
        st.session_state.pop("sid", None)
        st.session_state.pop("flash", None)
        st.rerun()
    if sessions:
        st.sidebar.markdown("**Past sessions**")
        for s in sessions:
            score = f"{s['overall_score']}/5" if s["overall_score"] is not None else s["status"]
            title = (s["job_title"] or "Interview").strip()
            label = f"{score} · {title[:26]}{'…' if len(title) > 26 else ''}"
            if st.sidebar.button(label, key=s["session_id"], width="stretch"):
                st.session_state.sid = s["session_id"]
                st.session_state.pop("flash", None)
                st.rerun()
    return st.session_state.get("sid", "")


def main():
    sid = sidebar()
    if not sid:
        page_setup()
        return
    try:
        view = api("GET", f"/sessions/{sid}")
    except ApiError as e:
        st.error(str(e))
        st.session_state.pop("sid", None)
        return
    t1, t2 = st.tabs(["Interview", "Report & dashboard"])
    with t1:
        page_interview(view)
    with t2:
        page_report(sid)


main()
