from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from interviewmate.api import create_app
from interviewmate.llm import AnthropicLLM, LLMError, LoggedLLM
from interviewmate.schemas import Evaluation, GeneratedQuestion


# ----------------------------------------------------------------------------- API


@pytest.fixture
def client(svc):
    with TestClient(create_app(service=svc)) as c:
        yield c


def test_api_flow(client, texts):
    r, jd = texts
    assert client.get("/health").json()["demo_mode"] is True
    res = client.post("/sessions", json={"resume_text": r, "jd_text": jd, "max_questions": 4})
    assert res.status_code == 201
    sid = res.json()["session_id"]
    for _ in range(4):
        res = client.post(f"/sessions/{sid}/answer", json={"answer": "idk"})
        assert res.status_code == 200
    body = res.json()
    assert body["status"] == "finished" and body["report"]["questions_asked"] == 4
    assert client.post(f"/sessions/{sid}/answer", json={"answer": "x"}).status_code == 409
    dash = client.get(f"/sessions/{sid}/dashboard").json()
    assert dash["overall_pct"] == 0 and len(dash["turns"]) == 4
    assert [s["session_id"] for s in client.get("/sessions").json()] == [sid]
    assert client.get(f"/sessions/{sid}/report").json()["questions_asked"] == 4


def test_api_validation_and_404(client, texts):
    assert client.get("/sessions/missing").status_code == 404
    assert client.post("/sessions", json={"resume_text": "short", "jd_text": "short"}).status_code == 422
    r, jd = texts
    sid = client.post("/sessions", json={"resume_text": r, "jd_text": jd}).json()["session_id"]
    assert client.post(f"/sessions/{sid}/answer", json={"answer": ""}).status_code == 422


def test_api_upload_text_and_bad_pdf(client, texts):
    r, jd = texts
    ok = client.post("/sessions/upload", files={"resume": ("cv.txt", r.encode())}, data={"jd_text": jd})
    assert ok.status_code == 201
    bad = client.post("/sessions/upload", files={"resume": ("cv.pdf", b"%PDF-1.4 garbage")}, data={"jd_text": jd})
    assert bad.status_code == 422 and "PDF" in bad.json()["detail"]
    odd = client.post("/sessions/upload", files={"resume": ("cv.exe", b"MZ")}, data={"jd_text": jd})
    assert odd.status_code == 422


# ----------------------------------------------------------------------------- Anthropic client (stubbed)

EVAL = dict(correctness=4, depth=3, clarity=4, evidence="x", missing_concepts=[], follow_up_worthy=False, feedback="ok")


def resp(payload, in_tok=10, out_tok=5):
    block = SimpleNamespace(type="tool_use", id="tu_1", input=payload)
    return SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok))


class StubClient:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_anthropic_forces_tool_and_parses():
    stub = StubClient(resp(EVAL))
    ev = AnthropicLLM("m", client=stub).structured(Evaluation, system="s", user="u", name="evaluate_answer", temperature=0)
    assert ev.correctness == 4
    call = stub.calls[0]
    assert call["tool_choice"] == {"type": "tool", "name": "emit_result"} and call["temperature"] == 0
    assert call["tools"][0]["input_schema"]["properties"]["correctness"]


def test_anthropic_retries_once_on_invalid_then_succeeds():
    stub = StubClient(resp({**EVAL, "correctness": 9}), resp(EVAL))
    llm = AnthropicLLM("m", client=stub)
    assert llm.structured(Evaluation, system="s", user="u", name="e").depth == 3
    assert len(stub.calls) == 2
    assert stub.calls[1]["messages"][-1]["content"][0]["is_error"] is True
    assert llm.pop_usage() == {"input_tokens": 20, "output_tokens": 10}


def test_anthropic_gives_up_after_retry():
    stub = StubClient(resp({**EVAL, "correctness": 9}), resp({**EVAL, "correctness": 0}))
    with pytest.raises(LLMError):
        AnthropicLLM("m", client=stub).structured(Evaluation, system="s", user="u", name="e")


def test_anthropic_drops_temperature_if_model_rejects_it():
    stub = StubClient(Exception("temperature is deprecated for this model"), resp(EVAL))
    llm = AnthropicLLM("m", client=stub)
    llm.structured(Evaluation, system="s", user="u", name="e", temperature=0)
    assert "temperature" in stub.calls[0] and "temperature" not in stub.calls[1]
    llm.client.messages.create = StubClient(resp(EVAL))._create
    llm.structured(Evaluation, system="s", user="u", name="e", temperature=0)  # remembered


def test_anthropic_api_error_wrapped():
    with pytest.raises(LLMError):
        AnthropicLLM("m", client=StubClient(RuntimeError("500"))).structured(Evaluation, system="s", user="u", name="e")


def test_logged_llm_records_success_and_failure():
    records = []
    ok = LoggedLLM(AnthropicLLM("m", client=StubClient(resp({"text": "Q?", "expected_concepts": ["a b", "c d"]}))), records.append)
    ok.structured(GeneratedQuestion, system="SYS", user="USER", name="generate_question", session_id="s1")
    bad = LoggedLLM(AnthropicLLM("m", client=StubClient(RuntimeError("down"))), records.append)
    with pytest.raises(LLMError):
        bad.structured(GeneratedQuestion, system="S", user="U", name="generate_question", session_id="s1")
    assert records[0]["error"] is None and records[0]["input_tokens"] == 10 and "SYS" in records[0]["prompt"]
    assert records[1]["error"] and records[1]["output"] is None
