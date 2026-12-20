"""FastAPI backend.

Endpoints are plain `def` (not async) on purpose: each one blocks on LLM calls, so FastAPI runs them in its
thread pool instead of stalling the event loop.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from .config import Settings
from .llm import LLMError
from .parsing import MAX_BYTES, InputError, extract_text
from .schemas import AnswerRequest, Dashboard, FinalReport, SessionSummary, SessionView, StartRequest
from .service import Conflict, InterviewService, NotFound


def create_app(service: InterviewService | None = None, settings: Settings | None = None) -> FastAPI:
    owns_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if owns_service:
            app.state.service = InterviewService.from_settings(settings or Settings.from_env())
        else:
            app.state.service = service
        yield
        if owns_service:
            app.state.service.close()

    app = FastAPI(title="InterviewMate AI", version="0.1.0", lifespan=lifespan)

    def get_service(request: Request) -> InterviewService:
        return request.app.state.service

    # ---- error mapping
    @app.exception_handler(NotFound)
    async def _nf(_: Request, e: NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"Session {e} not found."})

    @app.exception_handler(Conflict)
    async def _conflict(_: Request, e: Conflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(e)})

    @app.exception_handler(InputError)
    async def _input(_: Request, e: InputError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(e)})

    @app.exception_handler(LLMError)
    async def _llm(_: Request, e: LLMError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": f"The AI service failed ({e}). Your answer is saved; submit again to retry."},
        )

    # ---- routes
    @app.get("/health")
    def health(svc: InterviewService = Depends(get_service)) -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": svc.settings.llm_provider,
            "model": svc.llm.model,
            "demo_mode": svc.settings.demo_mode,
            "checkpointer": svc.checkpointer_kind,
            "max_questions": svc.settings.max_questions,
        }

    @app.post("/sessions", response_model=SessionView, status_code=201)
    def start(body: StartRequest, svc: InterviewService = Depends(get_service)) -> SessionView:
        return svc.start(body.resume_text, body.jd_text, body.max_questions)

    @app.post("/sessions/upload", response_model=SessionView, status_code=201)
    def start_upload(
        resume: UploadFile = File(...),
        jd_text: str = Form(...),
        max_questions: int | None = Form(None),
        svc: InterviewService = Depends(get_service),
    ) -> SessionView:
        if len(jd_text.strip()) < 40:
            raise InputError("The job description is too short to analyse.")
        if max_questions is not None and not 2 <= max_questions <= 20:
            raise InputError("max_questions must be between 2 and 20.")
        data = resume.file.read(MAX_BYTES + 1)
        return svc.start(extract_text(resume.filename or "", data), jd_text, max_questions)

    @app.get("/sessions", response_model=list[SessionSummary])
    def list_sessions(limit: int = 50, svc: InterviewService = Depends(get_service)) -> list[SessionSummary]:
        return svc.list_sessions(min(max(limit, 1), 200))

    @app.get("/sessions/{session_id}", response_model=SessionView)
    def get_session(session_id: str, svc: InterviewService = Depends(get_service)) -> SessionView:
        return svc.view(session_id)

    @app.post("/sessions/{session_id}/answer", response_model=SessionView)
    def answer(session_id: str, body: AnswerRequest, svc: InterviewService = Depends(get_service)) -> SessionView:
        return svc.answer(session_id, body.answer)

    @app.get("/sessions/{session_id}/report", response_model=FinalReport | None)
    def report(session_id: str, svc: InterviewService = Depends(get_service)) -> FinalReport | None:
        return svc.report(session_id)

    @app.get("/sessions/{session_id}/dashboard", response_model=Dashboard)
    def dashboard(session_id: str, svc: InterviewService = Depends(get_service)) -> Dashboard:
        return svc.dashboard(session_id)

    return app


app = create_app()  # `uvicorn interviewmate.api:app`
