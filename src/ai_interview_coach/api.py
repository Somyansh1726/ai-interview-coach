import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from ai_interview_coach.engine import InterviewEngine, build_markdown_report
from ai_interview_coach.parser import extract_resume_text
from ai_interview_coach.schemas import (
    AnswerEvaluation,
    InterviewRound,
    InterviewSessionState,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "uploads"
STATIC_DIR = PROJECT_ROOT / "static"


class AnswerRequest(BaseModel):
    answer: str


class AnswerResponse(BaseModel):
    state: InterviewSessionState
    evaluation: AnswerEvaluation


def create_app(engine: InterviewEngine | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="AI Interview Coach API", version="0.1.0")
    interview_engine = engine or InterviewEngine()
    sessions: dict[str, InterviewSessionState] = {}

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/sessions", response_model=InterviewSessionState)
    async def create_session(
        resume_file: UploadFile = File(...),
        job_description: str = Form(default=""),
        round_type: InterviewRound = Form(default="technical"),
        target_role: str = Form(default="Software / AI Engineer"),
        max_questions: int = Form(default=6, ge=1, le=12),
    ) -> InterviewSessionState:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(resume_file.filename or "resume.txt").suffix.lower()
        temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"

        try:
            content = await resume_file.read()
            temp_path.write_bytes(content)
            resume_text = extract_resume_text(temp_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

        state = interview_engine.start_session(
            resume_text=resume_text,
            job_description=job_description,
            round_type=round_type,
            target_role=target_role,
            max_questions=max_questions,
        )
        sessions[state.session_id] = state
        return state

    @app.get("/api/sessions/{session_id}", response_model=InterviewSessionState)
    def get_session(session_id: str) -> InterviewSessionState:
        state = sessions.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return state

    @app.post("/api/sessions/{session_id}/answer", response_model=AnswerResponse)
    def submit_answer(session_id: str, payload: AnswerRequest) -> AnswerResponse:
        state = sessions.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        try:
            updated_state, evaluation = interview_engine.submit_answer(
                state, payload.answer
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sessions[session_id] = updated_state
        return AnswerResponse(state=updated_state, evaluation=evaluation)

    @app.get("/api/sessions/{session_id}/report", response_class=PlainTextResponse)
    def get_report(session_id: str) -> str:
        state = sessions.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return build_markdown_report(state)

    return app


app = create_app()