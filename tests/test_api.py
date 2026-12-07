from fastapi.testclient import TestClient

from ai_interview_coach.api import create_app
from ai_interview_coach.engine import InterviewEngine
from ai_interview_coach.schemas import AnswerEvaluation


class FakeLLM:
    def __init__(self) -> None:
        self._questions = iter(
            [
                "How do you use Docker to package a Python service?",
                "Tell me about a FastAPI endpoint you optimized.",
            ]
        )
        self._evaluations = iter(
            [
                AnswerEvaluation(
                    clarity_score=4,
                    technical_depth_score=4,
                    impact_score=4,
                    strengths=["Clear explanation"],
                )
            ]
        )

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        return next(self._questions)

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model, **kwargs):
        return next(self._evaluations)


def test_health_endpoint():
    client = TestClient(create_app(engine=InterviewEngine(llm=FakeLLM())))
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_full_api_session_lifecycle():
    client = TestClient(create_app(engine=InterviewEngine(llm=FakeLLM())))

    create_res = client.post(
        "/api/sessions",
        files={"resume_file": ("resume.md", b"Python and FastAPI developer.", "text/markdown")},
        data={
            "job_description": "Need Python, FastAPI, and Docker.",
            "round_type": "technical",
            "target_role": "Backend AI Engineer",
            "max_questions": "2",
        },
    )
    assert create_res.status_code == 200
    session = create_res.json()
    session_id = session["session_id"]
    assert len(session["turns"]) == 1
    assert session["turns"][0]["topic"] == "docker"

    answer_res = client.post(
        f"/api/sessions/{session_id}/answer",
        json={"answer": "I write multi-stage Dockerfiles to keep images slim."},
    )
    assert answer_res.status_code == 200
    body = answer_res.json()
    assert body["evaluation"]["clarity_score"] == 4
    assert len(body["state"]["turns"]) == 2

    report_res = client.get(f"/api/sessions/{session_id}/report")
    assert report_res.status_code == 200
    assert "AI Interview Coach Scorecard" in report_res.text


def test_api_rejects_bad_file_and_missing_session():
    client = TestClient(create_app(engine=InterviewEngine(llm=FakeLLM())))

    bad_upload = client.post(
        "/api/sessions",
        files={"resume_file": ("malware.exe", b"nope", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    missing = client.get("/api/sessions/doesnotexist")
    assert missing.status_code == 404