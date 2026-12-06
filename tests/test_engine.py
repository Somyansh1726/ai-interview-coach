import pytest

from ai_interview_coach.engine import InterviewEngine, build_markdown_report
from ai_interview_coach.schemas import AnswerEvaluation


class FakeLLM:
    def __init__(self, questions: list[str], evaluations: list[AnswerEvaluation]) -> None:
        self._questions = iter(questions)
        self._evaluations = iter(evaluations)

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        return next(self._questions)

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model, **kwargs):
        return next(self._evaluations)


def test_engine_triggers_followup_on_weak_answer_then_advances_topic():
    fake_llm = FakeLLM(
        questions=[
            "How would you containerize a FastAPI app with Docker?",
            "Can you walk me through a multi-stage Dockerfile specifically?",
            "Tell me about a Python project you built.",
        ],
        evaluations=[
            # Score < 4.0 -> triggers follow-up on same topic ("docker")
            AnswerEvaluation(clarity_score=2, technical_depth_score=2, impact_score=2),
            # Already a follow-up -> MUST move to next topic even if score is still low
            AnswerEvaluation(clarity_score=3, technical_depth_score=3, impact_score=3),
        ],
    )
    engine = InterviewEngine(llm=fake_llm)

    state = engine.start_session(
        resume_text="Built Python and FastAPI APIs.",
        job_description="Need Python, FastAPI, and Docker.",
        max_questions=3,
    )
    assert len(state.turns) == 1
    assert state.turns[0].topic == "docker"  # JD gap prioritized first
    assert state.turns[0].is_followup is False

    state, eval1 = engine.submit_answer(state, "I put Python in a container.")
    assert eval1.average_score == 2.0
    assert len(state.turns) == 2
    assert state.turns[1].topic == "docker"
    assert state.turns[1].is_followup is True

    state, _ = engine.submit_answer(state, "Use a builder stage then copy the venv.")
    assert len(state.turns) == 3
    assert state.turns[2].topic != "docker"
    assert state.turns[2].is_followup is False


def test_engine_advances_immediately_on_strong_answer_and_completes():
    fake_llm = FakeLLM(
        questions=["Q1 on python", "Q2 on fastapi"],
        evaluations=[
            AnswerEvaluation(clarity_score=5, technical_depth_score=4, impact_score=5),
            AnswerEvaluation(clarity_score=4, technical_depth_score=4, impact_score=4),
        ],
    )
    engine = InterviewEngine(llm=fake_llm)
    state = engine.start_session(
        resume_text="Python and FastAPI developer.",
        job_description="Python and FastAPI",
        max_questions=2,
    )

    state, _ = engine.submit_answer(state, "Strong detailed answer with metrics.")
    assert state.turns[1].is_followup is False
    assert state.completed is False

    state, _ = engine.submit_answer(state, "Another strong answer.")
    assert state.completed is True

    with pytest.raises(ValueError, match="already completed"):
        engine.submit_answer(state, "One more")

    report = build_markdown_report(state)
    assert "Overall Average Score" in report
    assert "Q1 on python" in report