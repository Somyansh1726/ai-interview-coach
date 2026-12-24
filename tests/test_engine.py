import pytest

from ai_interview_coach.engine import InterviewEngine, build_markdown_report
from ai_interview_coach.llm import LLMUnavailableError
from ai_interview_coach.schemas import AnswerEvaluation


class FakeLLM:
    def __init__(self, questions: list[str], evaluations: list[AnswerEvaluation]) -> None:
        self._questions = iter(questions)
        self._evaluations = iter(evaluations)

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        return next(self._questions)

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model, **kwargs):
        return next(self._evaluations)


def test_engine_triggers_followup_then_advances_and_respects_stress():
    fake_llm = FakeLLM(
        questions=[
            "How would you containerize a FastAPI app with Docker?",
            "Walk me through a multi-stage Dockerfile specifically.",
            "Tell me about a Python project you built.",
        ],
        evaluations=[
            # Score 4.0 is NOT enough when stress=5 (threshold 4.5) -> triggers follow-up
            AnswerEvaluation(clarity_score=4, technical_depth_score=4, impact_score=4),
            # Already a follow-up -> MUST move on
            AnswerEvaluation(clarity_score=2, technical_depth_score=2, impact_score=2),
        ],
    )
    engine = InterviewEngine(llm=fake_llm)

    state = engine.start_session(
        resume_text="Built Python and FastAPI APIs.",
        job_description="Need Python, FastAPI, and Docker.",
        round_type="system_design",
        max_questions=3,
        pace=4,
        stress=5,
    )
    assert state.turns[0].topic == "docker"

    state, eval1 = engine.submit_answer(state, "I write Dockerfiles.")
    assert eval1.average_score == 4.0
    assert state.turns[1].topic == "docker"
    assert state.turns[1].is_followup is True

    state, _ = engine.submit_answer(state, "Use a builder stage.")
    assert state.turns[2].topic != "docker"
    assert state.turns[2].is_followup is False


def test_engine_does_not_mutate_state_when_llm_fails():
    class FailingLLM:
        def generate_text(self, *args, **kwargs):
            return "First question?"

        def generate_structured(self, *args, **kwargs):
            raise LLMUnavailableError("Ollama offline")

    engine = InterviewEngine(llm=FailingLLM())
    state = engine.start_session(target_role="UI/UX Designer", max_questions=2)

    with pytest.raises(LLMUnavailableError):
        engine.submit_answer(state, "My answer")

    assert state.turns[0].user_answer == ""
    assert state.turns[0].evaluation is None


def test_engine_completes_and_builds_report():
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
        round_type="system_design",
        max_questions=2,
    )

    state, _ = engine.submit_answer(state, "Strong answer.")
    state, _ = engine.submit_answer(state, "Another strong answer.")
    assert state.completed is True

    with pytest.raises(ValueError, match="already completed"):
        engine.submit_answer(state, "One more")

    report = build_markdown_report(state)
    assert "Parley Interview Scorecard" in report
    assert "System Design" in report
    assert "Overall Average Score" in report