import pytest

from ai_interview_coach.llm import OllamaClient, strip_code_fences
from ai_interview_coach.schemas import AnswerEvaluation


def test_strip_code_fences_removes_json_wrapper():
    raw = '```json\n{"clarity_score": 4}\n```'
    assert strip_code_fences(raw) == '{"clarity_score": 4}'


def test_generate_structured_valid_first_try():
    def fake_chat(**kwargs):
        return {
            "message": {
                "content": (
                    '{"clarity_score": 4, "technical_depth_score": 5, '
                    '"impact_score": 4, "strengths": ["Clear structure"], '
                    '"improvements": ["Add metrics"], '
                    '"stronger_answer_example": "Reduced latency by 30%."}'
                )
            }
        }

    client = OllamaClient(chat_fn=fake_chat)
    result = client.generate_structured("sys", "user", AnswerEvaluation)

    assert result.technical_depth_score == 5
    assert result.average_score == 4.33


def test_generate_structured_retries_and_recovers():
    replies = iter(
        [
            # 1st reply fails Pydantic validation (clarity_score=99 is out of 1..5)
            {"message": {"content": '{"clarity_score": 99, "technical_depth_score": 4, "impact_score": 4}'}},
            # 2nd reply fixes it
            {"message": {"content": '{"clarity_score": 4, "technical_depth_score": 4, "impact_score": 4}'}},
        ]
    )

    client = OllamaClient(chat_fn=lambda **kwargs: next(replies))
    result = client.generate_structured("sys", "user", AnswerEvaluation, max_retries=1)

    assert result.clarity_score == 4


def test_generate_structured_raises_when_retries_exhausted():
    client = OllamaClient(chat_fn=lambda **kwargs: {"message": {"content": "not json"}})

    with pytest.raises(ValueError, match="AnswerEvaluation"):
        client.generate_structured("sys", "user", AnswerEvaluation, max_retries=1)