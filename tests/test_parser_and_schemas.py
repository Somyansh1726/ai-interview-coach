import pytest
from pydantic import ValidationError

from ai_interview_coach.parser import (
    compute_skill_gap,
    extract_resume_text,
    normalize_text,
)
from ai_interview_coach.schemas import AnswerEvaluation


def test_normalize_text_collapses_whitespace_and_truncates():
    raw = "Python    Developer\n\n\n\nBuilt   ERP   system"
    assert normalize_text(raw) == "Python Developer\n\nBuilt ERP system"

    long_text = "a" * 200
    truncated = normalize_text(long_text, max_chars=50)
    assert truncated.endswith("...[truncated]")


def test_extract_resume_text_reads_markdown_and_cp1252_and_rejects_bad_files(tmp_path):
    md_file = tmp_path / "resume.md"
    md_file.write_text("# Somyansh\nBuilt Python FastAPI & CrewAI agents.", encoding="utf-8")
    assert "CrewAI" in extract_resume_text(md_file)

    win_file = tmp_path / "resume.txt"
    win_file.write_bytes(b"Senior \x93Python\x94 developer")
    extracted = extract_resume_text(win_file)
    assert "Python" in extracted

    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf")
    with pytest.raises(ValueError, match="Could not read PDF"):
        extract_resume_text(corrupt_pdf)

    bad_file = tmp_path / "resume.exe"
    bad_file.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported resume format"):
        extract_resume_text(bad_file)


def test_compute_skill_gap_avoids_rest_and_go_false_positives():
    resume = "I am the go-to person supporting the rest of the team with Python and FastAPI."
    jd = "Looking for Python, FastAPI, Docker, REST API, and Golang."
    matched, missing = compute_skill_gap(resume, jd)

    assert matched == ["fastapi", "python"]
    assert missing == ["docker", "golang", "rest api"]


def test_answer_evaluation_validates_bounds_and_serializes_average_score():
    eval_obj = AnswerEvaluation(
        clarity_score=4,
        technical_depth_score=5,
        impact_score=3,
    )
    assert eval_obj.average_score == 4.0
    assert eval_obj.model_dump()["average_score"] == 4.0
    assert "average_score" not in AnswerEvaluation.model_json_schema()["properties"]

    with pytest.raises(ValidationError):
        AnswerEvaluation(clarity_score=6, technical_depth_score=4, impact_score=4)