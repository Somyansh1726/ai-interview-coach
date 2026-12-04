from typing import Literal
from pydantic import BaseModel, Field


InterviewRound = Literal["technical", "behavioral", "recruiter"]


class ResumeSummary(BaseModel):
    candidate_name: str = Field(default="Candidate")
    skills: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    experience_highlights: list[str] = Field(default_factory=list)
    raw_text_length: int = Field(ge=0, default=0)


class GapAnalysis(BaseModel):
    matched_skills: list[str] = Field(default_factory=list)
    missing_or_weak_areas: list[str] = Field(default_factory=list)
    focus_topics: list[str] = Field(default_factory=list)


class AnswerEvaluation(BaseModel):
    clarity_score: int = Field(ge=1, le=5)
    technical_depth_score: int = Field(ge=1, le=5)
    impact_score: int = Field(ge=1, le=5)
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    stronger_answer_example: str = Field(default="")

    @property
    def average_score(self) -> float:
        return round(
            (self.clarity_score + self.technical_depth_score + self.impact_score) / 3,
            2,
        )


class InterviewTurn(BaseModel):
    turn_number: int = Field(ge=1)
    topic: str
    is_followup: bool = False
    question: str
    user_answer: str = ""
    evaluation: AnswerEvaluation | None = None


class InterviewSessionState(BaseModel):
    session_id: str
    round_type: InterviewRound = "technical"
    target_role: str = "Software / AI Engineer"
    resume_text: str
    job_description: str = ""
    gap_analysis: GapAnalysis = Field(default_factory=GapAnalysis)
    turns: list[InterviewTurn] = Field(default_factory=list)
    max_questions: int = Field(ge=1, le=12, default=6)
    completed: bool = False