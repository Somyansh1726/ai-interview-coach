import uuid

from ai_interview_coach.llm import OllamaClient
from ai_interview_coach.parser import compute_skill_gap
from ai_interview_coach.schemas import (
    AnswerEvaluation,
    GapAnalysis,
    InterviewRound,
    InterviewSessionState,
    InterviewTurn,
)

ROUND_PERSONAS: dict[InterviewRound, str] = {
    "technical": (
        "You are a sharp senior engineer conducting a technical interview. "
        "Focus on architecture, trade-offs, debugging, and concrete implementation details."
    ),
    "behavioral": (
        "You are a hiring manager conducting a behavioral interview. "
        "Focus on STAR stories (Situation, Task, Action, Result), ownership, and teamwork."
    ),
    "system_design": (
        "You are a staff engineer conducting a system design interview. "
        "Focus on scalability, data modeling, bottlenecks, failure modes, and trade-offs."
    ),
}

DEFAULT_TOPICS: dict[InterviewRound, list[str]] = {
    "technical": ["core projects", "debugging", "testing & reliability", "API design"],
    "behavioral": ["project ownership", "handling conflict", "tight deadlines", "learning from failure"],
    "system_design": ["architecture overview", "data modeling", "scaling bottlenecks", "reliability & tradeoffs"],
}


def _pace_instruction(pace: int) -> str:
    if pace <= 2:
        return "Keep the tone relaxed and ask a thoughtful, open-ended question."
    if pace == 3:
        return "Ask one clear, balanced interview question."
    return "Rapid-fire round: keep your question crisp and under 25 words."


def _stress_config(stress: int) -> tuple[float, str]:
    """Return (followup_score_threshold, grading_tone_instruction)."""
    if stress <= 2:
        return (
            3.5,
            "Keep feedback constructive, supportive, and encouraging while staying honest.",
        )
    if stress == 3:
        return (
            4.0,
            "Grade honestly and directly like a realistic hiring loop.",
        )
    return (
        4.5,
        "High-pressure loop: push back hard on vague phrasing, missing metrics, or hand-waving.",
    )


def build_focus_topics(
    matched_skills: list[str],
    missing_skills: list[str],
    round_type: InterviewRound,
) -> list[str]:
    """Build an ordered list of interview topics prioritizing JD gaps, then strengths."""
    topics: list[str] = []
    for item in missing_skills + matched_skills + DEFAULT_TOPICS[round_type]:
        if item not in topics:
            topics.append(item)
    return topics


class InterviewEngine:
    """Stateful multi-turn interview orchestrator backed by OllamaClient."""

    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    def start_session(
        self,
        resume_text: str = "",
        job_description: str = "",
        round_type: InterviewRound = "technical",
        target_role: str = "Software / AI Engineer",
        max_questions: int = 6,
        pace: int = 1,
        stress: int = 3,
    ) -> InterviewSessionState:
        """Analyze resume vs. JD and create a new session with the opening question."""
        matched, missing = compute_skill_gap(resume_text, job_description)
        focus_topics = build_focus_topics(matched, missing, round_type)

        state = InterviewSessionState(
            session_id=uuid.uuid4().hex[:8],
            round_type=round_type,
            target_role=target_role.strip() or "Software / AI Engineer",
            resume_text=resume_text,
            job_description=job_description,
            gap_analysis=GapAnalysis(
                matched_skills=matched,
                missing_or_weak_areas=missing,
                focus_topics=focus_topics,
            ),
            max_questions=max_questions,
            pace=pace,
            stress=stress,
        )

        first_topic = focus_topics[0]
        first_question = self._generate_question(state, topic=first_topic, is_followup=False)
        state.turns.append(
            InterviewTurn(
                turn_number=1,
                topic=first_topic,
                is_followup=False,
                question=first_question,
            )
        )
        return state

    def submit_answer(
        self,
        state: InterviewSessionState,
        user_answer: str,
    ) -> tuple[InterviewSessionState, AnswerEvaluation]:
        """Score the latest answer and either ask a follow-up, advance topic, or finish.

        Operates on a deep copy so an LLM failure never leaves the caller's state half-updated.
        """
        if state.completed:
            raise ValueError("Interview session is already completed.")
        if not state.turns:
            raise ValueError("Interview session has no active question.")

        cleaned_answer = user_answer.strip()
        if not cleaned_answer:
            raise ValueError("Answer cannot be empty.")

        working_state = state.model_copy(deep=True)
        current_turn = working_state.turns[-1]
        current_turn.user_answer = cleaned_answer

        evaluation = self._evaluate_answer(working_state, current_turn)
        current_turn.evaluation = evaluation

        if len(working_state.turns) >= working_state.max_questions:
            working_state.completed = True
            return working_state, evaluation

        followup_threshold, _ = _stress_config(working_state.stress)
        should_followup = (not current_turn.is_followup) and (
            evaluation.average_score < followup_threshold
        )

        if should_followup:
            next_topic = current_turn.topic
            is_followup = True
        else:
            next_topic = self._pick_next_topic(working_state)
            is_followup = False

        next_question = self._generate_question(
            working_state,
            topic=next_topic,
            is_followup=is_followup,
            previous_turn=current_turn if is_followup else None,
        )
        working_state.turns.append(
            InterviewTurn(
                turn_number=len(working_state.turns) + 1,
                topic=next_topic,
                is_followup=is_followup,
                question=next_question,
            )
        )
        return working_state, evaluation

    def _pick_next_topic(self, state: InterviewSessionState) -> str:
        """Pick the next unused focus topic, cycling safely if all were covered."""
        used_topics = {turn.topic for turn in state.turns}
        for topic in state.gap_analysis.focus_topics:
            if topic not in used_topics:
                return topic
        topics = state.gap_analysis.focus_topics or DEFAULT_TOPICS[state.round_type]
        return topics[len(state.turns) % len(topics)]

    def _generate_question(
        self,
        state: InterviewSessionState,
        topic: str,
        is_followup: bool,
        previous_turn: InterviewTurn | None = None,
    ) -> str:
        _, stress_tone = _stress_config(state.stress)
        system_prompt = (
            f"{ROUND_PERSONAS[state.round_type]} "
            f"Target role: {state.target_role}. "
            f"{_pace_instruction(state.pace)} "
            f"{stress_tone} "
            "Ask ONE concise, direct interview question. Do not include greetings, preamble, or numbering."
        )

        resume_snippet = state.resume_text[:5000] if state.resume_text else "No resume uploaded."
        jd_snippet = state.job_description[:2000].strip()
        jd_block = f"Job description excerpt:\n{jd_snippet}\n\n" if jd_snippet else ""

        if is_followup and previous_turn is not None:
            user_prompt = (
                f"{jd_block}"
                f"Topic: {topic}\n"
                f"Previous question: {previous_turn.question}\n"
                f"Candidate answer: {previous_turn.user_answer}\n\n"
                "Ask ONE targeted follow-up question that digs deeper into what was vague or missing."
            )
        else:
            asked = [t.question for t in state.turns]
            asked_block = "\n".join(f"- {q}" for q in asked) if asked else "None yet."
            user_prompt = (
                f"Resume excerpt:\n{resume_snippet}\n\n"
                f"{jd_block}"
                f"Focus topic for this question: {topic}\n"
                f"Already asked:\n{asked_block}\n\n"
                "Ask ONE sharp interview question tailored to this candidate and topic."
            )

        raw = self.llm.generate_text(system_prompt, user_prompt, temperature=0.3)
        return raw.strip().strip('"').strip("'")

    def _evaluate_answer(
        self,
        state: InterviewSessionState,
        turn: InterviewTurn,
    ) -> AnswerEvaluation:
        _, stress_tone = _stress_config(state.stress)
        system_prompt = (
            f"{ROUND_PERSONAS[state.round_type]} "
            "Grade the candidate's answer strictly from 1 to 5 on clarity, technical depth, and concrete impact. "
            f"{stress_tone} "
            "Return valid JSON matching the schema."
        )
        jd_snippet = state.job_description[:2000].strip()
        jd_line = f"Job description context: {jd_snippet}\n" if jd_snippet else ""
        user_prompt = (
            f"Target role: {state.target_role}\n"
            f"{jd_line}"
            f"Topic: {turn.topic}\n"
            f"Question: {turn.question}\n"
            f"Candidate answer: {turn.user_answer}\n"
        )
        return self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AnswerEvaluation,
        )


def build_markdown_report(state: InterviewSessionState) -> str:
    """Export a clean Markdown interview scorecard from a session state."""
    scored_turns = [t for t in state.turns if t.evaluation is not None]
    overall = (
        round(sum(t.evaluation.average_score for t in scored_turns) / len(scored_turns), 2)
        if scored_turns
        else 0.0
    )
    round_label = state.round_type.replace("_", " ").title()

    lines = [
        f"# Parley Interview Scorecard ({state.target_role})",
        "",
        f"- **Session ID:** `{state.session_id}`",
        f"- **Round:** {round_label}",
        f"- **Pace / Stress:** {state.pace}/5 | {state.stress}/5",
        f"- **Overall Average Score:** {overall} / 5.0",
        f"- **Matched Skills:** {', '.join(state.gap_analysis.matched_skills) or 'None detected'}",
        f"- **Missing / Gap Areas:** {', '.join(state.gap_analysis.missing_or_weak_areas) or 'None detected'}",
        "",
        "---",
        "",
    ]

    for turn in state.turns:
        tag = "Follow-up" if turn.is_followup else "Question"
        lines.append(f"## Turn {turn.turn_number} ({tag} — {turn.topic})")
        lines.append(f"**Q:** {turn.question}")
        lines.append("")
        lines.append(f"**Your Answer:** {turn.user_answer or '_Not answered_'}")
        lines.append("")

        if turn.evaluation:
            ev = turn.evaluation
            lines.append(
                f"**Scores:** Clarity `{ev.clarity_score}/5` | "
                f"Depth `{ev.technical_depth_score}/5` | "
                f"Impact `{ev.impact_score}/5` | "
                f"Avg `{ev.average_score}/5`"
            )
            if ev.strengths:
                lines.append(f"- **Strengths:** {'; '.join(ev.strengths)}")
            if ev.improvements:
                lines.append(f"- **Improvements:** {'; '.join(ev.improvements)}")
            if ev.stronger_answer_example:
                lines.append(f"- **Stronger Example:** {ev.stronger_answer_example}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"