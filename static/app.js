const state = {
    questionsCount: 6,
    pace: 1,
    stress: 3,
    roundType: "technical",
    resumeFile: null,
    reelAngle: 0,
    stepAccumulator: 0,
    currentView: "setup",
    session: null,
  };
  
  const MIN_QUESTIONS = 3;
  const MAX_QUESTIONS = 12;
  
  // View containers & navbar
  const views = {
    setup: document.getElementById("view-setup"),
    interview: document.getElementById("view-interview"),
    scorecard: document.getElementById("view-scorecard"),
  };
  const stageIndicator = document.getElementById("stage-indicator");
  const newSessionBtn = document.getElementById("new-session-btn");
  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const errorDismiss = document.getElementById("error-dismiss");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const ollamaStatus = document.getElementById("ollama-status");
  const footerModel = document.getElementById("footer-model");
  
  // View 1: Setup elements
  const reelWrapper = document.getElementById("tape-reel");
  const reelRotor = document.getElementById("reel-rotor");
  const questionCounter = document.getElementById("question-counter");
  const paceSlider = document.getElementById("pace-slider");
  const stressSlider = document.getElementById("stress-slider");
  const estSession = document.getElementById("est-session");
  const dropzone = document.getElementById("dropzone");
  const resumeInput = document.getElementById("resume-input");
  const dropzoneText = document.getElementById("dropzone-text");
  const clearFileBtn = document.getElementById("clear-file-btn");
  const typeButtons = document.querySelectorAll(".type-btn");
  const setupForm = document.getElementById("setup-form");
  const targetRoleInput = document.getElementById("target-role");
  const jobDescInput = document.getElementById("job-description");
  const startBtn = document.getElementById("start-btn");
  
  // View 2: Interview elements
  const roomRound = document.getElementById("room-round");
  const roomRole = document.getElementById("room-role");
  const roomReelRotor = document.getElementById("room-reel-rotor");
  const reelStateLabel = document.getElementById("reel-state-label");
  const roomMatchedSkills = document.getElementById("room-matched-skills");
  const roomMissingSkills = document.getElementById("room-missing-skills");
  const roomProgress = document.getElementById("room-progress");
  const roomPace = document.getElementById("room-pace");
  const roomStress = document.getElementById("room-stress");
  const roomSessionId = document.getElementById("room-session-id");
  const lastFeedbackCard = document.getElementById("last-feedback-card");
  const lastScoreBadge = document.getElementById("last-score-badge");
  const lastFeedbackTip = document.getElementById("last-feedback-tip");
  const topicBadge = document.getElementById("topic-badge");
  const followupBadge = document.getElementById("followup-badge");
  const questionText = document.getElementById("question-text");
  const answerForm = document.getElementById("answer-form");
  const answerInput = document.getElementById("answer-input");
  const submitAnswerBtn = document.getElementById("submit-answer-btn");
  
  // View 3: Scorecard elements
  const scorecardRole = document.getElementById("scorecard-role");
  const scorecardMeta = document.getElementById("scorecard-meta");
  const overallScore = document.getElementById("overall-score");
  const downloadReportBtn = document.getElementById("download-report-btn");
  const scorecardNewBtn = document.getElementById("scorecard-new-btn");
  const turnsBreakdown = document.getElementById("turns-breakdown");
  
  /* ==================== HELPERS ==================== */
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  
  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("is-hidden");
  }
  
  function hideError() {
    errorBanner.classList.add("is-hidden");
  }
  
  function showView(name) {
    state.currentView = name;
    Object.entries(views).forEach(([key, el]) => {
      el.classList.toggle("is-hidden", key !== name);
    });
  
    const labels = {
      setup: "( 01 / SETUP )",
      interview: "( 02 / INTERVIEW )",
      scorecard: "( 03 / SCORECARD )",
    };
    stageIndicator.textContent = labels[name];
    newSessionBtn.classList.toggle("is-hidden", name === "setup");
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  
  function resetApp() {
    state.session = null;
    state.resumeFile = null;
    state.roundType = "technical";
    setupForm.reset();
    paceSlider.value = String(state.pace);
    stressSlider.value = String(state.stress);
    updateFileUI();
    setActiveRound("technical");
    lastFeedbackCard.classList.add("is-hidden");
    hideError();
    updateReadouts();
    showView("setup");
  }
  
  /* ==================== VIEW 1: SETUP LOGIC ==================== */
  function updateReadouts() {
    const padded = String(state.questionsCount).padStart(2, "0");
    questionCounter.textContent = `01 / ${padded}`;
  
    // Pace 1 = relaxed (~2.0 min/q), Pace 5 = rapid (~1.0 min/q)
    const minsPerQuestion = 2.25 - state.pace * 0.25;
    const totalMins = Math.max(3, Math.round(state.questionsCount * minsPerQuestion));
    estSession.textContent = `EST. SESSION: ~${totalMins} MIN`;
  }
  
  function setQuestionsCount(nextValue) {
    state.questionsCount = Math.min(MAX_QUESTIONS, Math.max(MIN_QUESTIONS, nextValue));
    updateReadouts();
  }
  
  let isDragging = false;
  let lastPointerAngle = 0;
  
  function getAngleFromCenter(clientX, clientY) {
    const rect = reelWrapper.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    return Math.atan2(clientY - cy, clientX - cx) * (180 / Math.PI);
  }
  
  function rotateReelBy(deltaDeg) {
    state.reelAngle += deltaDeg;
    reelRotor.style.transform = `rotate(${state.reelAngle}deg)`;
  
    state.stepAccumulator += deltaDeg;
    if (Math.abs(state.stepAccumulator) >= 40) {
      const steps = Math.trunc(state.stepAccumulator / 40);
      state.stepAccumulator -= steps * 40;
      setQuestionsCount(state.questionsCount + steps);
    }
  }
  
  reelWrapper.addEventListener("pointerdown", (e) => {
    isDragging = true;
    reelWrapper.setPointerCapture(e.pointerId);
    lastPointerAngle = getAngleFromCenter(e.clientX, e.clientY);
  });
  
  reelWrapper.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    const currentAngle = getAngleFromCenter(e.clientX, e.clientY);
    let delta = currentAngle - lastPointerAngle;
    if (delta > 180) delta -= 360;
    if (delta < -180) delta += 360;
    lastPointerAngle = currentAngle;
    rotateReelBy(delta);
  });
  
  reelWrapper.addEventListener("pointerup", () => {
    isDragging = false;
  });
  
  reelWrapper.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      rotateReelBy(e.deltaY > 0 ? -40 : 40);
    },
    { passive: false }
  );
  
  questionCounter.addEventListener("click", () => {
    const next = state.questionsCount >= MAX_QUESTIONS ? MIN_QUESTIONS : state.questionsCount + 1;
    rotateReelBy(40);
    setQuestionsCount(next);
  });
  
  paceSlider.addEventListener("input", (e) => {
    state.pace = Number(e.target.value);
    updateReadouts();
  });
  
  stressSlider.addEventListener("input", (e) => {
    state.stress = Number(e.target.value);
  });
  
  function setActiveRound(roundValue) {
    state.roundType = roundValue;
    typeButtons.forEach((b) => {
      const active = b.dataset.round === roundValue;
      b.classList.toggle("is-active", active);
      const existingDot = b.querySelector(".active-dot");
      if (active && !existingDot) {
        const dot = document.createElement("span");
        dot.className = "active-dot";
        b.prepend(dot);
      } else if (!active && existingDot) {
        existingDot.remove();
      }
    });
  }
  
  typeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setActiveRound(btn.dataset.round));
  });
  
  function updateFileUI() {
    if (state.resumeFile) {
      const sizeKb = (state.resumeFile.size / 1024).toFixed(1);
      dropzoneText.innerHTML = `Loaded: <strong>${escapeHtml(state.resumeFile.name)}</strong> (${sizeKb} KB)`;
      clearFileBtn.classList.remove("is-hidden");
    } else {
      dropzoneText.innerHTML = `Drop PDF / TXT resume here, or <strong>browse</strong>`;
      clearFileBtn.classList.add("is-hidden");
      resumeInput.value = "";
    }
  }
  
  function handleFile(file) {
    if (!file) return;
    state.resumeFile = file;
    updateFileUI();
  }
  
  dropzone.addEventListener("click", () => resumeInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      resumeInput.click();
    }
  });
  resumeInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  clearFileBtn.addEventListener("click", () => {
    state.resumeFile = null;
    updateFileUI();
  });
  
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    handleFile(e.dataTransfer.files[0]);
  });
  
  /* ==================== OLLAMA HEALTH CHECK ==================== */
  async function checkOllamaHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.model) {
        footerModel.textContent = `MODEL: ${data.model}`;
      }
      statusDot.classList.remove("is-online", "is-offline");
      if (data.ollama_online && data.model_ready) {
        statusDot.classList.add("is-online");
        statusText.textContent = "LOCAL · OLLAMA · 127.0.0.1:8000";
        ollamaStatus.title = `Ollama online · ${data.model} ready`;
      } else if (data.ollama_online) {
        statusText.textContent = "MODEL MISSING · OLLAMA · 127.0.0.1:8000";
        ollamaStatus.title = `Ollama online, pull '${data.model}' first`;
      } else {
        statusDot.classList.add("is-offline");
        statusText.textContent = "OFFLINE · START OLLAMA · 127.0.0.1:8000";
        ollamaStatus.title = "Run 'ollama serve' to connect local model";
      }
    } catch {
      statusDot.classList.remove("is-online");
      statusDot.classList.add("is-offline");
      statusText.textContent = "API UNREACHABLE · 127.0.0.1:8000";
    }
  }
  
  /* ==================== START SESSION ==================== */
  async function startInterview() {
    hideError();
    startBtn.disabled = true;
    startBtn.textContent = "Analyzing & Generating Q1...";
    reelRotor.classList.add("is-spinning");
  
    try {
      const formData = new FormData();
      formData.append("round_type", state.roundType);
      formData.append("target_role", targetRoleInput.value);
      formData.append("job_description", jobDescInput.value);
      formData.append("max_questions", String(state.questionsCount));
      formData.append("pace", String(state.pace));
      formData.append("stress", String(state.stress));
      if (state.resumeFile) {
        formData.append("resume_file", state.resumeFile);
      }
  
      const res = await fetch("/api/sessions", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to start interview session.");
  
      state.session = data;
      renderInterviewRoom(state.session);
      showView("interview");
      answerInput.focus();
    } catch (err) {
      showError(err.message || "Could not start session. Check Ollama and uvicorn.");
    } finally {
      startBtn.disabled = false;
      startBtn.innerHTML = "Start Interview Session &rarr;";
      reelRotor.classList.remove("is-spinning");
    }
  }
  
  setupForm.addEventListener("submit", (e) => {
    e.preventDefault();
    startInterview();
  });
  
  /* ==================== VIEW 2: INTERVIEW ROOM ==================== */
  function renderSkills(container, skills, isGap) {
    if (!skills || skills.length === 0) {
      container.innerHTML = `<span class="skill-empty">None detected</span>`;
      return;
    }
    const cls = isGap ? "skill-pill is-gap" : "skill-pill";
    container.innerHTML = skills
      .map((s) => `<span class="${cls}">${escapeHtml(s)}</span>`)
      .join("");
  }
  
  function renderInterviewRoom(session, lastEval = null) {
    const turn = session.turns[session.turns.length - 1];
    const roundLabel = session.round_type.replace("_", " ").toUpperCase();
    roomRound.textContent = `${roundLabel} ROUND`;
    roomRole.textContent = session.target_role;
    roomProgress.textContent = `${String(turn.turn_number).padStart(2, "0")} / ${String(session.max_questions).padStart(2, "0")}`;
    roomPace.textContent = `${session.pace} / 5`;
    roomStress.textContent = `${session.stress} / 5`;
    roomSessionId.textContent = `SESSION: #${session.session_id}`;
  
    renderSkills(roomMatchedSkills, session.gap_analysis.matched_skills, false);
    renderSkills(roomMissingSkills, session.gap_analysis.missing_or_weak_areas, true);
  
    topicBadge.textContent = `TOPIC: ${turn.topic}`;
    followupBadge.classList.toggle("is-hidden", !turn.is_followup);
    questionText.textContent = turn.question;
    answerInput.value = "";
  
    if (lastEval) {
      lastScoreBadge.textContent = `${Number(lastEval.average_score).toFixed(1)} / 5.0`;
      const tip =
        (lastEval.improvements && lastEval.improvements[0]) ||
        (lastEval.strengths && lastEval.strengths[0]) ||
        "Answer logged.";
      lastFeedbackTip.textContent = tip;
      lastFeedbackCard.classList.remove("is-hidden");
    } else {
      lastFeedbackCard.classList.add("is-hidden");
    }
  }
  
  async function submitAnswer() {
    hideError();
    const answer = answerInput.value.trim();
    if (!answer || !state.session) return;
  
    submitAnswerBtn.disabled = true;
    submitAnswerBtn.textContent = "Grading & Thinking...";
    roomReelRotor.classList.add("is-spinning");
    reelStateLabel.textContent = "EVALUATING RESPONSE...";
  
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/answer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to evaluate answer.");
  
      state.session = data.state;
      if (state.session.completed) {
        renderScorecard(state.session);
        showView("scorecard");
      } else {
        renderInterviewRoom(state.session, data.evaluation);
        answerInput.focus();
      }
    } catch (err) {
      showError(err.message || "Could not submit answer.");
    } finally {
      submitAnswerBtn.disabled = false;
      submitAnswerBtn.innerHTML = "Submit Answer &rarr;";
      roomReelRotor.classList.remove("is-spinning");
      reelStateLabel.textContent = "AWAITING ANSWER";
    }
  }
  
  answerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitAnswer();
  });
  
  /* ==================== VIEW 3: SCORECARD ==================== */
  function renderScorecard(session) {
    const scored = session.turns.filter((t) => t.evaluation);
    const overall = scored.length
      ? (
          scored.reduce((sum, t) => sum + Number(t.evaluation.average_score), 0) /
          scored.length
        ).toFixed(2)
      : "0.00";
  
    const roundLabel = session.round_type.replace("_", " ").toUpperCase();
    scorecardRole.textContent = session.target_role;
    scorecardMeta.textContent = `${roundLabel} · ${scored.length} TURNS · PACE ${session.pace}/5 · STRESS ${session.stress}/5 · #${session.session_id}`;
    overallScore.textContent = `${overall} / 5.0`;
    downloadReportBtn.href = `/api/sessions/${session.session_id}/report`;
  
    turnsBreakdown.innerHTML = scored
      .map((turn) => {
        const ev = turn.evaluation;
        const strengths =
          (ev.strengths || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("") ||
          "<li>None noted</li>";
        const improvements =
          (ev.improvements || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("") ||
          "<li>None noted</li>";
  
        return `
          <article class="turn-card">
            <div class="turn-card-head">
              <div class="badge-row">
                <span class="tag-pill">Q${turn.turn_number}</span>
                <span class="tag-pill">${escapeHtml(turn.topic)}</span>
                ${turn.is_followup ? `<span class="tag-pill tag-followup">FOLLOW-UP</span>` : ""}
              </div>
              <div class="turn-scores">
                <span>CLARITY ${ev.clarity_score}/5</span>
                <span>DEPTH ${ev.technical_depth_score}/5</span>
                <span>IMPACT ${ev.impact_score}/5</span>
                <span>AVG ${Number(ev.average_score).toFixed(1)}/5</span>
              </div>
            </div>
            <div class="turn-card-body">
              <p class="turn-question">${escapeHtml(turn.question)}</p>
              <div class="turn-compare-grid">
                <div class="compare-box">
                  <span class="field-label">YOUR ANSWER</span>
                  <p class="compare-text">${escapeHtml(turn.user_answer)}</p>
                </div>
                <div class="compare-box is-example">
                  <span class="field-label">STRONGER EXAMPLE</span>
                  <p class="compare-text">${escapeHtml(ev.stronger_answer_example || "No example provided.")}</p>
                </div>
              </div>
              <div class="turn-lists-grid">
                <div>
                  <span class="field-label">STRENGTHS</span>
                  <ul>${strengths}</ul>
                </div>
                <div>
                  <span class="field-label">TO IMPROVE</span>
                  <ul>${improvements}</ul>
                </div>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }
  
  /* ==================== GLOBAL EVENTS ==================== */
  errorDismiss.addEventListener("click", hideError);
  newSessionBtn.addEventListener("click", resetApp);
  scorecardNewBtn.addEventListener("click", resetApp);
  
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      if (state.currentView === "setup" && !startBtn.disabled) {
        e.preventDefault();
        startInterview();
      } else if (state.currentView === "interview" && !submitAnswerBtn.disabled) {
        e.preventDefault();
        submitAnswer();
      }
    }
  });
  
  // Boot
  updateReadouts();
  checkOllamaHealth();