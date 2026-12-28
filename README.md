# Parley — Offline AI Interview Coach

A local-first, full-stack mock interview console powered by **FastAPI**, **Pydantic**, and **Ollama (`qwen2.5:1.5b`)**. Designed around a tactile, split-screen hardware interface with zero cloud dependencies or API keys.

## Features
- **3-View Hardware Console:** `01 / SETUP`, `02 / INTERVIEW`, and `03 / SCORECARD` built with custom HTML, CSS, and vanilla JS.
- **Interactive Deck Controls:** Drag-to-spin SVG tape reel to dial question count (3–12), plus `PACE` and `STRESS` sliders that dynamically adjust interviewer tone and follow-up strictness.
- **Resume & JD Gap Analysis:** Extracts text from `.pdf`, `.md`, and `.txt` resumes locally (deleted immediately after parsing) and prioritizes missing JD skills.
- **Adaptive Follow-Up Loop:** Scores each turn on clarity, technical depth, and impact using Pydantic-validated JSON with automatic retry.
- **Markdown Scorecard Export:** View a turn-by-turn breakdown with stronger answer examples and download the report as `.md`.

## Tech Stack
- **Backend:** Python 3.12, FastAPI, Pydantic v2, Ollama, `pypdf`
- **Frontend:** Vanilla HTML, CSS, JavaScript (offline-safe, zero frameworks)
- **Tooling:** `uv`, `pytest`

## Quick Start (Windows PowerShell)
1. Make sure [Ollama](https://ollama.com/) is running with the model pulled:
   ```powershell
   ollama pull qwen2.5:1.5b
   ollama serve