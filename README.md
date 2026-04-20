# Menu Dietary Assistant (Local-First)

A local-first app that turns a **menu photo** into a structured list of dishes with **dietary tags** and a clear one‑sentence explanation per dish — designed to reduce friction when scanning unfamiliar menus and spotting potential dietary conflicts.

This project is intentionally built to be **privacy-preserving**: the default architecture runs locally on your machine (no external API calls required) when Ollama is available.

## Problem this solves

Menus are noisy: inconsistent formatting, tiny fonts, allergens buried in descriptions, and dietary labels that aren’t standardized. This project turns a menu image into:

- **Dish cards** grouped by category
- **Dietary signals** (veg/vegan/nonveg, dairy/nuts/eggs/seafood, spicy, gluten-free)
- **Readable explanation** that includes uncertainty instead of guessing

## Key features

- **Vision extraction (VLM)**: Reads a menu photo and produces strict JSON output
- **Hybrid dietary refinement**: A TF‑IDF + logistic regression classifier refines tags from the dish name
- **Polished web UI**: Modern layout, responsive design, strong hierarchy, and clear empty/loading/error states
- **Graceful Ollama handling**: Clear error messaging when Ollama is not installed/running, plus an optional demo mode for UI review
- **CLI + API**: Run locally from terminal or via FastAPI

## Tech stack

- **Backend**: Python, FastAPI, Uvicorn
- **ML**: scikit‑learn (TF‑IDF + One‑vs‑Rest Logistic Regression)
- **VLM integration**: Ollama HTTP API (local)
- **Frontend**: Server-served static HTML/CSS/JS (no build tooling required)

## Architecture (how it works)

1. **`MenuVLM`** (`menu/ollama_vlm.py`)
   - Encodes the image and calls Ollama’s `/api/chat`
   - Enforces a JSON schema using `jsonschema`
   - Attempts an auto-repair pass if the model returns invalid JSON
2. **`DietaryInterpreter`** (`menu/dietary_interpreter.py`)
   - Trains a lightweight multi-label classifier from `training_data.csv`
   - Refines tags based on a threshold and applies consistency rules
   - Generates or edits a one-sentence explanation (uses Ollama when available; demo fallback otherwise)
3. **Web UI** (`menu/app.py` + `static/index.html`)
   - Upload a menu photo, request analysis, and render categorized cards
   - Calls `GET /health` to surface environment readiness
   - Calls `POST /analyze` to run the pipeline

## Screenshots

Add screenshots here after you’ve run the app:

- `docs/screenshots/home.png`
- `docs/screenshots/results.png`

## Setup

### Prerequisites

- **Python 3.10+**
- **(Optional but recommended) Ollama** for real menu analysis:
  - Install: `https://ollama.com/download`
  - Start: `ollama serve`
  - Pull a vision model (example): `ollama pull llava:7b`

### Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run locally

### Web app (FastAPI)

```bash
uvicorn menu.app:app --reload
```

Open:

- UI: `http://localhost:8000/`
- Health: `http://localhost:8000/health`

### CLI

```bash
python -m menu.cli path\to\menu.jpg
```

Useful flags:

- `--no-refine`: skip the dietary interpreter
- `--threshold 0.6`: adjust classifier confidence threshold
- `--model llava:7b`: pick a specific local Ollama model
- `--verbose`: debug logging

## Environment variables

- **`MENU_AI_DEMO_MODE`**: if set to `1`/`true`, the app returns **deterministic mock results** when Ollama is unavailable. This is for UI/UX review and employer demos.
- **`MENU_AI_LOG_PREDICTIONS`**: if set to `1`/`true`, `/analyze` appends predictions to `prediction_log.csv`. Disabled by default to keep repos clean.

## Ollama dependency notes

This repo supports two modes:

- **Full mode (Ollama installed + running)**: real vision extraction and (optionally) text refinement.
- **Demo mode (no Ollama)**: the UI still works and returns mock data, but **no real inference is performed**.

If Ollama is missing, the API returns `503` with an actionable message explaining how to install and start it.

## Current limitations

- Quality is strongly dependent on **photo clarity** (glare/blur/angle can reduce accuracy)
- Dietary tags are intentionally conservative (unknowns remain `null`)
- The default front-end is static (no user accounts/history yet)

## Future improvements

- Add a “review & correct tags” flow and export to CSV/JSON
- Add menu OCR pre-processing and de-noising
- Add confidence visualization and per-tag probability display
- Add lightweight test suite and CI (GitHub Actions)

## Why this project is technically interesting (resume-friendly)

- Local-first architecture with a real-world vision pipeline and strict JSON schema enforcement
- Hybrid ML system: classical classifier + generative model with consistency constraints
- Robust productization details: graceful dependency handling, demo mode, strong UX states, and clean API boundaries

## Repo structure

```
menu_ai_project/
├── menu/
│   ├── app.py               # FastAPI app (API + UI serving)
│   ├── cli.py               # CLI entrypoint
│   ├── dietary_interpreter.py
│   ├── ollama_vlm.py
│   └── ollama_support.py    # health check + demo mode helpers
├── static/
│   └── index.html           # polished web UI (no build step)
├── training_data.csv
├── requirements.txt
└── README.md
```