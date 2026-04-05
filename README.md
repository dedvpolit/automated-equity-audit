# inVision U — AI-Assisted Admissions Platform

Submitted to Decentrathon 5.0, AI inDrive track.

An intelligent candidate screening system built for inVision University. The system transcribes video interviews via Whisper, scores candidates across three weighted criteria using a fine-tuned Mistral-3.8B model, generates adaptive verification cases via GPT-4o-mini, and presents results to the admissions committee through a clean, auditable dashboard. The committee retains full control over every final decision.

---

## Download the AI Model First

The trained model file is not included in the repository due to its size (~7 GB). Download it before running the system.

**Option 1 — Git clone (recommended):**
```bash
git clone https://huggingface.co/Aaa123aaa123aaa/leadership-traits-classifier
```

**Option 2 — Manual download:**
```
https://huggingface.co/Aaa123aaa123aaa/leadership-traits-classifier
```

After downloading, place the `.gguf` file in the project root and rename it to `invision_eval.gguf`:

```
invision_v7/
├── invision_eval.gguf    <-- place the file here
├── Modelfile
├── api/
└── ...
```

Then register the model with Ollama (one-time setup):
```bash
ollama create invision-eval -f Modelfile
```

---

## Table of Contents

- [Quick Start](#quick-start)
- [AI Model Setup](#ai-model-setup)
- [Architecture](#architecture)
- [Scoring System](#scoring-system)
- [Application Workflow](#application-workflow)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Environment Variables](#environment-variables)
- [Retraining the Model](#retraining-the-model)
- [Known Issues](#known-issues)
- [Privacy and Ethics](#privacy-and-ethics)

---

## Quick Start

**Requirements:** Python 3.10+, Ollama installed ([ollama.ai/download](https://ollama.ai/download))

**1. Install dependencies:**
```bash
pip install fastapi uvicorn httpx openpyxl pydantic python-multipart "pydantic[email]" python-dotenv
```

**2. Configure environment:**
```bash
cp .env.example .env
# Open .env and add your OpenAI key
```

**3. Load the AI model** (see Download section above, then):
```bash
ollama create invision-eval -f Modelfile
```

**4. Start the server:**
```bash
python -m uvicorn api.main:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

To verify the system works without a browser:
```bash
curl http://localhost:8000/api/ai/status
```

When the model loads correctly, the response will show:
```json
{ "mode": "neural_network", "model": true }
```

Without the model the system runs in rule-based mode — all features remain functional, scores use pattern matching and stylometric analysis instead of the neural model.

---

## AI Model Setup

### What the model is

- **Base:** `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` (3.8B parameters)
- **Fine-tuning:** LoRA (rank 16, alpha 16) via Unsloth
- **Quantization:** Q4_K_M GGUF (~7GB)
- **Training data:** 726 labeled interview answers (364 strong / 362 weak)
- **Training time:** ~2 hours on RTX 4060 8GB
- **Inference backend:** Ollama REST API — no llama-cpp-python compilation required

### Why Ollama instead of llama-cpp-python

llama-cpp-python requires platform-specific compilation (MSVC on Windows, CUDA toolkit for GPU). Ollama ships as a standalone binary and eliminates this class of errors entirely. The model is loaded once at startup and served over a local REST API.

### Verifying the model loaded

Check the backend log on startup:
```
INFO  AI mode: neural
```

Or query the status endpoint:
```
http://localhost:8000/api/ai/status
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Browser Clients                      │
│         Applicant Portal   │   Committee Dashboard       │
└──────────────┬─────────────┴──────────────┬─────────────┘
               │                            │
               ▼                            ▼
┌──────────────────────────────────────────────────────────┐
│               FastAPI  (Python 3.12)                      │
│                                                           │
│  /api/auth/*        Email verification + session auth     │
│  /api/applications  Submission, case submit               │
│  /api/admin/*       Review, decisions, case workflow      │
└────────┬──────────────────┬──────────────────┬───────────┘
         │                  │                  │
         ▼                  ▼                  ▼
   SQLite (WAL)        Ollama (local)     OpenAI API
   invision.db         invision-eval      gpt-4o-mini
   JSON blobs          Mistral 3.8B       Case generation
   in data col         Q4_K_M GGUF        Case evaluation
                       Fine-tuned on
                       726 labeled
                       interview answers
```

The system runs as a single process on a single port. There is no separate inference server. Video transcription uses OpenAI Whisper running locally — no audio is sent to any external service.

---

## Scoring System

Each candidate receives a total score from 0 to 100, computed as a weighted combination of essay and video interview scores.

| Factor | Weight | Description |
|---|---|---|
| Motivation | 35% | Depth of personal connection to inVision U specifically |
| Leadership | 35% | Give-more-than-take behavioral patterns with concrete evidence |
| Creativity | 30% | Uniqueness of perspective, narrative structure, memorability |

Essay and video scores are combined as:
```
total = essay_score × 0.55 + video_score × 0.45
```

### Interview scoring criteria

**Motivation** — does the candidate have a specific, personal reason for inVision U, or could the same answer be sent to any university?

Strong signals: `"because I saw"`, `"I witnessed"`, `"your alumni"`, `"this specific program"`, concrete community problem they want to solve.

Weak signals: `"prestigious university"`, `"excellent reputation"`, `"I have always been passionate"`, `"from a young age"`.

**Leadership** — concrete initiative with numbers and results, not abstract claims. inVision U definition: a leader gives more than they take.

Strong signals: `"I founded"`, `"team of 12"`, `"8 months"`, `"no one asked me to"`, `"for free"`, `"without pay"`, `"I taught others"`.

Weak signals: `"I have always been a leader"`, `"natural leader"`, `"leadership means..."`.

**Creativity** — unexpected angle, memorable opening, non-linear structure.

Strong signals: `"unexpectedly"`, `"rather than"`, `"instead of"`, specific concrete detail as the first sentence.

Weak signals: `"Firstly... Secondly... In conclusion..."`, `"Furthermore"`, `"Moreover"`.

### Recommendation thresholds

| Score | Recommendation |
|---|---|
| 70 and above | Admit |
| 58 to 69 | Waitlist |
| 42 to 57 | Review |
| Below 42 | Decline |

All recommendations are suggestions. The committee has full override capability at every stage.

### Authenticity detection

Three metrics run in parallel alongside scoring:

| Metric | What it measures |
|---|---|
| Burstiness | Sentence length variability — human writing is unpredictable, AI text is monotonic |
| Type-Token Ratio | Lexical diversity — authentic writing uses richer vocabulary |
| GPT Marker Analysis | 22 linguistic markers statistically common in LLM-generated text |

### Fallback chain

```
Request → Ollama available? → neural inference (invision-eval)
                ↓ no
          rule-based scorer (regex + heuristics, same rubric)
```

---

## Application Workflow

```
1.  Applicant registers
    └─ Email verification code sent (shown in UI if SMTP not configured)

2.  Applicant submits application
    └─ Essay text + video/audio + attestat + IELTS/ENT scores

3.  Committee: clicks "Run Review"
    ├─ Whisper transcribes video locally
    ├─ Fine-tuned model scores essay
    ├─ Fine-tuned model scores transcript
    └─ Scores combined (essay 55%, video 45%)

4.  Committee saves primary decision:
    ├─ admit   → process ends, applicant notified
    ├─ decline → process ends, applicant notified
    ├─ review  → proceed to adaptive case
    └─ waitlist → proceed to adaptive case

5.  Committee: clicks "Assign Case"  (only available after review/waitlist)
    └─ GPT-4o-mini generates adaptive task targeting weak points from step 3

6.  Applicant sees task, submits written response + optional files

7.  Committee: clicks "Evaluate Case Response"
    └─ GPT-4o-mini scores against rubric, verifies original claims

8.  Committee saves final decision

9.  Export to Excel filtered by decision status
```

Applicants never see any AI-related labels, scores, or system notes. All status labels shown to applicants describe human committee actions only.

---

## Default Credentials

| Role | Email | Password |
|---|---|---|
| Committee (admin) | admin@invisionu.kz | 123456 |
| Applicant | register at /portal/register.html | — |

---

## API Reference

Base URL: `http://localhost:8000`

Interactive documentation: `http://localhost:8000/docs`

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/send-code` | Send email verification code |
| POST | `/api/auth/verify-code` | Verify code and mark email confirmed |
| POST | `/api/auth/register` | Register applicant (requires verified email) |
| POST | `/api/auth/login` | Login — auto-detects role (admin or applicant) |
| POST | `/api/applications/submit` | Submit application (multipart/form-data) |
| GET | `/api/applications/mine/{id}` | Get applicant's own applications (AI data stripped) |
| POST | `/api/applications/{id}/case-submit` | Submit case response |
| GET | `/api/admin/applications` | List all applications with summary stats |
| GET | `/api/admin/applications/{id}` | Get full application detail |
| POST | `/api/admin/applications/{id}/transcribe` | Transcribe video via Whisper |
| POST | `/api/admin/applications/{id}/ai-review` | Run full scoring pipeline |
| POST | `/api/admin/applications/{id}/decision` | Save committee primary decision |
| POST | `/api/admin/applications/{id}/generate-case` | Generate adaptive case via GPT |
| POST | `/api/admin/applications/{id}/evaluate-case` | Evaluate case response via GPT |
| POST | `/api/admin/applications/{id}/final-decision` | Save final committee decision |
| GET | `/api/admin/export.xlsx` | Export to Excel (filterable by decision) |
| GET | `/api/admin/audit-log` | Full event history |
| GET | `/api/admin/gpt-check` | Verify GPT-4o-mini connectivity |
| GET | `/api/ai/status` | Check inference mode (neural vs rule-based) |
| GET | `/health` | System health check |

---

## Project Structure

```
invision_v7/
│
├── start.py                         entry point (legacy)
├── Modelfile                        Ollama model definition
├── invision_eval.gguf               trained model — download separately
│
├── api/
│   └── main.py                      all FastAPI routes and business logic
│
├── core/
│   ├── ai_engine.py                 inference orchestration (Ollama + fallback)
│   ├── external_llm.py              OpenAI GPT client (lazy env reads)
│   ├── document_checker.py          file validation
│   ├── pipeline.py                  scoring orchestrator
│   ├── adapters/
│   │   └── ollama_adapter.py        Ollama REST adapter
│   ├── scoring/
│   │   ├── base.py                  base scorer interface
│   │   ├── trajectory.py            Hardship Index implementation
│   │   ├── bias_guard.py            pre/post bias audit
│   │   └── essay.py                 essay/interview scorer
│   └── xai/
│       └── explainer.py             factor explanations, narrative builder
│
├── web/
│   ├── applicant_dashboard.html     applicant portal
│   ├── admin_dashboard.html         committee dashboard
│   ├── register.html                3-step email verification flow
│   ├── login.html
│   └── theme.css
│
├── prompts/
│   ├── generate_case_system.txt     GPT system prompt for case generation
│   └── evaluate_case_system.txt     GPT system prompt for case evaluation
│
├── models/
│   └── candidate.py                 Pydantic data models
│
├── data/
│   ├── invision.db                  SQLite database (auto-created on first run)
│   └── uploads/                     uploaded files per application
│
├── data_store.py                    all DB operations (SQLite + WAL)
├── .env.example                     environment variable template
├── requirements.txt
│
├── step1_prepare_video.py           build training dataset from answer files
├── step2_train.py                   fine-tune Mistral-7B via Unsloth + LoRA
├── step3_run.py                     standalone model test (legacy)
├── answers_strong.txt               364 strong interview answers
└── answers_weak.txt                 362 weak interview answers
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes (for GPT features) | Get at platform.openai.com/api-keys |
| `OPENAI_MODEL` | No | Default: `gpt-4o-mini` |
| `OLLAMA_HOST` | No | Default: `http://localhost:11434` |
| `OLLAMA_MODEL` | No | Default: `invision-eval` |
| `SMTP_HOST` | No | If unset, verification codes shown in UI (dev mode) |
| `SMTP_PORT` | No | Default: `587` |
| `SMTP_USER` | No | Gmail address for sending verification codes |
| `SMTP_PASS` | No | Gmail App Password |

---

## Retraining the Model

The training pipeline is self-contained and does not require any external data sources beyond the included answer files.

```bash
# Step 1: generate training data from the answer files (~10 seconds)
python step1_prepare_video.py

# Step 2: fine-tune Mistral-7B using LoRA via Unsloth (~2 hours on RTX 4060 8GB)
python step2_train.py
```

**Training requirements:** NVIDIA GPU with at least 8GB VRAM. The base model (`unsloth/mistral-7b-instruct-v0.3-bnb-4bit`) is downloaded automatically on first run (~4GB).

After training completes, export the model to GGUF format, place it in the project root as `invision_eval.gguf`, and re-run:
```bash
ollama create invision-eval -f Modelfile
```

Restart the server to load the new model.

---

## Known Issues

### Ollama model crashes with 500 error

**Cause:** Insufficient RAM. The 3.8B Q4_K_M model requires approximately 5GB of free RAM at inference time. Windows typically uses 3-4GB at idle, so 8GB+ total RAM is required.

**Fix:** The system automatically falls back to rule-based mode if the model fails to load. All features remain functional. Scores are computed via regex heuristics and stylometric analysis using the same rubric.

### GPT key not detected

Ensure `python-dotenv` is installed and the `.env` file is in the project root (not inside `api/`):
```bash
pip install python-dotenv
```

Verify connectivity:
```
http://localhost:8000/api/admin/gpt-check
```

### Port 8000 already in use

```bash
python -m uvicorn api.main:app --reload --port 8001
```

---

## Privacy and Ethics

**No external API calls for candidate data.** Mistral-3.8B runs locally via Ollama. Whisper runs locally. No essay text, video content, or personal information is transmitted to any external service. OpenAI is used only for case generation and evaluation — not for scoring candidate submissions.

**Human in the loop enforced by design.** The system never makes a final admissions decision. Case generation is only available after the committee explicitly sets a status of `review` or `waitlist` — it cannot be triggered automatically. Every output is labeled as a recommendation. All final decisions are committee actions recorded with reviewer ID, timestamp, and written note in an append-only audit log.

**No AI labels exposed to applicants.** All status labels, history notes, and API responses served to applicants describe human committee actions only. Applicants see `"Заявка проверена"` — not `"AI review completed"`. The distinction between neural and rule-based scoring is never visible outside the committee dashboard.

**Bias guard.** A BiasGuard module in `core/scoring/bias_guard.py` runs before and after every scoring pipeline execution. Gender, race, family income, religion, and nationality are excluded at the data model level.

---

Built with: FastAPI · Ollama · Mistral-3.8B · OpenAI GPT-4o-mini · Whisper · SQLite

Decentrathon 5.0 — AI inDrive track
