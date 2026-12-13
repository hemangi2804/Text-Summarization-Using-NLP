# Text Summarization Using NLP

Turn long articles, reports and documents into short, readable summaries — through
a web UI or a REST API.

Paste text or upload a **PDF / Word / Markdown / text** file, pick how long the
summary should be, and get back plain prose or bullet points, with statistics on
how much was compressed.

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the API](#using-the-api)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Running the tests](#running-the-tests)
- [Docker](#docker)
- [Training your own model](#training-your-own-model)
- [Troubleshooting](#troubleshooting)

---

## What it does

| Capability | Detail |
|---|---|
| Input | Pasted text, `.txt`, `.md`, `.pdf`, `.docx` |
| Two engines | **Abstractive** (rewrites in new words) and **Extractive** (selects key sentences) |
| Long documents | Automatically chunked and recombined — no length limit in practice |
| Output | Paragraph or bullet points, three length presets |
| Interface | Responsive web UI with dark mode, plus an OpenAPI-documented REST API |
| Deployment | Single Docker image, healthcheck, non-root user, CI pipeline |

### The two engines, and when each wins

```
                        ┌──────────────────────────┐
                        │   Which engine to use?   │
                        └────────────┬─────────────┘
                                     │
                  ┌──────────────────┴──────────────────┐
                  │                                     │
      Must every word be                    Should it read like a
      traceable to the source?              person wrote it?
                  │                                     │
                  ▼                                     ▼
        ┌───────────────────┐                 ┌───────────────────┐
        │    EXTRACTIVE     │                 │    ABSTRACTIVE    │
        │  (TextRank)       │                 │  (DistilBART)     │
        ├───────────────────┤                 ├───────────────────┤
        │ + cannot invent   │                 │ + natural prose   │
        │ + instant, no GPU │                 │ + merges ideas    │
        │ + no model needed │                 │ - needs the model │
        │ - can read choppy │                 │ - can hallucinate │
        └───────────────────┘                 └───────────────────┘
          legal, medical,                       articles, reports,
          compliance text                       emails, notes
```

`engine: auto` picks abstractive when the model is available and silently falls
back to extractive when it is not — so the app always returns something.

---

## How it works

### Request flow, end to end

```
   Browser  ─────────────────────────────────────────────┐
     │  paste text            upload file                │
     ▼                            ▼                      │
  POST /api/summarize     POST /api/summarize/file       │
     │                            │                      │
     │                            ▼                      │
     │                   ┌──────────────────┐            │
     │                   │ document_loader  │  pypdf / python-docx
     │                   │  bytes -> text   │            │
     │                   └────────┬─────────┘            │
     │                            │                      │
     └────────────┬───────────────┘                      │
                  ▼                                      │
         ┌──────────────────┐                            │
         │  clean_text()    │  fix hyphen breaks, spacing │
         └────────┬─────────┘                            │
                  ▼                                      │
         ┌──────────────────┐                            │
         │ choose engine    │  auto | abstractive | extractive
         └────────┬─────────┘                            │
                  ▼                                      │
         ┌──────────────────┐                            │
         │   chunk_text()   │  sentence-aligned, overlapping
         └────────┬─────────┘                            │
                  ▼                                      │
    ┌─────────────────────────────┐                      │
    │  MAP: summarise each chunk  │                      │
    └─────────────┬───────────────┘                      │
                  ▼                                      │
    ┌─────────────────────────────┐                      │
    │  stitch the pieces together │                      │
    └─────────────┬───────────────┘                      │
                  ▼                                      │
        still too long? ──yes──► REDUCE: summarise again │
                  │                        │             │
                  no                       │             │
                  ▼◄───────────────────────┘             │
         ┌──────────────────┐                            │
         │    polish()      │  capitalise, de-duplicate,  │
         │                  │  fix punctuation spacing    │
         └────────┬─────────┘                            │
                  ▼                                      │
         ┌──────────────────┐                            │
         │ paragraph/bullets│                            │
         │  + stats + tags  │                            │
         └────────┬─────────┘                            │
                  ▼                                      │
              JSON response ───────────────────────────► Browser
```

### Why chunking is necessary

A transformer has a fixed input window — BART accepts 1024 tokens, roughly 750
words. A 20-page report is far bigger, so it is split into overlapping chunks:

```
Document:  [────────────────────── 8,000 words ──────────────────────]

Chunks:    [── 700 ──]
                 [── 700 ──]        ← 60-word overlap, so a sentence
                       [── 700 ──]     spanning a boundary is never lost
                             [── 700 ──]        ...

MAP        each chunk → its own mini-summary
REDUCE     all mini-summaries joined → summarised once more if still long
```

### How TextRank ranks sentences

```
  sentences ──► TF-IDF vectors ──► cosine similarity graph ──► PageRank ──► top N

     S1 ●───────● S2        A sentence that is similar to many
        │╲     ╱│           *other important* sentences scores
        │ ╲   ╱ │           highest — the same insight that ranks
        │  ╲ ╱  │           web pages, applied to prose.
     S4 ●───●───● S3
            S5
```

### Layered architecture

Each layer only knows about the one before it, so a change to YAML never
reaches a component and a change to a component never reaches the web layer.

```
  constants  →  entity  →  configuration  →  components  →  pipeline  →  app.py
   (paths)    (shapes)     (reads YAML)       (the work)   (conductor)   (HTTP)
```

---

## Quick start

> Requires **Python 3.10+**.

```bash
git clone https://github.com/hemangi2804/Text-Summarization-Using-NLP.git
cd Text-Summarization-Using-NLP

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

Then pick one of two installs:

**Full (abstractive summaries — recommended)**

```bash
pip install -r requirements.txt
```

Downloads PyTorch and Transformers (~2.5 GB), plus a ~1.2 GB model on first run.

**Light (extractive only — starts in seconds)**

```bash
pip install -r requirements-light.txt
```

No PyTorch, no model download. The app runs fully; summaries select key
sentences instead of rewriting them.

Start the server:

```bash
python app.py
```

| URL | What it is |
|---|---|
| <http://localhost:8000> | The web interface |
| <http://localhost:8000/docs> | Interactive API documentation |
| <http://localhost:8000/api/health> | Health and engine status |

---

## Using the API

### Summarise pasted text

```bash
curl -X POST http://localhost:8000/api/summarize \
  -H "Content-Type: application/json" \
  -d '{
        "text": "your long text here ...",
        "length": "medium",
        "engine": "auto",
        "output_format": "paragraph"
      }'
```

### Summarise a document

```bash
curl -X POST http://localhost:8000/api/summarize/file \
  -F "file=@report.pdf" \
  -F "length=long" \
  -F "output_format=bullets"
```

### Response

```json
{
  "summary": "...",
  "engine": "abstractive",
  "length_preset": "medium",
  "output_format": "paragraph",
  "stats": {
    "original_word_count": 2480,
    "summary_word_count": 143,
    "compression_ratio": 0.942,
    "original_reading_time_minutes": 12.4,
    "summary_reading_time_minutes": 0.7,
    "chunks_processed": 4,
    "duration_seconds": 6.31
  },
  "keywords": ["transformer", "attention", "summarisation"],
  "warnings": []
}
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/` | Web UI |
| `GET`  | `/api/health` | Engine availability and model status |
| `GET`  | `/api/config` | Options the UI renders its controls from |
| `POST` | `/api/summarize` | Summarise JSON text |
| `POST` | `/api/summarize/file` | Summarise an uploaded document |
| `POST` | `/api/extract` | Extract document text without summarising |

### Parameters

| Name | Values | Default |
|---|---|---|
| `length` | `short`, `medium`, `long` | `medium` |
| `engine` | `auto`, `abstractive`, `extractive` | `auto` |
| `output_format` | `paragraph`, `bullets` | `paragraph` |

---

## Project layout

```
Text-Summarization-Using-NLP/
├── app.py                      FastAPI app: serves the UI and the API
├── main.py                     Training pipeline runner (not needed to serve)
├── config/config.yaml          Structural config: paths, models, server
├── params.yaml                 Tuning config: lengths, beams, hyperparameters
│
├── src/textSummarizer/
│   ├── constants/              Fixed paths and hard limits
│   ├── entity/                 Typed config dataclasses
│   ├── config/configuration.py The only module that reads YAML
│   ├── utils/common.py         Shared helpers (YAML, JSON, text cleaning)
│   ├── logging/                One configured logger for the whole project
│   ├── components/             The actual work
│   │   ├── text_processing.py    sentence splitting + chunking
│   │   ├── extractive.py         TextRank engine
│   │   ├── abstractive.py        transformer engine
│   │   ├── summarizer.py         orchestrator (map-reduce + polish)
│   │   ├── document_loader.py    PDF / DOCX / TXT extraction
│   │   └── data_*.py, model_*.py training stages
│   ├── pipeline/
│   │   ├── prediction.py         inference entry point (singleton)
│   │   └── stage_01..05_*.py     training stages
│   └── api/                    routes.py and schemas.py
│
├── templates/index.html        The web UI
├── static/css, static/js       Styles and front-end logic
├── tests/                      62 tests
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Configuration

Three layers, each overriding the one before:

```
  config/config.yaml  ◄── params.yaml  ◄── environment variables
     (committed)         (committed)        (per deployment)
```

Useful environment variables — see [`.env.example`](.env.example):

| Variable | Purpose |
|---|---|
| `TS_ENGINE` | `auto`, `abstractive` or `extractive` |
| `TS_MODEL_NAME` | Any Hugging Face summarisation model id |
| `TS_LOCAL_MODEL_PATH` | Serve your own fine-tuned weights |
| `TS_DEVICE` | `auto`, `cpu` or `cuda` |
| `TS_WARMUP` | `1` loads the model at startup instead of first request |
| `TS_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Swapping the model needs no code change:

```bash
TS_MODEL_NAME=facebook/bart-large-cnn python app.py   # higher quality, slower
TS_MODEL_NAME=google/pegasus-xsum      python app.py   # very short summaries
```

---

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest                         # 62 tests
ruff check src tests app.py main.py
```

Tests run against the extractive engine, so they finish in seconds and never
download a model.

---

## Docker

```bash
docker compose up --build
```

Then open <http://localhost:8000>.

The image uses a CPU-only PyTorch wheel (~1 GB instead of ~6 GB), runs as a
non-root user, and ships a healthcheck. The model cache is a named volume, so
restarts do not re-download it.

---

## Training your own model

Serving works out of the box with a public checkpoint — this is only for
fine-tuning on your own data.

```bash
pip install -r requirements-train.txt
python main.py                 # all five stages
python main.py --stage 3       # just one stage
python main.py --from 4        # stage 4 onwards
```

```
  1 ingestion  →  2 validation  →  3 transformation  →  4 training  →  5 evaluation
   download         check files      tokenise            fine-tune      ROUGE scores
```

Then point `summarizer.local_model_path` in `config/config.yaml` at
`artifacts/model_trainer/model` to serve your weights.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Badge reads "Extractive mode" | PyTorch/Transformers not installed. `pip install -r requirements.txt` |
| First summary takes a minute | The model is downloading (~1.2 GB). Later runs are fast. Set `TS_WARMUP=1` to load at startup. |
| "No text could be extracted" | The PDF is scanned images, not text. It needs OCR first. |
| "This PDF is password protected" | Remove the password and re-upload. |
| Out of memory | Use `TS_MODEL_NAME=sshleifer/distilbart-cnn-12-6` (the default) and lower `chunk_size_words` in `params.yaml`. |
| Summary repeats itself | Raise `no_repeat_ngram_size` in `params.yaml`. |

---

## License

See [LICENSE](LICENSE).
