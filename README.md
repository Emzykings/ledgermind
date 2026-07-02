# LedgerMind

An autonomous financial analyst agent. Give it a company's financial data and
a list of competitors, and it researches, drafts a comparison, critiques its
own work, revises, and hands back a finished report, with every step of that
reasoning visible live in the UI as it happens.

Built on **FastAPI**, **LangGraph**, and **Google Gemini** (GCP).

---

## What this actually is

Starting from the basic, The agent logic: a multi-node LangGraph pipeline with a
self-critique loop, that is the solid foundation structure everything else was built
around it:

- **Model provider**: Gemini Pro (`langchain-google-genai`),
  including handling a real behavioral difference between the two providers
  (see [Structured output fallback](#structured-output-fallback) below)
- **Interface**: FastAPI + HTML/CSS/JS
  frontend, with the agent's step-by-step reasoning streamed live over SSE
  instead of a single spinner
- **Resilience**: the competitor research step still works without a Tavily
  key, it just relies on the model's own knowledge instead of live web
  search, and says so in the output rather than silently faking it.

## Architecture

```
                    ┌─────────────────────────────┐
  CSV + competitors │        FastAPI (main.py)     │
  ────────────────► │  POST /api/analyze           │
                    │  streams SSE, one event per   │
                    │  agent step, as it completes  │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     LangGraph agent (agent.py) │
                    │                                 │
                    │  gather_financials              │
                    │        │                        │
                    │  analyze_data                   │
                    │        │                        │
                    │  research_competitors ◄──┐       │
                    │        │                 │       │
                    │  compare_performance      │       │
                    │        │                 │       │
                    │   revisions left? ───yes──┘       │
                    │        │ no       (via collect_   │
                    │        ▼           feedback →     │
                    │  write_report      research_      │
                    │                     critique)      │
                    └────────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Gemini Pro (all reasoning)    │
                    │   Tavily (optional web search)  │
                    └────────────────────────────────┘
```

The frontend is a single static HTML file served by FastAPI itself, one
process, one deploy target, no build step. It's intentionally plain vanilla
JS rather than a framework: for a reviewer who needs to clone and run this
in minutes, "open the folder, run one command" beats "install node modules,
run a build, hope the versions match." The tradeoff is explicit, this is a
small enough surface area that a framework would add ceremony, not clarity.

### Structured output fallback

The `research_competitors` and `research_critique` nodes ask the model to
return a short list of search queries as structured data. OpenAI's function
calling handles this very predictably; Gemini's structured-output path
through LangChain is less consistent depending on model version. Rather than
let that fail silently, `_generate_queries()` in `agent.py` tries LangChain's
`with_structured_output()` first and falls back to prompting for raw JSON
and parsing it if that path errors. Worth reading if you want to see the
actual provider-swap gotcha, not just the happy path.

## Project layout

```
.
├── backend/
│   ├── app/
│   │   ├── agent.py        # the LangGraph agent (the real logic)
│   │   └── main.py         # FastAPI app + streaming endpoint
│   ├── requirements.txt
│   └── .env
├── frontend/
│   └── index.html          # single-file UI, no build step
├── data/
│   └── financials.csv      # sample input to try it with
├── Dockerfile               # for Cloud Run / any container host
└── README.md
```

## Running it locally

Requires Python 3.11+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Emzykings/ledgermind.git
cd ledgermind

python3 -m venv backend/.venv
source backend/.venv/bin/activate      # Windows: backend\.venv\Scripts\activate

pip install -r backend/requirements.txt

cd backend/.env
# Then edit backend/.env and add your GOOGLE_API_KEY and TAVILY_API_KEY 
# N:B TAVILY_API_KEY is optional, leave it blank and the agent still works

uvicorn backend.app.main:app --reload --app-dir backend --port 8000
```

Open **http://localhost:8000**, the form is pre-filled with a sample brief;
upload `data/financials.csv`, add a couple of competitor names, and run it.

## Deploying to Cloud Run (GCP)

```bash
gcloud run deploy ledgermind \
  --source . \
  --region us-central1 \
  --set-env-vars GOOGLE_API_KEY=your_key_here \
  --allow-unauthenticated
```

That builds from the included `Dockerfile` and gives you a public URL —
worth doing before the interview so you have a live link to show, not just
a `localhost` screenshot.

## API

**`POST /api/analyze`** — multipart form:

| field | type | notes |
|---|---|---|
| `task` | string | the analysis brief, e.g. what company to analyze |
| `competitors` | string | comma-separated competitor names |
| `max_revisions` | int | how many critique/revise cycles before finalizing |
| `file` | file | a CSV of financial data |

Returns `text/event-stream`. Each line is `data: {...}` JSON:
- `{"node": "...", "label": "...", "output": {...}}` — a pipeline step finished
- `{"done": true, "report": "..."}` — finished, full report attached
- `{"error": "..."}` — something failed (bad key, quota, malformed CSV, etc.)

**`GET /api/health`** — liveness check, returns `{"status": "ok"}`.

## Known limitations (and why they're fine for this scope)

- **One request at a time per process**: the graph runs in a background
  thread per request rather than a proper job queue. Fine for a demo/single
  reviewer; a production version would move this to Cloud Tasks or a Redis
  queue so concurrent users don't compete for the same event loop.
- **No auth**: there's no reason to gate a take-home demo behind a login,
  but it's the first thing I'd add before this touched real user data.
- **No persistence**: reports aren't saved server-side; the frontend offers
  a markdown download instead. Trivial to add (a `reports` table + an
  endpoint) if this became a real product.

## Why "LedgerMind"

LedgerMind is meant to read as an intelligence layer over a company's ledger, not just a document
generator.
