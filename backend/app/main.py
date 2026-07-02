"""
LedgerMind API.

Exposes the financial-analysis agent (see agent.py) over HTTP, with a
streaming endpoint that emits one event per LangGraph node as it completes,
so the frontend can show the agent's reasoning pipeline live instead of a
single opaque "loading" spinner.
"""

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent import NODE_LABELS, build_graph

app = FastAPI(
    title="LedgerMind API",
    description="Autonomous financial analysis & competitor benchmarking agent, powered by Gemini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(
    task: str = Form(...),
    competitors: str = Form(...),
    max_revisions: int = Form(2),
    file: UploadFile = File(...),
):
    """
    Runs the LedgerMind agent and streams progress as Server-Sent Events.

    Each event is a JSON object on its own `data:` line:
      {"node": "...", "label": "...", "output": {...}}   -- a node finished
      {"done": true, "report": "..."}                     -- pipeline finished
      {"error": "..."}                                     -- something failed
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a .csv file of financial data.")

    csv_bytes = await file.read()
    try:
        csv_text = csv_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "Could not read the CSV file as UTF-8 text.")

    competitor_list = [c.strip() for c in competitors.split(",") if c.strip()]
    if not competitor_list:
        raise HTTPException(400, "Provide at least one competitor name.")

    initial_state = {
        "task": task,
        "competitors": competitor_list,
        "csv_file": csv_text,
        "max_revisions": max(1, max_revisions),
        "revision_number": 1,
        "content": [],
        "financial_data": "",
        "analysis": "",
        "competitor_data": "",
        "comparison": "",
        "feedback": "",
        "report": "",
    }

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def run_graph():
        try:
            graph = build_graph()
            final_report = None
            for step in graph.stream(initial_state):
                for node_name, output in step.items():
                    if node_name == "report":
                        continue
                    event = {
                        "node": node_name,
                        "label": NODE_LABELS.get(node_name, node_name),
                        "output": output,
                    }
                    if isinstance(output, dict) and "report" in output:
                        final_report = output["report"]
                    asyncio.run_coroutine_threadsafe(queue.put(event), loop)
            asyncio.run_coroutine_threadsafe(
                queue.put({"done": True, "report": final_report}), loop
            )
        except Exception as exc:  # surface to the UI instead of hanging
            asyncio.run_coroutine_threadsafe(queue.put({"error": str(exc)}), loop)

    threading.Thread(target=run_graph, daemon=True).start()

    async def event_stream():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, default=str)}\n\n"
            if event.get("done") or event.get("error"):
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Serve the frontend as static files so the whole thing runs from one process.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
