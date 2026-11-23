"""
server.py -- the toxic-comment server (Phase 4 report, Section 5).

Start it from the project folder (civil-comments):
    python -m uvicorn app.server:app --port 8000
then open http://localhost:8000 for the dashboard.

API (Section 5.2):
    POST /predict   {"text": str, "is_reply": bool = false, "publication": str | null = null}
                    -> {"scores": {label: 0..1}, "flags": {label: bool}, "model_version": str}
                    400 with {"detail": message} for empty text, text over 1,500 characters or bad fields
    GET  /health    -> whether the model is loaded, its version, the cuts, the publication ids

Privacy: the comment text is never stored or logged; it lives in memory only while its request runs.
"""
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool

from app.model import LABELS, ToxicityModel
from app.pipeline import FeaturePipeline

MAX_CHARS = 1500
STATIC = Path(__file__).parent / "static"
log = logging.getLogger("toxic-server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("gensim").setLevel(logging.WARNING)   # gensim logs every file it opens

STATE = {"pipeline": None, "model": None, "error": None, "load_seconds": None}
LOCK = threading.Lock()   # Doc2Vec inference resets a shared random generator, so one comment at a time


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    try:
        STATE["pipeline"] = FeaturePipeline()
        STATE["model"] = ToxicityModel(STATE["pipeline"].n_inputs)
        STATE["load_seconds"] = round(time.time() - t0, 1)
        log.info("model %s loaded in %.1f s", STATE["model"].version, STATE["load_seconds"])
    except Exception as e:                       # keep serving /health so the dashboard can show the problem
        STATE["error"] = f"{type(e).__name__}: {e}"
        log.error("could not load the model: %s", STATE["error"])
    yield


app = FastAPI(title="Toxic comment detector", version="1.0", lifespan=lifespan,
              description="Scores a comment on six toxicity labels (CSCE 3602 / DSCI 3415 project, Phase 5).")


class PredictRequest(BaseModel):
    text: str
    is_reply: StrictBool = False
    publication: Optional[Union[str, int]] = None


class PredictResponse(BaseModel):
    scores: dict[str, float]
    flags: dict[str, bool]
    model_version: str


def bad_request(message: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": message})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Wrong or missing fields -> 400 with a readable message (the contract uses 400 for every input error)."""
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err.get("loc", []) if p != "body") or "body"
        parts.append(f"{field}: {err.get('msg', 'invalid value')}")
    return bad_request("Invalid request. " + "; ".join(parts))


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={"detail": "The model is not loaded: " + str(STATE["error"])})
    if not req.text.strip():
        return bad_request("The comment is empty.")
    if len(req.text) > MAX_CHARS:
        return bad_request(f"The comment is longer than {MAX_CHARS:,} characters ({len(req.text):,}).")
    t0 = time.time()
    with LOCK:
        x = STATE["pipeline"].features(req.text, req.is_reply, req.publication)
        scores = STATE["model"].scores(x[None, :])[0]
    flags = STATE["model"].flags(scores)
    log.info("scored one comment in %.0f ms", 1000 * (time.time() - t0))   # timing only, never the text
    return PredictResponse(scores={t: round(float(s), 4) for t, s in zip(LABELS, scores)},
                           flags={t: bool(f) for t, f in zip(LABELS, flags)},
                           model_version=STATE["model"].version)


@app.get("/health")
def health():
    m, p = STATE["model"], STATE["pipeline"]
    return {
        "status": "ok" if m is not None else "error",
        "model_loaded": m is not None,
        "model_version": m.version if m else None,
        "error": STATE["error"],
        "load_seconds": STATE["load_seconds"],
        "labels": LABELS,
        "cuts": m.cuts if m else None,
        "publications": p.publications if p else [],
        "max_chars": MAX_CHARS,
    }


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
