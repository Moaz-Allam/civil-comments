"""
server.py -- the toxic-comment server (Phase 4 report, Section 5 + Phase 5 online learning).

Start it from the project folder (civil-comments):
    python -m uvicorn app.server:app --port 8000
then open http://localhost:8000 for the dashboard.

API:
    POST /predict        {"text": str, "is_reply": bool = false, "publication": str | int | null = null}
                         -> {"scores": {label: 0..1}, "flags": {label: bool}, "model_version": str}
                         400 with {"detail": message} for empty text, text over 1,500 characters or bad fields
    POST /feedback       {"text": str, "labels": {label: bool}, "is_reply": bool = false,
                          "publication": str | int | null = null, "retrain_now": bool = false}
                         -> adds the ground-truth feature vector and labels to the online replay buffer
    POST /retrain        optional {"interval_seconds": int} -> retrains the model on buffered feedback now
    POST /retrain/reset  -> restores the exact Phase 4 baseline weights and clears the feedback buffer
    GET  /retrain/status -> online learning buffer counts, retraining rounds, loss and countdown
    GET  /health         -> whether the model is loaded, its version, the cuts, publications and online status

Privacy: the comment text is never stored or logged; even for online learning, only the 233 numeric features
and the 6 binary targets are kept in memory while the server runs.
"""
import logging
import os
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
DEFAULT_RETRAIN_INTERVAL = int(os.environ.get("RETRAIN_INTERVAL_SECONDS", "30"))
STATIC = Path(__file__).parent / "static"
log = logging.getLogger("toxic-server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("gensim").setLevel(logging.WARNING)   # gensim logs every file it opens

STATE = {
    "pipeline": None,
    "model": None,
    "error": None,
    "load_seconds": None,
    "retrain_interval": DEFAULT_RETRAIN_INTERVAL,
    "last_tick": time.time(),
}
LOCK = threading.Lock()   # Doc2Vec inference and online weight updates share the model, so lock access
STOP_EVENT = threading.Event()


def _online_info() -> dict:
    m = STATE["model"]
    if m is None:
        return {}
    interval = STATE["retrain_interval"]
    elapsed = max(0.0, time.time() - STATE["last_tick"])
    next_sec = max(0, int(round(interval - (elapsed % interval))))
    return {
        **m.online_status(),
        "interval_seconds": interval,
        "next_retrain_seconds": next_sec,
    }


def _periodic_retrain_worker():
    """Background daemon that automatically retrains the model on a periodical interval when new feedback exists."""
    while not STOP_EVENT.wait(1.0):
        m = STATE["model"]
        if m is None:
            continue
        if time.time() - STATE["last_tick"] >= STATE["retrain_interval"]:
            with LOCK:
                STATE["last_tick"] = time.time()
                if m.pending_samples > 0:
                    n_pending = m.pending_samples
                    info = m.retrain_online()
                    log.info(
                        "periodic online retraining round %d on %d new (%d total) samples in %.1f ms (loss %.4f -> %.4f)",
                        info["retrain_rounds"], n_pending, info["total_samples"],
                        info["last_retrain_ms"] or 0.0, info["last_loss_before"] or 0.0, info["last_loss_after"] or 0.0,
                    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    STOP_EVENT.clear()
    try:
        STATE["pipeline"] = FeaturePipeline()
        STATE["model"] = ToxicityModel(STATE["pipeline"].n_inputs)
        STATE["load_seconds"] = round(time.time() - t0, 1)
        STATE["last_tick"] = time.time()
        log.info("model %s loaded in %.1f s (periodic retraining every %d s)",
                 STATE["model"].version, STATE["load_seconds"], STATE["retrain_interval"])
    except Exception as e:                       # keep serving /health so the dashboard can show the problem
        STATE["error"] = f"{type(e).__name__}: {e}"
        log.error("could not load the model: %s", STATE["error"])
    worker = threading.Thread(target=_periodic_retrain_worker, name="periodic-retrain", daemon=True)
    worker.start()
    try:
        yield
    finally:
        STOP_EVENT.set()
        worker.join(timeout=2.0)


app = FastAPI(title="Toxic comment detector", version="1.1", lifespan=lifespan,
              description="Scores a comment on six toxicity labels with online learning and periodic retraining.")


class PredictRequest(BaseModel):
    text: str
    is_reply: StrictBool = False
    publication: Optional[Union[str, int]] = None


class PredictResponse(BaseModel):
    scores: dict[str, float]
    flags: dict[str, bool]
    model_version: str


class FeedbackRequest(BaseModel):
    text: str
    labels: dict[str, StrictBool]
    is_reply: StrictBool = False
    publication: Optional[Union[str, int]] = None
    retrain_now: StrictBool = False


class RetrainRequest(BaseModel):
    interval_seconds: Optional[int] = None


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
        version = STATE["model"].version
    log.info("scored one comment in %.0f ms", 1000 * (time.time() - t0))   # timing only, never the text
    return PredictResponse(scores={t: round(float(s), 4) for t, s in zip(LABELS, scores)},
                           flags={t: bool(f) for t, f in zip(LABELS, flags)},
                           model_version=version)


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={"detail": "The model is not loaded: " + str(STATE["error"])})
    if not req.text.strip():
        return bad_request("The comment is empty.")
    if len(req.text) > MAX_CHARS:
        return bad_request(f"The comment is longer than {MAX_CHARS:,} characters ({len(req.text):,}).")
    if not req.labels:
        return bad_request("At least one ground-truth label is required in 'labels'.")
    unknown = [k for k in req.labels if k not in LABELS]
    if unknown:
        return bad_request(f"Unknown label(s): {', '.join(unknown)}. Expected: {', '.join(LABELS)}.")
    with LOCK:
        x = STATE["pipeline"].features(req.text, req.is_reply, req.publication)
        STATE["model"].add_feedback(x, req.labels)
        retrained = False
        if req.retrain_now:
            STATE["model"].retrain_online()
            STATE["last_tick"] = time.time()
            retrained = True
        info = _online_info()
    log.info("received feedback sample (pending=%d, total=%d, retrained=%s)",
             info["pending_samples"], info["total_samples"], retrained)
    return {**info, "retrained": retrained}


@app.post("/retrain")
def retrain(req: Optional[RetrainRequest] = None):
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={"detail": "The model is not loaded: " + str(STATE["error"])})
    if req and req.interval_seconds is not None:
        if req.interval_seconds < 5 or req.interval_seconds > 3600:
            return bad_request("interval_seconds must be between 5 and 3,600 seconds.")
        STATE["retrain_interval"] = int(req.interval_seconds)
    with LOCK:
        res = STATE["model"].retrain_online()
        STATE["last_tick"] = time.time()
        info = _online_info()
    if res.get("retrained"):
        log.info("manual online retraining round %d on %d samples in %.1f ms (loss %.4f -> %.4f)",
                 info["retrain_rounds"], info["total_samples"],
                 info["last_retrain_ms"] or 0.0, info["last_loss_before"] or 0.0, info["last_loss_after"] or 0.0)
    return {**info, "retrained": bool(res.get("retrained", False))}


@app.post("/retrain/reset")
def reset_retrain():
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={"detail": "The model is not loaded: " + str(STATE["error"])})
    with LOCK:
        STATE["model"].reset_online()
        STATE["last_tick"] = time.time()
        info = _online_info()
    log.info("online learning buffer cleared; restored base model %s", info["model_version"])
    return info


@app.get("/retrain/status")
def retrain_status():
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={"detail": "The model is not loaded: " + str(STATE["error"])})
    with LOCK:
        return _online_info()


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
        "online_learning": _online_info() if m else None,
    }


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
