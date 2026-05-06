"""
FastAPI Application — Peren 2.0

Serves the pruning prediction pipeline as a REST API.

Usage:
    uvicorn src.deployment.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from src.models.predict import PruningPredictor
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Peren 2.0 API",
    description="Automated pear orchard pruning — branch segmentation, depth estimation, and cutting point detection.",
    version="0.1.0",
)

CONFIG_PATH = Path("config/config.yaml")
predictor: PruningPredictor | None = None


@app.on_event("startup")
async def startup() -> None:
    global predictor
    if not CONFIG_PATH.exists():
        logger.error("Config not found: %s", CONFIG_PATH)
        return
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    predictor = PruningPredictor(cfg)
    predictor.load_models()
    logger.info("API ready.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": predictor is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Upload an image and receive segmentation, depth, and cutting points."""
    if predictor is None:
        raise HTTPException(503, "Models not loaded.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image file.")

    t0 = time.time()
    results = predictor.predict(img)
    elapsed = time.time() - t0

    # Convert numpy arrays to lists for JSON serialization
    response = {"inference_time_s": round(elapsed, 3)}
    for key, val in results.items():
        if isinstance(val, np.ndarray):
            response[key] = val.tolist()
        elif isinstance(val, dict):
            response[key] = val
        else:
            response[key] = str(val)

    return JSONResponse(content=response)


@app.post("/predict/segmentation")
async def predict_segmentation(file: UploadFile = File(...)):
    """Segmentation only."""
    if predictor is None or predictor.seg_model is None:
        raise HTTPException(503, "Segmentation model not loaded.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image file.")

    results = predictor.predict(img)
    seg = results.get("segmentation")
    if seg is None:
        raise HTTPException(500, "Segmentation failed.")

    return JSONResponse(content={
        "segmentation": seg.tolist() if isinstance(seg, np.ndarray) else seg,
    })
