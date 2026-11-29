"""FastAPI service that serves the trained model (run: uvicorn api:app)."""
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
# Prefer the portable bundle (XGBoost model kept in its own .ubj file), which loads on Windows as well as Linux.
# The original Colab pickle (ids_bundle.joblib) only loads on Linux because of how XGBoost pickles its state.
DEFAULT_BUNDLE = HERE / "ids_bundle_portable.joblib"
if not DEFAULT_BUNDLE.exists():
    DEFAULT_BUNDLE = HERE / "ids_bundle.joblib"
BUNDLE_FILE = Path(os.environ.get("IDS_BUNDLE", DEFAULT_BUNDLE))
bundle = joblib.load(BUNDLE_FILE)
MODEL = bundle.get("model")
if MODEL is None:
    from xgboost import XGBClassifier
    MODEL = XGBClassifier()
    MODEL.load_model(BUNDLE_FILE.with_name(bundle["model_file"]))
FEATURES, CLASSES = bundle["features"], bundle["classes"]
IFOREST, IF_THRESHOLD = bundle["iforest"], bundle["if_threshold"]

app = FastAPI(title="IoT Intrusion Detection API", version="1.0")


class Record(BaseModel):
    features: dict[str, float]


class Batch(BaseModel):
    records: list[dict[str, float]]


def classify(rows: list[dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    missing = [f for f in FEATURES if f not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    X = frame[FEATURES].to_numpy(np.float32)
    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba(X)
        pred, confidence = proba.argmax(axis=1), proba.max(axis=1)
    else:
        pred, confidence = MODEL.predict(X), np.full(len(X), np.nan)
    anomaly = -IFOREST.score_samples(X)
    results = []
    for p, c, a in zip(pred, confidence, anomaly):
        label = CLASSES[int(p)]
        flag = bool(a > IF_THRESHOLD)
        results.append({"label": label, "confidence": None if np.isnan(c) else round(float(c), 4),
                        "anomaly_score": round(float(a), 4), "anomaly_flag": flag,
                        "alert": label != "Benign" or flag})
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["model_name"], "features": len(FEATURES)}


@app.post("/predict")
def predict(record: Record):
    start = time.perf_counter()
    result = classify([record.features])[0]
    result["processing_ms"] = round(1000 * (time.perf_counter() - start), 3)
    return result


@app.post("/predict_batch")
def predict_batch(batch: Batch):
    start = time.perf_counter()
    results = classify(batch.records)
    return {"results": results, "processing_ms": round(1000 * (time.perf_counter() - start), 3)}
