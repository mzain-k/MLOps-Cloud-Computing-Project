"""Model-serving API: loads the MLflow 'champion' model and hot-reloads when it changes."""
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import List

import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

MODEL_NAME = os.getenv("MODEL_NAME", "digits-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "30"))

log = logging.getLogger("serving")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

REQUESTS = Counter("predict_requests_total", "Prediction requests received")
ERRORS = Counter("predict_errors_total", "Prediction requests that failed")
LATENCY = Histogram(
    "predict_latency_seconds", "Prediction latency in seconds",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
MODEL_VERSION = Gauge("model_version", "Version of the currently loaded model")

state = {"model": None, "version": None, "n_features": None, "loaded_at": None}


def refresh_model() -> None:
    """Load the model behind the alias if its version changed."""
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    if state["version"] == mv.version:
        return
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    state.update(
        model=model,
        version=mv.version,
        n_features=int(model.n_features_in_),
        loaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    MODEL_VERSION.set(int(mv.version))
    log.info("loaded %s version %s (%d features)", MODEL_NAME, mv.version, state["n_features"])


def poll_forever() -> None:
    while True:
        try:
            refresh_model()
            time.sleep(POLL_SECONDS)
        except Exception as exc:  # MLflow not reachable yet, or no champion yet
            log.warning("model refresh failed: %s", exc)
            time.sleep(min(POLL_SECONDS, 5))


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=poll_forever, daemon=True).start()
    yield


app = FastAPI(title="MLOps model serving", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: List[List[float]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return {"status": "ready"}


@app.get("/model")
def model_info():
    return {
        "name": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "version": state["version"],
        "n_features": state["n_features"],
        "loaded_at": state["loaded_at"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    REQUESTS.inc()
    model = state["model"]
    if model is None:
        ERRORS.inc()
        raise HTTPException(status_code=503, detail="model not loaded yet")
    with LATENCY.time():
        X = np.asarray(req.features, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != state["n_features"]:
            ERRORS.inc()
            raise HTTPException(
                status_code=422, detail=f"expected rows of {state['n_features']} features"
            )
        preds = model.predict(X).tolist()
    return {"predictions": preds, "model_version": state["version"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)