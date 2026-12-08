"""Web interface: submit pipeline jobs to Airflow and compare experiments from MLflow."""
import os
from pathlib import Path
from urllib.parse import quote

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

AIRFLOW_URL = os.getenv("AIRFLOW_URL", "http://airflow-webserver:8080")
AIRFLOW_AUTH = (os.getenv("AIRFLOW_USER", "admin"), os.getenv("AIRFLOW_PASSWORD", "admin"))
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://mlflow:5000")
PUBLIC_AIRFLOW_URL = os.getenv("PUBLIC_AIRFLOW_URL", "http://localhost:8080")
PUBLIC_MLFLOW_URL = os.getenv("PUBLIC_MLFLOW_URL", "http://localhost:5000")
TIMEOUT = 15

PIPELINES = {
    "tune_promote": {
        "dag_id": "train_tune_promote",
        "title": "Tune + promote (digits, scikit-learn, 10 parallel trainings)",
        "fields": [
            {"name": "min_improvement", "label": "Minimum improvement to promote",
             "type": "number", "default": 0.0, "min": -1.0, "max": 1.0},
        ],
    },
    "spark_train": {
        "dag_id": "spark_train_pipeline",
        "title": "Spark distributed training (Covertype)",
        "fields": [
            {"name": "dataset", "label": "Dataset", "type": "select",
             "options": ["covtype", "synthetic"], "default": "covtype"},
            {"name": "rows", "label": "Rows", "type": "integer",
             "default": 200000, "min": 1000, "max": 581012},
            {"name": "master", "label": "Spark master (where it runs)", "type": "select",
             "options": ["local[1]", "local[2]", "local[4]", "spark://spark-master:7077"],
             "default": "local[2]"},
            {"name": "max_iter", "label": "Max iterations (epochs)", "type": "integer",
             "default": 30, "min": 1, "max": 500},
        ],
    },
    "baseline": {
        "dag_id": "train_digits_baseline",
        "title": "Baseline (digits, one logistic regression)",
        "fields": [
            {"name": "C", "label": "C (regularization strength)", "type": "number",
             "default": 1.0, "min": 0.0001, "max": 1000},
            {"name": "max_iter", "label": "Max iterations", "type": "integer",
             "default": 200, "min": 1, "max": 5000},
        ],
    },
}
EXPERIMENTS = {"spark-covtype", "digits-tuning", "digits-baseline"}

app = FastAPI(title="MLOps web interface")


def airflow(method, path, **kwargs):
    try:
        return requests.request(
            method, f"{AIRFLOW_URL}/api/v1{path}", auth=AIRFLOW_AUTH, timeout=TIMEOUT, **kwargs
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Airflow is not reachable: {exc}")


def mlflow(method, path, **kwargs):
    try:
        return requests.request(
            method, f"{MLFLOW_URL}/api/2.0/mlflow{path}", timeout=TIMEOUT, **kwargs
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"MLflow is not reachable: {exc}")


def clean_params(pipeline: dict, values: dict) -> dict:
    spec = {f["name"]: f for f in pipeline["fields"]}
    unknown = set(values) - set(spec)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown parameters: {sorted(unknown)}")
    conf = {}
    for name, f in spec.items():
        raw = values.get(name, f["default"])
        try:
            if f["type"] == "integer":
                value = int(raw)
            elif f["type"] == "number":
                value = float(raw)
            else:
                value = str(raw)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail=f"{name}: invalid value {raw!r}")
        if f["type"] in ("integer", "number"):
            if value < f["min"] or value > f["max"]:
                raise HTTPException(
                    status_code=422,
                    detail=f"{name} must be between {f['min']} and {f['max']}",
                )
        if f["type"] == "select" and value not in f["options"]:
            raise HTTPException(status_code=422, detail=f"{name} must be one of {f['options']}")
        conf[name] = value
    return conf


class JobRequest(BaseModel):
    pipeline: str
    params: dict = {}


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/config")
def config():
    return {"airflow": PUBLIC_AIRFLOW_URL, "mlflow": PUBLIC_MLFLOW_URL}


@app.get("/api/pipelines")
def pipelines():
    return [{"key": k, "title": v["title"], "fields": v["fields"]} for k, v in PIPELINES.items()]


@app.post("/api/jobs")
def submit_job(req: JobRequest):
    pipeline = PIPELINES.get(req.pipeline)
    if pipeline is None:
        raise HTTPException(status_code=422, detail="Unknown pipeline")
    conf = clean_params(pipeline, req.params)
    r = airflow("POST", f"/dags/{pipeline['dag_id']}/dagRuns", json={"conf": conf})
    if r.status_code != 200:
        raise HTTPException(
            status_code=502, detail=f"Airflow refused the job ({r.status_code}): {r.text[:300]}"
        )
    run = r.json()
    run_id = run["dag_run_id"]
    return {
        "dag_id": pipeline["dag_id"],
        "run_id": run_id,
        "state": run["state"],
        "conf": conf,
        "url": f"{PUBLIC_AIRFLOW_URL}/dags/{pipeline['dag_id']}/grid?dag_run_id={quote(run_id)}",
    }


@app.get("/api/jobs")
def list_jobs():
    jobs = []
    for p in PIPELINES.values():
        r = airflow("GET", f"/dags/{p['dag_id']}/dagRuns",
                    params={"order_by": "-execution_date", "limit": 5})
        if r.status_code != 200:
            continue  # DAG not present yet
        for run in r.json().get("dag_runs", []):
            run_id = run["dag_run_id"]
            jobs.append({
                "dag_id": p["dag_id"],
                "run_id": run_id,
                "state": run.get("state"),
                "logical": run.get("logical_date") or run.get("execution_date"),
                "start": run.get("start_date"),
                "end": run.get("end_date"),
                "conf": run.get("conf") or {},
                "url": f"{PUBLIC_AIRFLOW_URL}/dags/{p['dag_id']}/grid?dag_run_id={quote(run_id)}",
            })
    jobs.sort(key=lambda j: j["logical"] or "", reverse=True)
    return jobs[:15]


@app.get("/api/runs")
def runs(experiment: str):
    if experiment not in EXPERIMENTS:
        raise HTTPException(status_code=422, detail="Unknown experiment")
    r = mlflow("GET", "/experiments/get-by-name", params={"experiment_name": experiment})
    if r.status_code == 404:
        return {"experiment": experiment, "runs": []}
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"MLflow error {r.status_code}")
    exp_id = r.json()["experiment"]["experiment_id"]
    r = mlflow("POST", "/runs/search", json={
        "experiment_ids": [exp_id],
        "max_results": 100,
        "order_by": ["attributes.start_time DESC"],
    })
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"MLflow error {r.status_code}")
    out = []
    for run in r.json().get("runs", []):
        info, data = run["info"], run.get("data", {})
        if info.get("status") != "FINISHED":
            continue
        out.append({
            "run_id": info["run_id"],
            "name": info.get("run_name"),
            "start": info.get("start_time"),
            "params": {p["key"]: p["value"] for p in data.get("params", [])},
            "metrics": {m["key"]: m["value"] for m in data.get("metrics", [])},
            "url": f"{PUBLIC_MLFLOW_URL}/#/experiments/{exp_id}/runs/{info['run_id']}",
        })
    return {"experiment": experiment, "runs": out}


@app.get("/api/models")
def models():
    r = mlflow("GET", "/registered-models/search", params={"max_results": 100})
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"MLflow error {r.status_code}")
    return [
        {
            "name": m["name"],
            "aliases": [{"alias": a["alias"], "version": a["version"]} for a in m.get("aliases", [])],
            "latest_version": max((int(v["version"]) for v in m.get("latest_versions", [])), default=None),
        }
        for m in r.json().get("registered_models", [])
    ]