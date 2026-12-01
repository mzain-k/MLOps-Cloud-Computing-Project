# Distributed MLOps Platform

**Airflow + Spark + MLflow + Kubernetes/KEDA autoscaled model serving**

Cloud Computing course project (5th semester, Group 03).
A platform that automatically trains machine-learning models, tracks every experiment, keeps versioned models in a registry, promotes the best model to production, and serves it behind an autoscaled Kubernetes service.

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [Architecture](#2-architecture)
3. [Status](#3-status)
4. [Tools and versions](#4-tools-and-versions)
5. [Requirements](#5-requirements)
6. [Folder structure](#6-folder-structure)
7. [Quick start](#7-quick-start)
8. [Ports and logins](#8-ports-and-logins)
9. [Pipeline 1: baseline training](#9-pipeline-1-baseline-training)
10. [Pipeline 2: tuning and automatic promotion](#10-pipeline-2-tuning-and-automatic-promotion)
11. [Pipeline 3: Spark distributed training](#11-pipeline-3-spark-distributed-training)
12. [Model serving on Kubernetes with KEDA](#12-model-serving-on-kubernetes-with-keda)
13. [Load test and scaling measurements](#13-load-test-and-scaling-measurements)
14. [Evaluation metrics: where to find each one](#14-evaluation-metrics-where-to-find-each-one)
15. [Daily start and stop](#15-daily-start-and-stop)
16. [Troubleshooting](#16-troubleshooting)
17. [Design decisions](#17-design-decisions)
18. [Team](#18-team)

---

## 1. What this project does

Think of it as a small factory that makes ML models:

1. A job is started (Airflow, later a web form).
2. **Airflow** runs the steps in order: preprocess, tune, train, evaluate, promote.
3. **Spark** splits training across several workers so it finishes faster.
4. **MLflow** records every attempt (settings, accuracy, time, cost) and keeps model versions.
5. **Silo (MinIO-compatible storage)** stores the model files.
6. The best model gets the alias `champion` in the registry only if it beats the current one.
7. A **FastAPI** server loads the `champion` model. **KEDA** adds or removes copies of it on **Kubernetes** depending on traffic.

Datasets used:
- `digits` (scikit-learn, 8x8 MNIST-like images, 64 features) for the tuning pipeline and serving.
- `covtype` (UCI Covertype, 581,012 rows, 54 features, 7 classes) for Spark. We use 200,000 rows because of limited laptop RAM.

---

## 2. Architecture

```
                    +-----------------------------+
   Trigger  ------> |   Airflow (LocalExecutor)   |
 (UI / API)         |  DAGs: baseline, tune,      |
                    |        spark_train_pipeline |
                    +--------------+--------------+
                                   |
              +--------------------+--------------------+
              |                                         |
     +--------v---------+                    +----------v-----------+
     | scikit-learn jobs|                    |  Spark (driver in    |
     | (tuning, 10 runs)|                    |  Airflow container)  |
     +--------+---------+                    |  local[N] or cluster |
              |                              |  master + workers    |
              |                              +----------+-----------+
              +----------------+-----------------------+
                               |
                      +--------v---------+        +----------------+
                      |      MLflow      |------->| Postgres       |
                      | tracking+registry|        | (metadata)     |
                      +--------+---------+        +----------------+
                               |
                      +--------v---------+
                      |  Silo (S3 API)   |  model files, bucket "mlflow"
                      +------------------+
                               |
                 alias "champion" = production model
                               |
   +---------------------------v----------------------------+
   |  Kubernetes (kind)                                     |
   |   FastAPI serving pods (1..5)  <--- Locust load test   |
   |        ^                                               |
   |   KEDA ScaledObject <--- Prometheus (requests/second)  |
   +--------------------------------------------------------+
```

Deployment works by promotion: when a new model becomes `champion` in MLflow, every serving pod notices within about 15 seconds and loads it without a redeploy.

---

## 3. Status

| Part | Status |
|---|---|
| Docker Compose stack (Airflow, MLflow, Postgres, Silo) | Done and tested |
| Baseline DAG (`train_digits_baseline`) | Done and tested |
| Tuning + promotion DAG (`train_tune_promote`) | Done and tested |
| Spark pipeline (`spark_train_pipeline`), local mode and standalone cluster | Done, quick test passed |
| Serving API (FastAPI, hot reload, Prometheus metrics) | Done, container test passed |
| Kubernetes (kind) + Prometheus + KEDA autoscaling + Locust | Written and validated, end-to-end cluster test in progress |
| Web interface for job submission | Planned |
| Dashboards (experiment comparison, resource usage) | Planned |
| Jupyter notebook integration | Planned |
| Benchmarks, report, demo video | Planned |
| Extensions (GPU, AutoML, federated learning) | Not planned |

---

## 4. Tools and versions

| Tool | Version | Used for |
|---|---|---|
| Apache Airflow | 2.10.2 (Python 3.11) | Orchestration |
| Apache Spark / PySpark | 3.5.8 | Distributed preprocessing and training (MLlib) |
| Java | 17 (OpenJDK) | Required by Spark |
| MLflow | 2.17.2 | Tracking and model registry |
| PostgreSQL | 15 | Airflow and MLflow metadata |
| Silo (MinIO fork) | RELEASE.2026-08-06T00-00-00Z | S3-compatible model storage |
| scikit-learn | 1.5.2 | Models for tuning and serving |
| FastAPI / Uvicorn | 0.165.0 / 0.54.0 | Model-serving API |
| Prometheus | 3.13.5 | Metrics for autoscaling |
| KEDA | 2.20.2 | Event-driven autoscaling |
| Kubernetes (kind node image) | 1.34.3 | Local cluster |
| Locust | 2.47.0 | Load testing |

Important: Spark on the driver (Airflow image) and in the cluster (Spark image) must be the same version and the same Python minor version (3.11).

---

## 5. Requirements

Tested on **Windows 11** with PowerShell and Docker Desktop (WSL2 backend).

- **Docker Desktop** (engine running) with Docker Compose v2.
- **RAM:** 8 GB works only if you close other apps. 16 GB is comfortable.
- **Disk:** about 15 GB free (images are large).
- **Internet** for the first build (several GB of downloads).
- For the Kubernetes part only: **kind** (v0.31 or newer) and **kubectl** (within one minor version of 1.34).

Install kind and kubectl on Windows:

```powershell
winget install Kubernetes.kind
winget install Kubernetes.kubectl
```

Close and reopen PowerShell afterwards so the new PATH is picked up. Check with `kind version` and `kubectl version --client`.

Optional but recommended on low-RAM machines: create `C:\Users\<you>\.wslconfig`:

```ini
[wsl2]
memory=5GB
swap=4GB
```

Then run `wsl --shutdown` and restart Docker Desktop.

On Linux, also create a `.env` file in the project root containing `AIRFLOW_UID=<output of id -u>`. Commands below are PowerShell; on Linux/macOS use `curl` instead of `curl.exe`.

---

## 6. Folder structure

```
cc-mlops/
├── docker-compose.yml          # whole local platform (Airflow, MLflow, Postgres, Silo, Spark cluster)
├── .gitignore
├── airflow/Dockerfile          # Airflow image + Java + PySpark + MLflow client
├── mlflow/Dockerfile           # MLflow server image
├── spark/Dockerfile            # Spark master/worker image
├── initdb/
│   └── 01-create-mlflow-db.sql # creates the "mlflow" database in Postgres
├── dags/
│   ├── train_digits_baseline.py   # pipeline 1
│   ├── train_tune_promote.py      # pipeline 2
│   └── spark_train_pipeline.py    # pipeline 3
├── jobs/                       # Spark job scripts used by pipeline 3
│   ├── spark_common.py
│   ├── spark_prepare.py
│   └── spark_train.py
├── serving/                    # model-serving API
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py
├── k8s/                        # Kubernetes manifests
│   ├── kind-config.yaml
│   ├── serving.yaml
│   ├── prometheus.yaml
│   └── keda-scaledobject.yaml
└── loadtest/                   # Locust load test
    ├── Dockerfile
    └── locustfile.py
```

`logs/` is created automatically by Airflow on first run and should be in `.gitignore` together with `.env`.

---

## 7. Quick start

Run everything from the project root (the folder that contains `docker-compose.yml`).

**1. Clone**

```powershell
git clone <your-repo-url>
cd cc-mlops
```

**2. Make sure Docker Desktop is running** (bottom-left says "Engine running"). Check with:

```powershell
docker ps
```

**3. Build the images** (first time: 10 to 30 minutes, several GB; later builds are cached)

```powershell
docker compose build
```

If a download fails with a token or `EOF` error, simply run the same command again. Finished layers are kept.

**4. Start the platform**

```powershell
docker compose up -d
```

`-d` means "detached": containers run in the background and your terminal stays free.

**5. Check that it is running**

```powershell
docker compose ps
```

You should see `postgres`, `minio`, `mlflow`, `airflow-webserver`, `airflow-scheduler` as running. `minio-init` and `airflow-init` show `Exited (0)`. That is normal: they are one-time setup jobs.

**6. Open the web interfaces** (wait about 30 to 60 seconds after starting): see [Ports and logins](#8-ports-and-logins).

**7. Verify the Java/Spark setup** (optional)

```powershell
docker compose exec airflow-scheduler java -version
docker compose exec airflow-scheduler python -c "import pyspark; print(pyspark.__version__)"
```

Expected: Java 17 and `3.5.8`.

---

## 8. Ports and logins

These are **local development credentials only**. Do not reuse them anywhere real.

| Service | URL | Login |
|---|---|---|
| Airflow | http://localhost:8080 | `admin` / `admin` |
| MLflow | http://localhost:5000 | none |
| Silo console (MinIO-compatible) | http://localhost:9001 | `minioadmin` / `minioadmin123` |
| Silo S3 API | http://localhost:9000 | same as above |
| Spark master UI (profile `cluster` only) | http://localhost:8090 | none |
| Serving API (kind cluster) | http://localhost:8000 | none |
| Prometheus UI (kind cluster) | http://localhost:9090 | none |

In Airflow, if you filter DAGs by tag (for example `day1`) the other DAGs are hidden. Clear the filter to see all.

In MLflow, the `Default` experiment is always empty. Our runs are in `digits-baseline`, `digits-tuning` and `spark-covtype`.

---

## 9. Pipeline 1: baseline training

DAG: `train_digits_baseline`. Smallest end-to-end test of Airflow, MLflow and Silo.

Steps: `preprocess` (load the digits data, scale, split) then `train` (logistic regression, logs to MLflow, registers `digits-classifier`).

Run:
1. Airflow, click the play button on `train_digits_baseline`, then **Trigger**.
2. Parameters: `C` (default 1.0) and `max_iter` (default 200).
3. Both tasks should turn dark green in about a minute.

Check in MLflow:
- Experiment `digits-baseline` has a run with `accuracy` and `train_seconds`.
- **Models** has `digits-classifier`.

---

## 10. Pipeline 2: tuning and automatic promotion

DAG: `train_tune_promote`.

What it does:
1. `preprocess`: loads the digits data and splits it 60 percent train, 20 percent validation, 20 percent test.
2. `make_configs`: builds 10 settings = `C` in {0.01, 0.1, 1, 10, 100} x `max_iter` in {100, 300}.
3. `train_one`: trains each setting as its own parallel task (dynamic task mapping, **2 at a time** to protect RAM). Logs params, `val_accuracy`, `train_seconds` and the model to MLflow experiment `digits-tuning`.
4. `select_best`: picks the best validation accuracy.
5. `evaluate_and_promote`: scores the best model on the untouched test set and compares it with the current `champion`. If it is better by more than `min_improvement` (default 0.0), it is registered as a new version of `digits-classifier` and gets the alias `champion`. Otherwise the log says `REJECTED`.

Run:
1. Trigger `train_tune_promote` in Airflow. Takes about 5 minutes.
2. In MLflow, experiment `digits-tuning` should have 10 runs. Select them all and click **Compare** to see the parallel-coordinates plot.
3. **Models > digits-classifier** should show a version with the alias `champion`.
4. Trigger it again: the `evaluate_and_promote` log should say `REJECTED`, which proves the gate works.

To see the decision in the terminal:

```powershell
docker compose exec airflow-scheduler sh -c 'tail -n 20 $(ls -t /opt/airflow/logs/dag_id=train_tune_promote/*/task_id=evaluate_and_promote/attempt=1.log | head -1)'
```

---

## 11. Pipeline 3: Spark distributed training

DAG: `spark_train_pipeline`. Two tasks:

1. `spark_prepare`: downloads the dataset, converts it with Spark (feature vectors, 60/20/20 split) and writes Parquet files to the shared volume `/data`. If the same dataset and row count were already prepared, this step is skipped.
2. `spark_train`: trains a Spark MLlib multinomial logistic regression, evaluates it, logs everything to MLflow experiment `spark-covtype`, converts the model to scikit-learn (so serving needs no Spark) and registers it as `covtype-classifier` if it beats the current champion.

Trigger parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `dataset` | `covtype` | `covtype` (UCI) or `synthetic` (generated, for quick tests) |
| `rows` | 200000 | Number of rows used |
| `master` | `local[2]` | Where Spark runs: `local[N]` (N threads in one machine) or `spark://spark-master:7077` (cluster) |
| `max_iter` | 30 | Optimizer iterations (used as "epochs") |
| `reg_param` | 0.0 | Regularization |
| `price_per_node_hour` | 0.096 | Assumed cloud price per node-hour in USD (2 vCPU, 8 GB class VM). Check the current provider price before the report |
| `force_prepare` | false | Rebuild the Parquet data even if it exists |

### Quick test (about 1 to 2 minutes)

Trigger `spark_train_pipeline` with `dataset = synthetic`, `rows = 30000`, `max_iter = 20`. Both tasks turn green. The `spark_train` log ends with a line like:

```
[train] PROMOTED v1 test_acc=0.6875 champion=None nodes=1 cores=2 train_s=7.3 iters=20
```

### Real run

Trigger with the defaults (`covtype`, 200000 rows). The first run downloads the dataset (about 11 MB) and takes longer.

### Scaling experiment (workers vs time)

Local mode (simulated workers, one machine): run the DAG with `master` = `local[1]`, `local[2]`, `local[4]` using the same `rows` and `max_iter`.

Real cluster mode (separate containers):

```powershell
docker compose --profile cluster up -d --scale spark-worker=1
```

Open http://localhost:8090 and confirm 1 worker is alive. Trigger with `master = spark://spark-master:7077`. Then:

```powershell
docker compose --profile cluster up -d --scale spark-worker=2
```

Confirm 2 workers, trigger again. Compare the runs in MLflow (`spark-covtype`, select runs, **Compare**). Each worker has 2 cores and 512 MB for executors.

Stop the cluster when finished:

```powershell
docker compose --profile cluster stop spark-worker spark-master
```

Notes:
- All workers share one laptop CPU, so speedup flattens quickly. This is expected and should be discussed honestly in the report.
- A cluster run may print `REJECTED`. That only means it did not beat the current champion. The metrics are still logged.
- Metrics logged per run: `train_seconds`, `iterations`, `seconds_per_iteration`, `throughput_rows_per_s` (rows x iterations / seconds), `cost_usd`, `cost_per_iteration_usd`, `val_accuracy`, `test_accuracy`, plus params `nodes`, `total_cores`, `master`, and the `objective` curve (convergence).
- Cost formula: `nodes x (train_seconds / 3600) x price_per_node_hour`.

---

## 12. Model serving on Kubernetes with KEDA

The serving app (`serving/app.py`) loads `models:/digits-classifier` at the alias `champion` from MLflow, checks every 15 seconds if the alias moved, and hot-reloads. Endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /ready` | 200 only when a model is loaded |
| `GET /model` | model name, alias, version, number of features |
| `POST /predict` | body `{"features": [[...64 numbers...]]}` returns predictions and model version |
| `GET /metrics` | Prometheus metrics (request counter, latency histogram, CPU, memory) |

**RAM warning.** The Kubernetes part cannot run together with Airflow and Spark on an 8 GB laptop. MLflow, Postgres and Silo must keep running (the serving pods load the model from MLflow).

### Step 0: free RAM

```powershell
docker compose --profile cluster stop spark-worker spark-master
docker compose stop airflow-webserver airflow-scheduler
docker compose up -d mlflow
docker compose ps
```

Do **not** run a plain `docker compose stop` here. It would also stop MLflow. In MLflow (http://localhost:5000), check that `digits-classifier` has the alias `champion` (run pipeline 2 first if not).

### Step 1: build and test the serving image alone

```powershell
docker build -t mlops-serving:1 ./serving
docker run --rm -d --name serving-test -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 mlops-serving:1
Start-Sleep -Seconds 15
curl.exe -s http://localhost:8000/ready
curl.exe -s http://localhost:8000/model
$body = '{"features": [[' + ((1..64 | ForEach-Object { '0.5' }) -join ',') + ']]}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
docker stop serving-test
```

Expected: `{"status":"ready"}`, the model info, then a prediction. Stop `serving-test` before the next step because it uses port 8000.

### Step 2: create the Kubernetes cluster

```powershell
kind create cluster --name mlops --config k8s/kind-config.yaml
kubectl get nodes
```

The first run downloads the node image (about 380 MB) and can take 10 minutes. Expect one node with status `Ready`.

### Step 3: check that pods can reach MLflow on your PC

```powershell
kubectl run curltest --rm -it --restart=Never --image=curlimages/curl -- curl -s http://host.docker.internal:5000/health
```

Expected output: `OK`. If it fails, stop here and fix this first.

### Step 4: deploy serving, Prometheus and KEDA

```powershell
kind load docker-image mlops-serving:1 --name mlops
kubectl apply -f k8s/serving.yaml
kubectl rollout status deployment/digits-serving
curl.exe -s http://localhost:8000/model

kubectl apply -f k8s/prometheus.yaml
kubectl rollout status deployment/prometheus

kubectl apply --server-side -f https://github.com/kedacore/keda/releases/download/v2.20.2/keda-2.20.2.yaml
kubectl wait --for=condition=available deployment --all -n keda --timeout=300s
kubectl apply -f k8s/keda-scaledobject.yaml
kubectl get scaledobject
kubectl get hpa
```

Checks:
- http://localhost:9090/targets shows `digits-serving` with 1 target **UP**.
- `kubectl get scaledobject` shows `READY True`.
- `kubectl get hpa` shows `keda-hpa-digits-serving`.

How scaling is configured (`k8s/keda-scaledobject.yaml`):
- Signal: `sum(rate(predict_requests_total[30s]))` (total requests per second).
- Target: 40 requests per second per replica, so replicas = `ceil(rps / 40)`.
- Minimum 1, maximum 5 replicas. KEDA checks every 10 seconds. Scale-down waits 60 seconds of stable low traffic.

### Test automatic deployment of a new model

While the cluster is running, start Airflow again (`docker compose up -d`) and trigger `train_tune_promote` with `min_improvement = -1`. When a new version becomes `champion`, check:

```powershell
curl.exe -s http://localhost:8000/model
```

The version changes within about 15 seconds with no redeploy.

### Cleanup

```powershell
kind delete cluster --name mlops
docker compose up -d
```

---

## 13. Load test and scaling measurements

The Locust test ramps from 10 users (about 20 requests per second) to 100 users (about 200 requests per second) and back, over about 5.5 minutes. Each simulated user sends at most 2 requests per second, so the load is predictable.

Open two PowerShell windows.

**Window A:** records the number of ready replicas every 5 seconds into `scale_log.txt`:

```powershell
while ($true) { $t = Get-Date -Format "HH:mm:ss"; $r = kubectl get deploy digits-serving -o jsonpath="{.status.readyReplicas}"; "$t replicas=$r" | Tee-Object -Append -FilePath scale_log.txt; Start-Sleep -Seconds 5 }
```

**Window B:** runs the load test from a container on the same Docker network as the cluster:

```powershell
docker build -t mlops-loadtest:1 ./loadtest
docker run --rm --network kind -v "${PWD}/loadtest:/mnt/locust" mlops-loadtest:1 -f /mnt/locust/locustfile.py --headless --host http://mlops-control-plane:30080 --csv results --csv-full-history
```

Press `Ctrl+C` in Window A when finished.

Expected:
- 0 to 60 seconds: about 20 requests per second, 1 replica.
- After the ramp: about 200 requests per second, replicas rise toward 5 within roughly 1 to 2 minutes.
- After the load drops: replicas fall back toward 1 after about 1 to 2 minutes.
- Locust prints `0 failures`.

Output files: `loadtest/results_stats.csv` (latency percentiles) and `loadtest/results_stats_history.csv` (latency and request rate over time). Do not commit these generated files.

Scale-out time = time from the start of the ramp until `scale_log.txt` first shows the target replica count.

Because the load generator, the cluster and the database share one laptop, latency numbers are relative, not absolute cloud numbers.

---

## 14. Evaluation metrics: where to find each one

| Required metric | Where to find it |
|---|---|
| Training job throughput | MLflow `spark-covtype` runs, metric `throughput_rows_per_s` |
| Model convergence time | `train_seconds`, and the `objective` curve of each run |
| Cost per training epoch | `cost_per_iteration_usd` (an iteration is the epoch equivalent for the LBFGS optimizer) |
| Scalability (worker nodes vs time) | Compare `spark-covtype` runs by params `nodes` / `total_cores` against `train_seconds` |
| CPU utilization | Prometheus query `sum(rate(process_cpu_seconds_total[30s]))` (serving pods), or `docker stats` for the Spark containers |
| Serving latency | `loadtest/results_stats.csv` and `results_stats_history.csv` |
| Serving scale-out time | `scale_log.txt` (replicas over time) plus the Prometheus graph |

---

## 15. Daily start and stop

**Start**

```powershell
# 1. Open Docker Desktop and wait for "Engine running"
docker compose up -d
```

**Stop for the day** (keeps all data)

```powershell
kind delete cluster --name mlops        # only if you created the cluster
docker compose --profile cluster stop   # stops everything, including the Spark cluster
```

Then quit Docker Desktop and run `wsl --shutdown` to free the RAM it keeps.

**Never run** `docker compose down -v`. The `-v` deletes the volumes, which wipes all MLflow runs, models and Airflow history.

**Full reset (deletes all data on purpose):**

```powershell
docker compose --profile cluster down -v
```

---

## 16. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `failed to connect to the docker API ... dockerDesktopLinuxEngine` | Docker Desktop is not running. Open it and wait for "Engine running". |
| `pull access denied for minio/minio` or `minio/mc` | MinIO removed its official Docker Hub images. We use **Silo** (a MinIO fork, same S3 API). Do not switch back. |
| `failed to fetch oauth token ... EOF` during pulls | Network dropped while talking to Docker Hub. Rerun the same command, try a different network or hotspot, or set DNS to 1.1.1.1 and 8.8.8.8. Downloaded layers are cached. |
| `yaml: ... mapping key "image" already defined` | Indentation or tab problem in `docker-compose.yml`. Use spaces only. Validate with `docker compose config --quiet`. |
| MLflow container exits with `FallbackAsyncAdaptedQueuePool` | SQLAlchemy too new. `mlflow/Dockerfile` pins `sqlalchemy<2.1`. Rebuild: `docker compose build mlflow`. |
| New DAG not visible in Airflow | Clear the tag filter. Then `docker compose restart airflow-scheduler`. Check `docker compose exec airflow-scheduler airflow dags list-import-errors`. |
| Task fails with `float() argument ... NoneType` or `C parameter ... Got '1.0'` | Airflow form values arrive as text or empty. The DAG code already converts them. Make sure you use the latest DAG files. |
| `spark_train` or `spark_prepare` fails with out-of-memory | Close other apps, raise WSL memory in `.wslconfig`, use fewer `rows`, or stop `airflow-webserver` during Spark runs. |
| Cluster-mode Spark job hangs or cannot connect | Check http://localhost:8090 shows at least one worker. Executors must reach the driver at `airflow-scheduler`. Paste `docker compose logs spark-master spark-worker`. |
| `/ready` returns 503 in serving | MLflow is not running, or `digits-classifier` has no `champion` alias. Check `docker logs serving-test` or `kubectl logs deploy/digits-serving`. |
| `kind` not recognized after installing | Restart PowerShell (or VS Code) so the new PATH loads. |
| `k8s/kind-config.yaml` not found | File name typo or wrong folder. Run commands from the project root. |
| Port already in use (8000, 8080, 9090, 5000) | Stop the program using it, for example `docker stop serving-test` before creating the kind cluster. |
| Pods cannot reach MLflow | Re-run the `curltest` check in section 12. MLflow must be running and published on port 5000. |
| VS Code shows "Import could not be resolved" warnings | Harmless. Libraries are installed inside Docker, not on your PC. |
| Very slow first build | Normal (Airflow, Spark, Java, PySpark downloads). Do not cancel. A cancelled `pip install` step restarts from zero. |

---

## 17. Design decisions

- **LocalExecutor for Airflow:** runs tasks on one machine and avoids Celery/Redis, to fit in 8 GB of RAM. In production, use CeleryExecutor or KubernetesExecutor to spread tasks across nodes.
- **Task concurrency limit of 2:** protects memory (resource scheduling on a single node).
- **Silo instead of MinIO:** upstream MinIO stopped publishing its Docker images. Everything uses only the S3 API, so the storage engine can be swapped (AWS S3, Azure Blob) by changing one endpoint.
- **Postgres separate from object storage:** small structured records and large model files have different access patterns and scale separately.
- **Train/validation/test split:** the best model is chosen on validation data and judged once on test data, to avoid data leakage.
- **Promotion gate with alias `champion`:** serving always asks for the alias, so promoting a model is a metadata change.
- **Spark model converted to scikit-learn:** serving does not need Spark, so the image stays small and scales fast.
- **Hot reload instead of kubectl from Airflow:** pods poll the registry. No cluster credentials are needed inside Airflow.
- **KEDA with a Prometheus trigger (requests per second):** scales on real demand, not only CPU. Minimum replicas is 1 (no scale-to-zero, because the model takes a moment to load).
- **Shared Docker volume for Spark data:** stands in for cloud object storage in this local setup.
- **Spark uses 200,000 rows of Covertype:** fits laptop RAM while still showing distributed behavior.

---

## 18. Team

Group 03, Cloud Computing course:
- Muhammad Zain Khan
- Diyan Ghani Khan
- Zakir Ullah

Assigned Apache projects: Apache Airflow + Apache Spark.