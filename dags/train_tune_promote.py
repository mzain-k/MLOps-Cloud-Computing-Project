from datetime import datetime
from itertools import product

from airflow.decorators import dag, task

EXPERIMENT = "digits-tuning"
MODEL_NAME = "digits-classifier"
ALIAS = "champion"
GRID = {"C": [0.01, 0.1, 1, 10, 100], "max_iter": [100, 300]}  # 5 x 2 = 10 configs


@dag(
    dag_id="train_tune_promote",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    params={"min_improvement": 0.0},
    tags=["mlops", "day2"],
)
def train_tune_promote():
    @task
    def preprocess() -> str:
        import os

        import mlflow
        import numpy as np
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        mlflow.set_experiment(EXPERIMENT)  # create once here to avoid a race later

        X, y = load_digits(return_X_y=True)
        X = X / 16.0
        # 60% train / 20% validation / 20% test
        Xtr, Xtmp, ytr, ytmp = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y
        )
        Xva, Xte, yva, yte = train_test_split(
            Xtmp, ytmp, test_size=0.5, random_state=42, stratify=ytmp
        )
        os.makedirs("/tmp/data", exist_ok=True)
        path = "/tmp/data/digits_split.npz"
        np.savez(path, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte)
        return path

    @task
    def make_configs() -> list[dict]:
        return [
            {"C": c, "max_iter": m} for c, m in product(GRID["C"], GRID["max_iter"])
        ]

    @task(max_active_tis_per_dagrun=2)  # at most 2 copies run at the same time
    def train_one(cfg: dict, path: str) -> dict:
        import time

        import mlflow
        import mlflow.sklearn
        import numpy as np
        from airflow.operators.python import get_current_context
        from sklearn.linear_model import LogisticRegression

        d = np.load(path)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"C={cfg['C']}_it={cfg['max_iter']}") as run:
            mlflow.set_tag("airflow_run_id", get_current_context()["run_id"])
            mlflow.log_params(cfg)
            model = LogisticRegression(**cfg)
            t0 = time.time()
            model.fit(d["Xtr"], d["ytr"])
            mlflow.log_metric("train_seconds", time.time() - t0)
            val_acc = model.score(d["Xva"], d["yva"])
            mlflow.log_metric("val_accuracy", val_acc)
            mlflow.sklearn.log_model(model, "model")
            return {"run_id": run.info.run_id, "val_accuracy": val_acc, **cfg}

    @task
    def select_best(results) -> dict:
        return max(list(results), key=lambda r: r["val_accuracy"])

    @task
    def evaluate_and_promote(best: dict, path: str) -> str:
        import mlflow
        import mlflow.sklearn
        import numpy as np
        from airflow.operators.python import get_current_context
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient

        # 0) get the minimum improvement required
        min_gain = float(get_current_context()["params"].get("min_improvement") or 0.0)
        d = np.load(path)
        client = MlflowClient()

        # 1) score the candidate on the untouched test set
        candidate = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
        cand_acc = candidate.score(d["Xte"], d["yte"])
        client.log_metric(best["run_id"], "test_accuracy", cand_acc)

        # 2) is there a current champion?
        try:
            client.get_model_version_by_alias(MODEL_NAME, ALIAS)
            has_champion = True
        except MlflowException:
            has_champion = False

        champ_acc = None
        if has_champion:
            champ = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
            champ_acc = champ.score(d["Xte"], d["yte"])

        # 3) the gate
        if not has_champion or cand_acc > champ_acc + min_gain:
            mv = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)
            client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
            return f"PROMOTED v{mv.version}: test_acc={cand_acc:.4f} (champion was {champ_acc})"
        return f"REJECTED: candidate {cand_acc:.4f} vs champion {champ_acc:.4f}"

    path = preprocess()
    results = train_one.partial(path=path).expand(cfg=make_configs())
    best = select_best(results)
    evaluate_and_promote(best, path)


train_tune_promote()