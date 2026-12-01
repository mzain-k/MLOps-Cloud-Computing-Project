from datetime import datetime

from airflow.decorators import dag, task


@dag(
    dag_id="train_digits_baseline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    params={"C": 1.0, "max_iter": 200},
    tags=["mlops", "day1"],
)
def train_digits_baseline():
    @task
    def preprocess() -> str:
        import os

        import numpy as np
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        X, y = load_digits(return_X_y=True)
        X = X / 16.0  # scale pixels to [0, 1]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        os.makedirs("/tmp/data", exist_ok=True)
        path = "/tmp/data/digits.npz"
        np.savez(path, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)
        return path

    @task
    def train(path: str) -> str:
        import time

        import mlflow
        import mlflow.sklearn
        import numpy as np
        from airflow.operators.python import get_current_context
        from sklearn.linear_model import LogisticRegression

        p = get_current_context()["params"]
        d = np.load(path)

        mlflow.set_experiment("digits-baseline")
        with mlflow.start_run() as run:
            C = float(p["C"])
            max_iter = int(p["max_iter"])
            mlflow.log_params({"C": C, "max_iter": max_iter})
            model = LogisticRegression(C=C, max_iter=max_iter)
            t0 = time.time()
            model.fit(d["Xtr"], d["ytr"])
            mlflow.log_metric("train_seconds", time.time() - t0)
            mlflow.log_metric("accuracy", model.score(d["Xte"], d["yte"]))
            mlflow.sklearn.log_model(
                model, "model", registered_model_name="digits-classifier"
            )
            return run.info.run_id

    train(preprocess())


train_digits_baseline()
