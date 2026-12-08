"""Distributed training with Spark MLlib, tracked and registered in MLflow."""
import argparse
import threading
import time

import mlflow
import mlflow.sklearn
import numpy as np
import psutil
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

class ResourceSampler(threading.Thread):
    """Samples CPU % and memory of the whole machine (Docker VM) once per second."""

    def __init__(self, interval: float = 1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.cpu, self.mem = [], []
        self._stop_evt = threading.Event()

    def run(self):
        psutil.cpu_percent(None)  # first call only primes the counter
        while not self._stop_evt.wait(self.interval):
            self.cpu.append(psutil.cpu_percent(None))
            self.mem.append(psutil.virtual_memory().used / 1e6)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--master", default="local[2]")
    p.add_argument("--dataset", default="covtype")
    p.add_argument("--rows", type=int, default=200000)
    p.add_argument("--data-dir", default="/data")
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--reg-param", type=float, default=0.0)
    p.add_argument("--price-per-node-hour", type=float, default=0.096)
    p.add_argument("--experiment", default="spark-covtype")
    p.add_argument("--model-name", default="covtype-classifier")
    p.add_argument("--min-improvement", type=float, default=0.0)
    a = p.parse_args()

    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator

    from spark_common import make_spark

    base = f"{a.data_dir}/prepared/{a.dataset}_{a.rows}"
    spark = make_spark("train", a.master)

    train = spark.read.parquet(f"{base}/train").cache()
    val = spark.read.parquet(f"{base}/val").cache()
    test = spark.read.parquet(f"{base}/test").cache()
    n_train = train.count()  # materialise the cache so I/O is not counted as training time
    val.count()
    test.count()

    lr = LogisticRegression(
        featuresCol="features", labelCol="label",
        maxIter=a.max_iter, regParam=a.reg_param, family="multinomial",
    )
    sampler = ResourceSampler()
    sampler.start()
    t0 = time.time()
    model = lr.fit(train)
    train_seconds = time.time() - t0
    sampler.stop()

    iters = int(model.summary.totalIterations)
    acc = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    val_acc = acc.evaluate(model.transform(val))
    test_acc = acc.evaluate(model.transform(test))

    sc = spark.sparkContext
    nodes = max(1, sc._jsc.sc().getExecutorMemoryStatus().size() - 1)
    total_cores = int(sc.defaultParallelism)
    coef = model.coefficientMatrix.toArray()
    intercept = model.interceptVector.toArray()
    objective = list(model.summary.objectiveHistory)
    spark.stop()

    # Spark model -> scikit-learn model, so the serving container needs no Spark
    from sklearn.linear_model import LogisticRegression as SkLR

    sk = SkLR()
    sk.classes_ = np.arange(coef.shape[0])
    sk.coef_ = coef
    sk.intercept_ = intercept
    sk.n_features_in_ = coef.shape[1]

    cost = nodes * (train_seconds / 3600.0) * a.price_per_node_hour

    mlflow.set_experiment(a.experiment)
    with mlflow.start_run(run_name=f"{a.master}|{a.rows}rows") as run:
        mlflow.log_params({
            "master": a.master, "dataset": a.dataset, "rows": a.rows,
            "max_iter": a.max_iter, "reg_param": a.reg_param,
            "nodes": nodes, "total_cores": total_cores,
            "price_per_node_hour": a.price_per_node_hour,
        })
        mlflow.log_metrics({
            "train_seconds": train_seconds,
            "iterations": iters,
            "seconds_per_iteration": train_seconds / max(iters, 1),
            "throughput_rows_per_s": n_train * iters / train_seconds,
            "cost_usd": cost,
            "cost_per_iteration_usd": cost / max(iters, 1),
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "test_accuracy": test_acc,
            "cpu_util_avg": sum(sampler.cpu) / len(sampler.cpu) if sampler.cpu else 0.0,
            "cpu_util_max": max(sampler.cpu, default=0.0),
            "mem_used_mb_max": max(sampler.mem, default=0.0),
        })
        for step, value in enumerate(objective):
            mlflow.log_metric("objective", value, step=step)
        mlflow.sklearn.log_model(sk, "model")

        # promotion gate: compare test accuracy with the current champion
        client = MlflowClient()
        champ_acc = None
        try:
            mv = client.get_model_version_by_alias(a.model_name, "champion")
            champ_acc = client.get_run(mv.run_id).data.metrics.get("test_accuracy")
        except MlflowException:
            pass
        if champ_acc is None or test_acc > champ_acc + a.min_improvement:
            new = mlflow.register_model(f"runs:/{run.info.run_id}/model", a.model_name)
            client.set_registered_model_alias(a.model_name, "champion", new.version)
            verdict = f"PROMOTED v{new.version}"
        else:
            verdict = "REJECTED"
        print(
            f"[train] {verdict} test_acc={test_acc:.4f} champion={champ_acc} "
            f"nodes={nodes} cores={total_cores} train_s={train_seconds:.1f} iters={iters}"
        )


if __name__ == "__main__":
    main()