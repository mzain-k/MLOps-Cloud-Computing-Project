"""Spark preprocessing: raw dataset -> feature vectors -> train/val/test parquet."""
import argparse
import os
import time

import numpy as np
import pandas as pd


def load_dataset(name: str, rows: int, cache_dir: str):
    rng = np.random.RandomState(42)
    if name == "covtype":
        # UCI Covertype: 581,012 rows, 54 features, 7 classes
        from sklearn.datasets import fetch_covtype

        d = fetch_covtype(data_home=cache_dir)
        X, y = d.data, d.target - 1  # labels 1..7 -> 0..6
    else:
        from sklearn.datasets import make_classification

        X, y = make_classification(
            n_samples=rows, n_features=54, n_informative=20,
            n_classes=7, n_clusters_per_class=1, random_state=42,
        )
    idx = rng.permutation(len(X))[:rows]
    return X[idx].astype(np.float64), y[idx].astype(np.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--master", default="local[2]")
    p.add_argument("--dataset", default="covtype", choices=["covtype", "synthetic"])
    p.add_argument("--rows", type=int, default=200000)
    p.add_argument("--data-dir", default="/data")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    out = f"{a.data_dir}/prepared/{a.dataset}_{a.rows}"
    if os.path.exists(f"{out}/test/_SUCCESS") and not a.force:
        print(f"[prepare] already prepared, skipping: {out}")
        return

    # 1) raw data -> CSV (done before Spark starts, to keep memory low)
    raw_dir = f"{a.data_dir}/raw"
    os.makedirs(raw_dir, exist_ok=True)
    csv_path = f"{raw_dir}/{a.dataset}_{a.rows}.csv"
    X, y = load_dataset(a.dataset, a.rows, f"{a.data_dir}/sk_cache")
    n_feat = X.shape[1]
    cols = [f"f{i}" for i in range(n_feat)]
    df_pd = pd.DataFrame(X, columns=cols)
    df_pd["label"] = y
    df_pd.to_csv(csv_path, index=False)
    del X, y, df_pd

    # 2) Spark: read, assemble features, split, write parquet
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql.functions import col

    from spark_common import make_spark

    spark = make_spark("prepare", a.master)
    t0 = time.time()
    schema = ", ".join(f"{c} double" for c in cols) + ", label int"
    df = spark.read.csv(f"file://{csv_path}", header=True, schema=schema)
    df = VectorAssembler(inputCols=cols, outputCol="features").transform(df)
    df = df.select("features", col("label").cast("double").alias("label")).cache()
    total = df.count()
    train, val, test = df.randomSplit([0.6, 0.2, 0.2], seed=42)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.write.mode("overwrite").parquet(f"{out}/{name}")
    print(f"[prepare] rows={total} features={n_feat} seconds={time.time() - t0:.1f} out={out}")
    spark.stop()


if __name__ == "__main__":
    main()