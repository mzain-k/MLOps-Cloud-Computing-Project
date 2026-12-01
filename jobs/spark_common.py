import os

from pyspark.sql import SparkSession


def make_spark(app_name: str, master: str) -> SparkSession:
    """Create a SparkSession that works in local mode and in the standalone cluster."""
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", "768m")
        .config("spark.executor.memory", "512m")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
    )
    if master.startswith("spark://"):
        # The driver runs inside the Airflow container; executors must be able to reach it.
        builder = builder.config(
            "spark.driver.host", os.environ.get("SPARK_DRIVER_HOST", "localhost")
        ).config("spark.driver.bindAddress", "0.0.0.0")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark