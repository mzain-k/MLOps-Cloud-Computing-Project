FROM apache/airflow:2.10.2-python3.11
RUN pip install --no-cache-dir mlflow-skinny==2.17.2 scikit-learn==1.5.2
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data && chown 50000:0 /data
USER airflow
RUN pip install --no-cache-dir pyspark==3.5.8