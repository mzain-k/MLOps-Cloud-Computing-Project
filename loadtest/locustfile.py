import os
import random

from locust import HttpUser, LoadTestShape, constant_throughput, task


class Predictor(HttpUser):
    wait_time = constant_throughput(2)  # each simulated user sends at most 2 requests/second

    def on_start(self):
        self.n_features = self.client.get("/model").json()["n_features"]

    @task
    def predict(self):
        row = [random.random() for _ in range(self.n_features)]
        self.client.post("/predict", json={"features": [row]}, name="/predict")


SCALE = float(os.getenv("TIME_SCALE", "1"))


class StagedLoad(LoadTestShape):
    """10 users (~20 req/s) -> 100 users (~200 req/s) -> back to 10 users."""

    stages = [  # (end time in seconds, users, spawn rate)
        (60, 10, 10),
        (210, 100, 10),
        (330, 10, 10),
    ]

    def tick(self):
        t = self.get_run_time()
        for end, users, rate in self.stages:
            if t < end * SCALE:
                return users, rate
        return None