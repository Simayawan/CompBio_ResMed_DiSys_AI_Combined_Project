import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from locust import HttpUser, between, task

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE_CSV = BASE_DIR / "data" / "processed" / "sample_3_patients.csv"
SAMPLE_CSV_PATH = Path(os.getenv("SAMPLE_CSV_PATH", str(DEFAULT_SAMPLE_CSV)))


def _load_sample_csv_bytes() -> bytes:
    """Load sample_3_patients.csv if present; otherwise build a small synthetic gene CSV."""
    if SAMPLE_CSV_PATH.exists():
        return SAMPLE_CSV_PATH.read_bytes()

    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.uniform(0, 1000, size=(3, 5)),
        index=["TCGA-TEST-01", "TCGA-TEST-02", "TCGA-TEST-03"],
        columns=["ARHGEF10L", "HIF3A", "RNF17", "RNF10", "RNF11"],
    )
    buf = io.StringIO()
    df.to_csv(buf)
    return buf.getvalue().encode("utf-8")


CSV_BYTES = _load_sample_csv_bytes()


class BreastCancerSubtypeUser(HttpUser):
    # Wait 1–3 seconds between simulated user actions
    wait_time = between(1, 3)

    @task(2)
    def check_health(self) -> None:
        self.client.get("/health", name="GET /health")

    @task(5)
    def predict_sync(self) -> None:
        files = {"file": ("sample_3_patients.csv", CSV_BYTES, "text/csv")}
        with self.client.post(
            "/predict",
            files=files,
            name="POST /predict",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text}")
                return
            payload = resp.json()
            if payload.get("num_patients", 0) < 1:
                resp.failure("No predictions returned in response")

    @task(2)
    def predict_batch_enqueue(self) -> None:
        files = {"file": ("sample_3_patients.csv", CSV_BYTES, "text/csv")}
        with self.client.post(
            "/predict/batch",
            files=files,
            name="POST /predict/batch",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Batch enqueue failed ({resp.status_code}): {resp.text}")
                return
            job_id = resp.json().get("job_id")
            if job_id:
                self.client.get(f"/jobs/{job_id}", name="GET /jobs/{job_id}")