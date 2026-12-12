import io
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from redis import Redis
from rq import Queue, Worker

# CONFIG & PATHS
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "data" / "processed" / "rf_final_model_genes.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("QUEUE_NAME", "subtype_predictions")

DEFAULT_NAMES = {
    "LumA": "Luminal A",
    "LumB": "Luminal B",
    "Her2": "HER2-enriched",
    "Basal": "Basal-like",
    "Normal": "Normal-like",
}

# Lazy-loaded model cache inside each worker process
_model = None
_gene_columns: list[str] = []
_subtype_names: dict[str, str] = DEFAULT_NAMES.copy()


def get_model_bundle() -> tuple[Any, list[str], dict[str, str]]:
    """Load the Random Forest model artifact once per worker process."""
    global _model, _gene_columns, _subtype_names

    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model file not found at {MODEL_PATH}")

        loaded = joblib.load(MODEL_PATH)
        if isinstance(loaded, dict):
            _model = loaded["model"]
            _gene_columns = list(loaded.get("genes", []))
            _subtype_names = {**DEFAULT_NAMES, **loaded.get("names", {})}
        else:
            _model = loaded
            _gene_columns = list(getattr(_model, "feature_names_in_", []))
            _subtype_names = DEFAULT_NAMES.copy()

        if not _gene_columns:
            raise RuntimeError("No gene feature names found in the model artifact.")

    return _model, _gene_columns, _subtype_names


def _parse_patient_csv_bytes(raw_bytes: bytes, gene_columns: list[str]) -> pd.DataFrame:
    """Parse CSV bytes into a numeric DataFrame aligned to the model's gene order."""
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty:
        raise ValueError("Uploaded CSV contains no patient rows.")

    if df.columns[0] not in gene_columns and not pd.api.types.is_numeric_dtype(df.iloc[:, 0]):
        df = df.set_index(df.columns[0])

    aligned = df.reindex(columns=gene_columns, fill_value=0.0).apply(
        pd.to_numeric, errors="coerce"
    )
    if aligned.isna().any().any():
        raise ValueError("Patient data contains non-numeric or missing values in gene columns.")

    return aligned.astype(np.float32)


def run_batch_prediction(raw_bytes: bytes) -> dict[str, Any]:
    """Worker job: score a batch CSV and return subtype percentages sorted high to low."""
    model, gene_columns, subtype_names = get_model_bundle()
    patients_df = _parse_patient_csv_bytes(raw_bytes, gene_columns)

    probs = model.predict_proba(patients_df)
    classes = list(model.classes_)

    results = []
    for idx, row_probs in enumerate(probs):
        ranked = []
        for cls_code, prob in zip(classes, row_probs):
            pct = round(float(prob) * 100.0, 2)
            ranked.append(
                {
                    "subtype_code": cls_code,
                    "subtype_name": subtype_names.get(cls_code, cls_code),
                    "probability_pct": pct,
                }
            )

        # Sort from highest percentage to lowest percentage
        ranked.sort(key=lambda item: item["probability_pct"], reverse=True)

        results.append(
            {
                "patient_id": str(patients_df.index[idx]),
                "top_subtype": ranked[0],
                "subtypes": ranked,
            }
        )

    return {
        "num_patients": len(results),
        "predictions": results,
    }


def start_worker() -> None:
    """Start an RQ worker listening for queued batch prediction jobs."""
    redis_conn = Redis.from_url(REDIS_URL)
    queue = Queue(QUEUE_NAME, connection=redis_conn)
    # Note: On Windows, SimpleWorker avoids os.fork(); in Linux Docker containers,
    # standard Worker works well. Using Worker here matches standard RQ usage.
    worker = Worker([queue], connection=redis_conn)
    worker.work()


if __name__ == "__main__":
    start_worker()