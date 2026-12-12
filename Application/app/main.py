import io
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from redis import Redis
from rq import Queue
from rq.job import Job

# PATHS & REDIS CONFIG
# Resolve paths relative to this file so it works locally and inside Docker containers.
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "data" / "processed" / "rf_final_model_genes.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

DEFAULT_FRONTEND_PATH = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
FRONTEND_PATH = Path(os.getenv("FRONTEND_PATH", str(DEFAULT_FRONTEND_PATH)))

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("QUEUE_NAME", "subtype_predictions")

DEFAULT_NAMES = {
    "LumA": "Luminal A",
    "LumB": "Luminal B",
    "Her2": "HER2-enriched",
    "Basal": "Basal-like",
    "Normal": "Normal-like",
}

app = FastAPI(title="TCGA-BRCA Subtype Prediction API")

# Global model state loaded once at startup
artifact: dict[str, Any] = {}
model = None
gene_columns: list[str] = []
subtype_names: dict[str, str] = DEFAULT_NAMES.copy()

# Redis connection and job queue for asynchronous batch predictions
redis_conn = Redis.from_url(REDIS_URL)
task_queue = Queue(QUEUE_NAME, connection=redis_conn)


# STARTUP, UI & HEALTH
@app.on_event("startup")
def load_model_artifact() -> None:
    """Load the Random Forest model, ordered gene list, and subtype names once at startup."""
    global artifact, model, gene_columns, subtype_names

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")

    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, dict):
        artifact = loaded
        model = loaded["model"]
        gene_columns = list(loaded.get("genes", []))
        subtype_names = {**DEFAULT_NAMES, **loaded.get("names", {})}
    else:
        model = loaded
        gene_columns = list(getattr(model, "feature_names_in_", []))
        subtype_names = DEFAULT_NAMES.copy()

    if not gene_columns:
        raise RuntimeError("No gene feature names found in the model artifact.")


@app.get("/", response_class=FileResponse)
def serve_frontend() -> FileResponse:
    """Serve the HTML upload interface."""
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Check API readiness and loaded model metadata."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "num_genes": len(gene_columns),
    }


# CSV PARSING & SCORING
def _parse_patient_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Validate and align uploaded patient CSV rows to the exact gene order used in training."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no patient rows.")

    # Use sample/patient ID column as index if column 0 is non-numeric and not a gene
    if df.columns[0] not in gene_columns and not pd.api.types.is_numeric_dtype(df.iloc[:, 0]):
        df = df.set_index(df.columns[0])

    # Align strictly to X_train gene order; fill missing genes with 0.0
    aligned = df.reindex(columns=gene_columns, fill_value=0.0).apply(
        pd.to_numeric, errors="coerce"
    )

    if aligned.isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="Patient data contains non-numeric or missing values in gene columns.",
        )

    return aligned.astype(np.float32)


def _format_predictions(patients_df: pd.DataFrame, probs: np.ndarray, classes: list[Any]) -> list[dict[str, Any]]:
    """Build per-patient subtype probability lists sorted from highest to lowest percentage."""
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

        # Highest percentage first
        ranked.sort(key=lambda item: item["probability_pct"], reverse=True)

        results.append(
            {
                "patient_id": str(patients_df.index[idx]),
                "top_subtype": ranked[0],
                "subtypes": ranked,
            }
        )
    return results


# DIRECT & QUEUED ENDPOINTS
@app.post("/predict")
async def predict_subtypes(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run immediate synchronous subtype prediction for an uploaded patient CSV."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    raw_bytes = await file.read()
    patients_df = _parse_patient_csv(raw_bytes)
    probs = model.predict_proba(patients_df)
    predictions = _format_predictions(patients_df, probs, list(model.classes_))

    return {
        "num_patients": len(predictions),
        "predictions": predictions,
    }


@app.post("/predict/batch")
async def enqueue_batch_prediction(file: UploadFile = File(...)) -> dict[str, Any]:
    """Queue a batch patient CSV onto Redis for a background worker to process."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    job = task_queue.enqueue(
        "Application.app.worker.run_batch_prediction",
        raw_bytes,
        result_ttl=3600,
    )
    return {
        "job_id": job.get_id(),
        "status": job.get_status(),
    }


@app.get("/jobs/{job_id}")
def get_batch_job(job_id: str) -> dict[str, Any]:
    """Return status and sorted subtype results for a queued batch job."""
    try:
        job = Job.fetch(job_id, connection=redis_conn)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc

    status = job.get_status()
    response: dict[str, Any] = {
        "job_id": job.get_id(),
        "status": status,
    }

    if status == "finished":
        response["data"] = job.result
    elif status == "failed":
        response["error"] = "Background prediction job failed."

    return response