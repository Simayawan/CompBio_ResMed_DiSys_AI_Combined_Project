FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies needed by scientific/numeric Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first so Docker caches this layer
COPY Application/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code and processed model artifact
COPY Application /app/Application
COPY data/processed /app/data/processed

# Default environment variables for containerized services
ENV MODEL_PATH=/app/data/processed/rf_final_model_genes.joblib \
    FRONTEND_PATH=/app/Application/frontend/index.html \
    REDIS_URL=redis://redis:6379/0 \
    QUEUE_NAME=subtype_predictions

EXPOSE 8000

CMD ["uvicorn", "Application.app.main:app", "--host", "0.0.0.0", "--port", "8000"]