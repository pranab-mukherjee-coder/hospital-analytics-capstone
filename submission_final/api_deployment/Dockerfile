# =============================================================================
# Hospital Analytics API — Dockerfile
# Base : python:3.11-slim  (production-safe, minimal attack surface)
# Port : 8000
# =============================================================================

FROM python:3.11-slim

# ── System metadata ───────────────────────────────────────────────────────────
LABEL maintainer="Hospital Analytics Team"
LABEL version="1.0.0"
LABEL description="FastAPI service for visit risk and claim outcome prediction"

# ── OS-level dependencies (minimal) ──────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (cached layer — copy requirements first) ──────────────
COPY phase5/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Application code + model artifacts ───────────────────────────────────────
COPY phase5/app.py          ./phase5/app.py
COPY models/risk_model.pkl  ./models/risk_model.pkl
COPY models/claim_model.pkl ./models/claim_model.pkl
COPY models/feature_schema.json ./models/feature_schema.json

# ── Create output directory for prediction logs ───────────────────────────────
RUN mkdir -p /app/outputs

# ── Non-root user (security best practice) ───────────────────────────────────
RUN useradd -m -u 1001 appuser \
 && chown -R appuser:appuser /app
USER appuser

# ── Environment ───────────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start command ─────────────────────────────────────────────────────────────
# Use 2 workers for production; adjust based on CPU cores
CMD ["uvicorn", "phase5.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
