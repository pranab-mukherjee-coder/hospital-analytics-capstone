# Deployment Guide — Hospital Analytics API
*Version 1.0.0 | Phase 5*

---

## Architecture Overview

```
hospital_capstone/
├── models/
│   ├── risk_model.pkl        ← loaded at startup
│   ├── claim_model.pkl       ← loaded at startup
│   └── feature_schema.json
├── phase5/
│   ├── app.py               ← FastAPI application
│   ├── requirements.txt
│   └── Dockerfile
└── outputs/
    └── prediction_log.jsonl  ← audit log (append-only)
```

---

## Option 1 — Local Development (venv)

### Prerequisites
- Python 3.11+
- Virtual environment already created in `venv/`

### Steps

```bash
# From project root
cd hospital_capstone

# Activate venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Start server
uvicorn phase5.app:app --host 0.0.0.0 --port 8000 --reload
```

The `--reload` flag watches for file changes — useful during development.
**Remove `--reload` in production.**

### Verify
```bash
curl http://localhost:8000/health
```

---

## Option 2 — Docker (Recommended for Production)

### Prerequisites
- Docker Desktop installed and running

### Build Image
```bash
# From project root (hospital_capstone/)
docker build -f phase5/Dockerfile -t hospital-analytics:1.0.0 .
```

### Run Container
```bash
docker run -d \
  --name hospital-api \
  -p 8000:8000 \
  -v $(pwd)/outputs:/app/outputs \
  hospital-analytics:1.0.0
```

The `-v` mount persists prediction logs to the host machine.

### Check Logs
```bash
docker logs -f hospital-api
```

### Stop Container
```bash
docker stop hospital-api && docker rm hospital-api
```

---

## Option 3 — Docker Compose (with log volume)

Create `docker-compose.yml` in project root:

```yaml
version: "3.9"
services:
  hospital-api:
    build:
      context: .
      dockerfile: phase5/Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - ./outputs:/app/outputs
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c",
             "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
```

```bash
docker compose up -d
docker compose logs -f
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PYTHONUNBUFFERED` | `1` | Flush stdout immediately |
| `PYTHONDONTWRITEBYTECODE` | `1` | No .pyc files in container |

---

## API Endpoints Summary

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness + model version check |
| POST | `/predict/risk` | Visit risk classification |
| POST | `/predict/claim` | Claim outcome prediction |
| GET | `/audit/recent?n=10` | Last N prediction log entries |
| GET | `/docs` | Swagger UI (auto-generated) |
| GET | `/redoc` | ReDoc documentation |

---

## Prediction Audit Log

Every prediction is appended to `outputs/prediction_log.jsonl`.

### Format
```json
{
  "timestamp":     "2026-04-23T09:15:00.123456+00:00",
  "request_id":    "a3f1c2d4-...",
  "endpoint":      "/predict/claim",
  "model_version": "1.0.0",
  "input_hash":    "3a9b2c1d4e5f6789",
  "prediction":    "Rejected",
  "probabilities": {"Paid": 0.08, "Pending": 0.04, "Rejected": 0.88},
  "latency_ms":    18.6,
  "revenue_alert": true
}
```

### Reading the log
```python
import pandas as pd
df = pd.read_json("outputs/prediction_log.jsonl", lines=True)
print(df.tail(10))
```

---

## Performance Expectations

| Metric | Target | Notes |
|---|---|---|
| Latency (p50) | < 30 ms | Single request, models loaded |
| Latency (p99) | < 100 ms | Under load |
| Memory | ~600 MB | Both models in RAM |
| Startup time | < 60 s | Model loading from disk |

---

## Production Checklist

- [ ] Remove `--reload` flag from uvicorn command
- [ ] Set `workers=2` or higher (match CPU count)
- [ ] Mount `/app/outputs` to persistent storage
- [ ] Configure reverse proxy (nginx) for TLS termination
- [ ] Set up log rotation for `prediction_log.jsonl`
- [ ] Enable health check monitoring (Prometheus / Grafana)
- [ ] Schedule Phase 6 drift detection to run nightly
- [ ] Configure alerts when `revenue_alert=true` volume exceeds threshold

---

## Updating Models

To deploy a retrained model without rebuilding the Docker image:

```bash
# Copy new model file into the running container
docker cp models/risk_model.pkl hospital-api:/app/models/risk_model.pkl

# Restart the container to reload (or implement hot-reload endpoint)
docker restart hospital-api
```

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `503 Service Unavailable` | Models not loaded | Check startup logs: `docker logs hospital-api` |
| `422 Unprocessable Entity` | Invalid input fields | See validation error detail in response body |
| High latency (> 500 ms) | Cold start / single worker | Increase `--workers` or pre-warm with health check |
| `prediction_log.jsonl` not updating | Volume not mounted | Add `-v $(pwd)/outputs:/app/outputs` to docker run |
