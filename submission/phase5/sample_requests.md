# Sample API Requests — Hospital Analytics API
*Base URL: `http://localhost:8000`*

---

## 1. Health Check

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

**Expected response:**
```json
{
  "status": "ok",
  "model_version": "1.0.0",
  "build_date": "2026-04-23",
  "models_loaded": true,
  "log_file": "/app/outputs/prediction_log.jsonl",
  "uptime_sec": 4.2
}
```

---

## 2. Risk Prediction — POST /predict/risk

### Example A — High-Risk ICU Patient
```bash
curl -s -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{
    "age": 72,
    "chronic_flag": 1,
    "length_of_stay_hours": 48.5,
    "visit_frequency": 8,
    "avg_los_per_patient": 35.2,
    "days_since_registration": 730,
    "visit_month": 3,
    "visit_quarter": 1,
    "gender": "M",
    "city": "Mumbai",
    "insurance_provider": "HealthPlus",
    "department": "ICU",
    "visit_type": "ICU"
  }' | python -m json.tool
```

**Expected response:**
```json
{
  "request_id": "a3f1c2d4-...",
  "prediction": "High",
  "confidence": 0.61,
  "probabilities": {"Low": 0.12, "Medium": 0.27, "High": 0.61},
  "model_version": "1.0.0",
  "latency_ms": 12.4,
  "input_hash": "3a9b2c1d4e5f6789"
}
```

---

### Example B — Low-Risk OPD Visit
```bash
curl -s -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{
    "age": 28,
    "chronic_flag": 0,
    "length_of_stay_hours": 2.0,
    "visit_frequency": 1,
    "avg_los_per_patient": 2.0,
    "days_since_registration": 45,
    "visit_month": 6,
    "visit_quarter": 2,
    "gender": "F",
    "city": "Bangalore",
    "insurance_provider": "CareOne",
    "department": "General",
    "visit_type": "OPD"
  }' | python -m json.tool
```

---

## 3. Claim Prediction — POST /predict/claim

### Example A — Likely Rejected Claim (high-risk billing pattern)
```bash
curl -s -X POST http://localhost:8000/predict/claim \
  -H "Content-Type: application/json" \
  -d '{
    "billed_amount": 52000.00,
    "approved_amount": 0.0,
    "payment_days": 45.0,
    "length_of_stay_hours": 72.0,
    "visit_frequency": 6,
    "provider_rejection_rate": 0.157,
    "age": 65,
    "chronic_flag": 1,
    "days_since_registration": 900,
    "visit_month": 11,
    "visit_quarter": 4,
    "risk_score_encoded": 2,
    "department": "Cardiology",
    "insurance_provider": "SecureLife",
    "visit_type": "ICU",
    "gender": "M",
    "city": "Delhi"
  }' | python -m json.tool
```

**Expected response:**
```json
{
  "request_id": "b7e2d1f3-...",
  "prediction": "Rejected",
  "confidence": 0.88,
  "probabilities": {"Paid": 0.08, "Pending": 0.04, "Rejected": 0.88},
  "revenue_alert": true,
  "model_version": "1.0.0",
  "latency_ms": 18.6,
  "input_hash": "9f1a3b2c4d5e6789"
}
```

> `revenue_alert: true` → Finance team should manually review before submission.

---

### Example B — Likely Paid Claim
```bash
curl -s -X POST http://localhost:8000/predict/claim \
  -H "Content-Type: application/json" \
  -d '{
    "billed_amount": 15000.00,
    "approved_amount": 14800.00,
    "payment_days": 10.0,
    "length_of_stay_hours": 6.0,
    "visit_frequency": 2,
    "provider_rejection_rate": 0.07,
    "age": 34,
    "chronic_flag": 0,
    "days_since_registration": 120,
    "visit_month": 4,
    "visit_quarter": 2,
    "risk_score_encoded": 0,
    "department": "General",
    "insurance_provider": "HealthPlus",
    "visit_type": "OPD",
    "gender": "F",
    "city": "Pune"
  }' | python -m json.tool
```

---

## 4. Audit Log — GET /audit/recent

```bash
curl -s "http://localhost:8000/audit/recent?n=5" | python -m json.tool
```

Returns the last 5 prediction log entries with timestamps, hashes and results.

---

## 5. Interactive API Docs

Open in browser after starting the server:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:**       http://localhost:8000/redoc

---

## 6. Python Client Example

```python
import requests

BASE = "http://localhost:8000"

# Health check
r = requests.get(f"{BASE}/health")
print(r.json())

# Risk prediction
payload = {
    "age": 55, "chronic_flag": 1,
    "length_of_stay_hours": 24.0, "visit_frequency": 4,
    "avg_los_per_patient": 20.0, "days_since_registration": 500,
    "visit_month": 9, "visit_quarter": 3,
    "gender": "F", "city": "Chennai",
    "insurance_provider": "MediCareX",
    "department": "Neurology", "visit_type": "ER",
}
r = requests.post(f"{BASE}/predict/risk", json=payload)
print(r.json())
```

---

## 7. Validation Error Examples

### Missing required field
```bash
curl -s -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{"age": 45}' | python -m json.tool
# → HTTP 422 Unprocessable Entity
```

### Invalid visit_type
```bash
# visit_type "WARD" is not in {OPD, ER, ICU}
# → HTTP 422 with detail: "visit_type must be one of {'OPD', 'ER', 'ICU'}"
```

### Quarter/month mismatch
```bash
# visit_month=3 but visit_quarter=2 → Q1 expected
# → HTTP 422: "visit_quarter=2 is inconsistent with visit_month=3 (expected Q1)"
```
