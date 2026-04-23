# Hospital Analytics Capstone — Healthcare Revenue Intelligence Platform

> End-to-end ML system: from raw hospital data to a deployed REST API with drift monitoring and governance.

---

## Project Overview

A 6-phase capstone that transforms raw patient, visit, and billing data (25,000 records) into a production-ready machine learning platform supporting:

- **Visit risk classification** (Low / Medium / High) for triage prioritisation
- **Claim outcome prediction** (Paid / Pending / Rejected) for revenue cycle management
- **Real-time REST API** with audit logging
- **Automated drift monitoring** and governance documentation

---

## Repository Structure

```
hospital_capstone/
├── data/                          # Raw CSVs (patients, visits, billing)
├── models/                        # Trained model artifacts (.pkl)
│   ├── risk_model.pkl             # Visit Risk Classifier (14 MB)
│   ├── claim_model.pkl            # Claim Outcome Classifier (25 MB)
│   └── feature_schema.json        # Feature metadata
├── outputs/
│   ├── phase1_output.txt          # SQL query results (15 queries)
│   ├── prediction_log.jsonl       # Live prediction audit log
│   ├── eda_plots/                 # 14 EDA visualisations
│   └── model_plots/               # Confusion matrices, SHAP, drift charts
├── phase1/                        # SQL Analytics Layer
├── phase2/                        # EDA & Feature Engineering
├── phase3/                        # Model Development
├── phase4/                        # Evaluation & Explainability
├── phase5/                        # FastAPI Deployment
├── phase6/                        # Monitoring & Governance
└── submission/                    # Collated submission deliverables
```

---

## Phases

| Phase | Description | Key Outputs |
|-------|-------------|-------------|
| **1** | SQL Analytics Layer | SQLite DB, 15 analytical queries, `phase1_output.txt` |
| **2** | EDA & Feature Engineering | `model_table.csv` (25k × 31 cols, 0 nulls), 14 plots |
| **3** | Model Development | Risk model (F1=0.33), Claim model (F1=0.97) |
| **4** | Evaluation & Explainability | SHAP plots, fairness analysis, model card |
| **5** | FastAPI Deployment | REST API, Docker, 24/24 smoke tests passed |
| **6** | Monitoring & Governance | Drift report, governance doc, model audit log |

---

## Quick Start — Running the API

### Option 1: Local (venv)

```bash
# From project root
venv\Scripts\activate          # Windows
# source venv/bin/activate    # Linux/macOS

uvicorn phase5.app:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### Option 2: Docker

```bash
docker build -f phase5/Dockerfile -t hospital-analytics:1.0.0 .
docker run -d -p 8000:8000 -v $(pwd)/outputs:/app/outputs hospital-analytics:1.0.0
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check + model version |
| POST | `/predict/risk` | Visit risk classification |
| POST | `/predict/claim` | Claim outcome prediction |
| GET | `/audit/recent?n=10` | Last N prediction log entries |
| GET | `/docs` | Swagger UI |

### Sample — Risk Prediction

```bash
curl -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{
    "age": 72, "chronic_flag": 1,
    "length_of_stay_hours": 48.5, "visit_frequency": 8,
    "avg_los_per_patient": 35.2, "days_since_registration": 730,
    "visit_month": 3, "visit_quarter": 1,
    "gender": "M", "city": "Mumbai",
    "insurance_provider": "HealthPlus",
    "department": "ICU", "visit_type": "ICU"
  }'
```

**Response:**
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

## Models

### Model A — Visit Risk Classifier
- **Algorithm:** Random Forest (GridSearchCV tuned)
- **Features:** 13 clinical + demographic (no billing data — leakage-free)
- **Split:** Time-based 80/20 (earliest visits = train)
- **Test Macro F1:** 0.33 *(3-class on synthetic balanced data)*
- **Key drivers:** `chronic_flag`, `age`, `length_of_stay_hours`

### Model B — Claim Outcome Classifier
- **Algorithm:** Random Forest + SMOTE (GridSearchCV tuned)
- **Features:** 20 billing + clinical features
- **Split:** Time-based 80/20 (earliest billing dates = train)
- **Test Macro F1:** 0.97 | Rejected Recall: 0.97
- **Key drivers:** `billed_amount`, `approved_amount`, `payment_days`

---

## Dataset

| Table | Rows | Description |
|-------|------|-------------|
| patients | 5,000 | Demographics |
| visits | 25,000 | Clinical visit records |
| billing | 25,000 | Insurance claims |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data & SQL | SQLite, pandas, numpy |
| ML | scikit-learn, imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| API | FastAPI, Pydantic v2, uvicorn |
| Monitoring | Evidently AI, scipy (PSI + chi-square) |
| Serialisation | joblib |
| Containerisation | Docker |

---

## Running Tests

```bash
# API smoke tests (starts server on port 8001 automatically)
venv\Scripts\python.exe phase5\test_api.py

# Phase 6 drift monitoring
venv\Scripts\python.exe phase6\monitoring.py
```

---

## Key Design Decisions

1. **No-leakage policy**: Billing columns are strictly excluded from the Risk model feature set
2. **Time-based split**: Prevents temporal leakage — model always trained on past, tested on future
3. **Patient-level imputation**: `approved_amount` and `payment_days` nulls filled with per-patient median
4. **IQR capping**: Winsorisation on `billed_amount`, `payment_days`, `length_of_stay_hours`
5. **Audit trail**: Every prediction logged to `outputs/prediction_log.jsonl` with SHA-256 input hash

---

## Author

Pranab | Healthcare Revenue Intelligence Capstone | 2026
