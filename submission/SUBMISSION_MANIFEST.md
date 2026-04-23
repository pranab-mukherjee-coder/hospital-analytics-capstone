# Submission Manifest — Hospital Analytics Capstone
*Generated: 2026-04-23 16:44*

---

## Submission Checklist

### Phase 1 — SQL Analytics Layer
| Item | File | Status |
|------|------|--------|
| SQLite schema | `phase1/schema.sql` | ✅ |
| 15 SQL queries | `phase1/queries.sql` | ✅ |
| Query results output | `phase1/phase1_output.txt` | ✅ |
| Pipeline script | `phase1/phase1_analytics.py` | ✅ |

### Phase 2 — EDA & Feature Engineering
| Item | File | Status |
|------|------|--------|
| EDA Notebook | `phase2/01_eda.ipynb` | ✅ |
| Feature pipeline | `phase2/build_features.py` | ✅ |
| Data quality report | `phase2/data_quality_report.md` | ✅ |
| EDA plots (14 charts) | `outputs/eda_plots/` | ✅ |

### Phase 3 — Model Development
| Item | File | Status |
|------|------|--------|
| Risk model notebook | `phase3/02_risk_model.ipynb` | ✅ |
| Claim model notebook | `phase3/03_claim_model.ipynb` | ✅ |
| Risk training script | `phase3/train_risk_model.py` | ✅ |
| Claim training script | `phase3/train_claim_model.py` | ✅ |
| Trained risk model | `models/risk_model.pkl` (14 MB) | ✅ |
| Trained claim model | `models/claim_model.pkl` (25 MB) | ✅ |
| Feature schemas | `models/feature_schema.json` | ✅ |

### Phase 4 — Evaluation & Explainability
| Item | File | Status |
|------|------|--------|
| Model card | `phase4/model_card.md` | ✅ |
| Risk evaluation report | `phase4/risk_model_evaluation_report.md` | ✅ |
| Claim evaluation report | `phase4/claim_model_evaluation_report.md` | ✅ |
| Explainability summary | `phase4/explainability_summary.md` | ✅ |
| SHAP plots | `outputs/model_plots/shap_*.png` | ✅ |
| Confusion matrices | `outputs/model_plots/*_cm_*.png` | ✅ |
| Fairness segment plots | `outputs/model_plots/*_segments.png` | ✅ |

### Phase 5 — FastAPI Deployment
| Item | File | Status |
|------|------|--------|
| FastAPI application | `phase5/app.py` | ✅ |
| Dockerfile | `phase5/Dockerfile` | ✅ |
| Requirements | `phase5/requirements.txt` | ✅ |
| Deployment guide | `phase5/deployment_guide.md` | ✅ |
| Sample API requests | `phase5/sample_requests.md` | ✅ |
| Smoke test script | `phase5/test_api.py` | ✅ |
| Prediction audit log | `outputs/prediction_log.jsonl` | ✅ |

### Phase 6 — Monitoring & Governance
| Item | File | Status |
|------|------|--------|
| Drift detection report | `phase6/drift_detection_report.md` | ✅ |
| Governance & compliance doc | `phase6/governance_compliance_doc.md` | ✅ |
| Model audit log | `phase6/model_audit_log.json` | ✅ |
| Monitoring script | `phase6/monitoring.py` | ✅ |
| Drift summary chart | `outputs/model_plots/drift_summary.png` | ✅ |

---

## File Count

- **Copied successfully:** 34 items
- **Missing:** 0 items

---

## How to Access the Deployed Model

### 1. Start the API server (local)
```bash
# From hospital_capstone/ root
venv\Scripts\activate
uvicorn phase5.app:app --host 0.0.0.0 --port 8000
```

### 2. Open Swagger UI
Navigate to: **http://localhost:8000/docs**

### 3. Key endpoints
| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Check server + model status |
| `/predict/risk` | POST | Predict visit risk (Low/Medium/High) |
| `/predict/claim` | POST | Predict claim outcome (Paid/Pending/Rejected) |
| `/audit/recent` | GET | View last N predictions |
| `/docs` | GET | Interactive API documentation |

### 4. Docker deployment
```bash
docker build -f phase5/Dockerfile -t hospital-analytics:1.0.0 .
docker run -d -p 8000:8000 hospital-analytics:1.0.0
```