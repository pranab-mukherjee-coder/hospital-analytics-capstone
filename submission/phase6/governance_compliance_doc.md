# Governance & Compliance Document — Hospital Analytics Capstone
*Version: 1.0 | Date: 2026-04-23*

---

## 1. System Overview

The Hospital Analytics platform consists of two ML models deployed as a
REST API (Phase 5) with automated monitoring (Phase 6):

| Component | Purpose |
|---|---|
| **Model A — Risk Classifier** | Predict visit risk: Low / Medium / High |
| **Model B — Claim Classifier** | Predict claim outcome: Paid / Pending / Rejected |
| **FastAPI (Phase 5)** | Real-time inference with prediction logging |
| **Monitoring (Phase 6)** | Drift detection, validation, audit trails |

---

## 2. Data Governance

### 2.1 Data Sources
| Dataset | Owner | Refresh | PII fields |
|---|---|---|---|
| patients.csv | Hospital IT | Monthly | city, age |
| visits.csv | Clinical Systems | Daily | visit_date, doctor_id |
| billing.csv | Finance Systems | Daily | billed_amount |

### 2.2 Data Handling Rules
- PII (patient_id, doctor_id) is **never** logged in prediction_log.jsonl
- All API inputs are hashed (SHA-256) before logging — original values not stored
- Data stored in SQLite (hospital.db) — not transmitted to third parties
- model_table.csv contains de-identified operational features only

### 2.3 Retention Policy
| Artifact | Retention |
|---|---|
| prediction_log.jsonl | 2 years (regulatory) |
| model .pkl files | Until superseded + 6 months |
| drift_detection_report.md | 1 year |
| hospital.db | 5 years (financial records) |

---

## 3. Model Governance

### 3.1 Model Approval Workflow
```
Data Scientist → Code Review → MLOps Validation → Clinical/Finance Sign-off → Deploy
```

### 3.2 Change Control
All model changes must include:
- [ ] Updated `feature_schema.json` with new version tag
- [ ] Evaluation report showing performance ≥ baseline
- [ ] Drift comparison against prior version
- [ ] Approval sign-off in model_card.md

### 3.3 Model Versioning
```json
{
  "schema_version": "1.0",
  "risk_model_version":  "1.0.0",
  "claim_model_version": "1.0.0"
}
```
Version format: `MAJOR.MINOR.PATCH`
- MAJOR: architecture change or target variable redefinition
- MINOR: feature addition/removal
- PATCH: hyperparameter tuning, data refresh

---

## 4. System Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Synthetic training data | Lower real-world F1 on risk model | Retrain on live EHR data before production |
| `payment_days` known only post-settlement | Claim model may degrade for real-time scoring | Use predicted payment days from Phase 5 |
| No NLP / notes features | Clinical risk misses acute presentations | Integrate NLP pipeline in v2 |
| SQLite DB | Not suitable for concurrent writes | Migrate to PostgreSQL for production |
| Single-node API | No horizontal scaling | Kubernetes + load balancer for production |

---

## 5. Assumptions

1. `risk_score` is assigned by clinical staff at time of visit — not derived from billing
2. `approved_amount` and `payment_days` may be NULL at visit time (imputed in training)
3. Insurance provider rejection rates are stable within a quarter
4. Patient demographics (city, age) do not change between visits (no update mechanism)
5. All monetary values are in INR

---

## 6. Retraining Strategy

### 6.1 Trigger Conditions
| Trigger | Threshold | Action |
|---|---|---|
| PSI on `billed_amount` | > 0.20 | Retrain claim model |
| High-Risk Recall | < 0.40 | Retrain risk model |
| Rejected-class Recall | < 0.90 | Retrain claim model |
| Categorical drift (insurer) | p < 0.01 | Review + retrain |
| Prediction dist shift | > 10% | Alert + review |

### 6.2 Retraining Pipeline
```bash
# 1. Pull latest data
python phase1/phase1_analytics.py

# 2. Rebuild features
python phase2/build_features.py

# 3. Retrain models
python phase3/train_risk_model.py
python phase3/train_claim_model.py

# 4. Evaluate against holdout
python phase4/phase4_evaluation.py

# 5. Re-run drift detection
python phase6/monitoring.py

# 6. Deploy if metrics pass
docker build -f phase5/Dockerfile -t hospital-analytics:2.0.0 .
```

### 6.3 A/B Testing Strategy
- Deploy new model to 10% traffic
- Compare Macro F1 on live predictions over 7 days
- Promote to 100% if performance ≥ current model

---

## 7. Audit & Compliance

### 7.1 Prediction Audit Trail
Every API prediction is recorded in `outputs/prediction_log.jsonl`:
- Timestamp (UTC)
- Request ID (UUID)
- Input feature hash (SHA-256, first 16 chars)
- Prediction + class probabilities
- Model version
- Latency (ms)

### 7.2 Access Control Recommendations
| Resource | Access Level |
|---|---|
| /predict/risk | Clinical staff only (JWT required in production) |
| /predict/claim | Finance team only |
| /audit/recent | MLOps / Admin only |
| hospital.db | DBA only |
| model .pkl files | MLOps only (read); Data Science (write) |

### 7.3 Regulatory Alignment
| Regulation | Requirement | Status |
|---|---|---|
| DISHA (India Digital Health) | Data localisation | Complied — all data on-premise |
| IT Act 2000 (India) | Audit trail | Complied — prediction_log.jsonl |
| HIPAA (if applicable) | De-identification | Complied — no direct PII in logs |
| ISO 27001 | Access control | Recommended — see 7.2 |

---

## 8. Incident Response

### 8.1 Severity Levels
| Severity | Definition | SLA |
|---|---|---|
| P1 — Critical | API down or predicting random results | 1 hour |
| P2 — High | Rejected recall < 0.80 in production | 4 hours |
| P3 — Medium | PSI drift detected on 3+ features | 24 hours |
| P4 — Low | Documentation out of date | 1 week |

### 8.2 Escalation Path
```
Alert → MLOps On-Call → Data Science Lead → Hospital IT Director → CTO
```

---

## 9. Sign-off

| Role | Name | Date |
|---|---|---|
| Data Scientist | _______________ | _________ |
| MLOps Engineer | _______________ | _________ |
| Clinical Lead  | _______________ | _________ |
| Finance Director | _______________ | _________ |
| Hospital CTO   | _______________ | _________ |

---
*End of Governance & Compliance Document*
