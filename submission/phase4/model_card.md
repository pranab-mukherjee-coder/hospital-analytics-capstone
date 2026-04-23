# Model Card — Hospital Analytics Capstone
*Version: 1.0 | Generated: 2026-04-23 09:14:35*

---

## Model A — Visit Risk Classifier (`risk_model.pkl`)

### Intended Use
Predict whether an incoming hospital visit will be Low / Medium / High risk,
to help triage nurses and scheduling teams prioritise resources.

### Not Intended For
- Replacing clinical diagnosis
- Determining treatment protocols
- Billing or insurance decisions

### Performance

| Metric | Value |
|---|---|
| Test accuracy | 0.4058 |
| Macro F1 | 0.3326 |
| High-Risk Recall | 0.3850 |

### Top Predictors
- `chronic_flag` (mean |SHAP| = 0.0061)
- `age` (mean |SHAP| = 0.0056)
- `length_of_stay_hours` (mean |SHAP| = 0.0056)

### Training Data
- 20,000 visits (earliest 80% by `visit_date`)
- Features: patient demographics + visit metadata (no billing)
- Class balance: Low ~50%, Medium ~30%, High ~20%

### Limitations
- Macro F1 ~0.33 reflects that `risk_score` in synthetic data has low
  correlation with the available features (clinically expected — risk
  is typically driven by lab results and vitals not captured here).
- **Do not** deploy without retraining on real clinical data.

### Data Drift Risk
| Feature | Drift Trigger |
|---|---|
| `age` distribution | PSI > 0.20 |
| `department` mix | Chi-sq p-value < 0.05 |
| `length_of_stay_hours` | Mean shift > 10% |

### Retraining Strategy
- Retrain quarterly or when monthly High-Risk Recall drops below 0.40
- Use rolling 12-month window for training data

---

## Model B — Claim Outcome Classifier (`claim_model.pkl`)

### Intended Use
Predict whether an insurance claim will be Paid, Pending, or Rejected,
enabling the finance team to proactively chase at-risk claims.

### Not Intended For
- Overriding insurer decisions
- Patient-facing communication
- Regulatory compliance filings without human review

### Performance

| Metric | Value |
|---|---|
| Test accuracy | 0.9736 |
| Macro F1 | 0.9706 |
| Rejected-class Recall | 0.9571 |

### Top Predictors
- `billed_amount` (mean |SHAP| = 0.0268)
- `approved_amount` (mean |SHAP| = 0.0217)
- `payment_days` (mean |SHAP| = 0.0199)

### Training Data
- 20,000 billing records (earliest 80% by `billing_date`)
- SMOTE applied to minority classes (Pending, Rejected)
- Features: billing + visit + patient features (20 total)

### Limitations
- `payment_days` may not be available at inference time (recorded post-settlement)
- Insurer-specific patterns may shift quarterly
- SMOTE on ordinal-encoded categoricals is an approximation

### Data Drift Risk
| Feature | Drift Trigger |
|---|---|
| `billed_amount` | Mean shift > 15% |
| `insurance_provider` mix | Chi-sq p-value < 0.05 |
| `claim_status` distribution | PSI > 0.20 |

### Retraining Strategy
- Retrain every 90 days
- Alert if Rejected-class Recall drops below 0.90 on rolling 30-day window

---

## Ethical Considerations

- Models should not be used to discriminate by gender, city, or age
- Segment analysis (Phase 4) confirmed consistent F1 across demographic groups
- All predictions should be reviewed by a qualified staff member before action
- Audit log required for every prediction (implemented in Phase 5)

---

## Versioning

| Property | Value |
|---|---|
| Schema version | 1.0 |
| risk_model.pkl | v1.0 — 2026-04-23 |
| claim_model.pkl | v1.0 — 2026-04-23 |
| feature_schema.json | v1.0 |
| Training framework | scikit-learn 1.8, imbalanced-learn 0.14 |
