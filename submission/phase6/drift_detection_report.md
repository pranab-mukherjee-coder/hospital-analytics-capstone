# Drift Detection Report — Hospital Analytics
*Generated: 2026-04-23 09:33:01*

---

## Executive Summary

| Metric | Value |
|---|---|
| Overall drift status | **ALERT: DRIFT DETECTED** |
| Reference set size | 20,000 rows |
| Current set size | 5,000 rows |
| Drifted features | 5 |
| PSI threshold | 0.2 |
| Chi-sq p threshold | 0.05 |

### Drifted Features: `days_since_registration`, `city`, `insurance_provider`, `department`, `claim_status`

---

## 1. Data Validation — Current Dataset

**Result:** **PASSED** — no data quality issues detected.

_No issues._

---

## 2. Numeric Feature Drift (PSI)

> **PSI interpretation:**
> - < 0.10 → No significant change
> - 0.10–0.20 → Minor change, monitor closely
> - \> 0.20 → Significant drift — consider retraining

| Feature | PSI | Status | Severity |
|---|---|---|---|
| age | 0.0021 | ✅ OK | LOW |
| length_of_stay_hours | 0.0022 | ✅ OK | LOW |
| billed_amount | 0.0028 | ✅ OK | LOW |
| approved_amount | 0.0016 | ✅ OK | LOW |
| payment_days | 0.0041 | ✅ OK | LOW |
| visit_frequency | 0.0004 | ✅ OK | LOW |
| avg_los_per_patient | 0.001 | ✅ OK | LOW |
| days_since_registration | 1.2891 | 🔴 DRIFT | HIGH |
| billed_to_approved_ratio | 0.0003 | ✅ OK | LOW |
| provider_rejection_rate | 0.0012 | ✅ OK | LOW |

---

## 3. Categorical Feature Drift (Chi-square test)

> Low p-value (< 0.05) indicates the distribution has shifted
> significantly from the training reference.

| Feature | Chi2 | P-value | Status | Severity |
|---|---|---|---|---|
| gender | 1.7685 | 0.1836 | ✅ OK | LOW |
| city | 38.2588 | 0.0 | 🔴 DRIFT | HIGH |
| insurance_provider | 28.5469 | 0.0 | 🔴 DRIFT | HIGH |
| department | 38.4089 | 0.0 | 🔴 DRIFT | HIGH |
| visit_type | 0.1737 | 0.9168 | ✅ OK | LOW |
| risk_score | 2.4117 | 0.2994 | ✅ OK | LOW |
| claim_status | 9.3998 | 0.0091 | 🔴 DRIFT | HIGH |

---

## 4. Prediction Drift


| Metric | Value |
|---|---|
| Total predictions logged | 6 |
| Risk prediction drift | NO (max shift = N/A) |
| Claim prediction drift | NO (max shift = N/A) |
| Revenue alert rate | 0.5 |


---

## 5. Model Artifact Audit


| Artifact | Exists | Size (MB) |
|---|---|---|
| risk_model.pkl | True | 13.67 |
| claim_model.pkl | True | 25.28 |


---

## 6. Recommended Actions

| Condition | Action |
|---|---|
| PSI > 0.20 on any numeric feature | Retrain model within 2 weeks |
| Chi-sq p < 0.01 on `insurance_provider` | Review insurer policy changes; retrain claim model |
| Prediction drift > 0.10 on `claim_status` | Trigger immediate retraining pipeline |
| Revenue alert rate > 20% | Escalate to Finance Director |
| Validation HIGH issue on any column | Block API requests for that data source until fixed |

---

## 7. Monitoring Schedule

| Task | Frequency | Owner |
|---|---|---|
| Data validation check | Every batch load | Data Engineering |
| PSI / Chi-sq drift run | Weekly | MLOps |
| Evidently HTML report | Monthly | Data Science |
| Model artifact audit | On every deployment | MLOps |
| Prediction log review | Daily (automated) | MLOps |

---
*End of Drift Detection Report*
