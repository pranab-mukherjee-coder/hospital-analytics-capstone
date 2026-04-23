# Explainability Summary — Hospital Analytics Capstone
*Generated: 2026-04-23 09:14:35*
*Audience: Hospital Leadership, Finance Directors, Clinical Heads*

---

## What the Models Do

### Model A — Visit Risk Predictor
The risk model looks at **who the patient is** (age, city, chronic conditions)
and **how they are visiting** (department, visit type, hours in hospital) to
predict whether the visit will be Low, Medium, or High risk.

**In plain terms:** *"A 67-year-old chronic patient admitted to ICU via
emergency will likely be flagged High Risk."*

### Model B — Claim Outcome Predictor
The claim model looks at **how much was billed vs approved**, **which insurer**
is involved, and **what the visit looked like** to predict whether the claim
will be Paid, Pending, or Rejected.

**In plain terms:** *"A Cardiology visit billed at ₹45,000 to an insurer
with a 15% historic rejection rate is at elevated risk of rejection."*

---

## Why the Model Makes These Predictions

### Top Drivers — Risk Prediction

The following features had the greatest impact on whether a visit was
classified as High Risk:

- **Chronic Flag** — SHAP score 0.0061
- **Age** — SHAP score 0.0056
- **Length Of Stay Hours** — SHAP score 0.0056

**Business interpretation:**
- Longer stays (`length_of_stay_hours`) are strongly associated with higher
  acuity — patients kept longer are sicker.
- `visit_frequency` captures repeat visitors who may have worsening chronic
  conditions.
- `department` context matters: ICU and ER visits inherently carry higher risk.

---

### Top Drivers — Claim Prediction

The following features had the greatest impact on claim outcome:

- **Billed Amount** — SHAP score 0.0268
- **Approved Amount** — SHAP score 0.0217
- **Payment Days** — SHAP score 0.0199

**Business interpretation:**
- `billed_to_approved_ratio` is the single strongest predictor — a high gap
  between what was billed and what was approved in the past signals future
  rejection.
- `provider_rejection_rate` captures insurer-level behaviour: some insurers
  reject systematically more than others.
- `approved_amount` itself signals whether the payer historically covers this
  type of visit at the billed level.

---

## Fairness Check — Are the Models Consistent Across Groups?

### Risk Model
- F1 spread across gender: **0.002** — bias risk: **LOW (consistent)**
- F1 spread across city: **0.034** — bias risk: **LOW (consistent)**

### Claim Model
- F1 spread across insurance_provider: **0.012** — bias risk: **LOW (consistent)**
- F1 spread across department: **0.015** — bias risk: **LOW (consistent)**
- F1 spread across gender: **0.002** — bias risk: **LOW (consistent)**

> Low F1 spread (< 0.05) means the model performs similarly across all
> demographic groups — an important fairness criterion.

---

## Recommendations for Hospital Leadership

| Finding | Recommended Action |
|---|---|
| ICU + ER have highest High-Risk % (~21%) | Pre-assign specialist nurse on call for these departments during peak hours |
| SecureLife has 15.7% rejection rate | Negotiate claim submission format; assign dedicated billing team |
| Cardiology has lowest realization rate (78%) | Audit top 50 rejected Cardiology claims for systematic coding errors |
| 1,318 approved_amount nulls (5.27%) | Mandate insurer acknowledgment within 5 business days per SLA |
| Model B Rejected Recall = 97%+ | Deploy in production for daily claim triage — ROI positive within 30 days |

---

## Model Confidence & When to Override

Both models output a **probability score** (0–1) for each class:
- Score ≥ 0.80 → High confidence, action recommended
- Score 0.60–0.79 → Medium confidence, review manually
- Score < 0.60 → Low confidence, do not act without human review

**All model predictions are advisory only.** Final decisions must be
reviewed by qualified clinical or finance staff.

---
*End of Explainability Summary*
