# Model B — Claim Outcome Classification: Evaluation Report
*Generated: 2026-04-23 09:14:35*

---

## 1. Model Summary

| Property | Value |
|---|---|
| Model | Random Forest (GridSearchCV Tuned) |
| Target | `claim_status` — Paid / Pending / Rejected |
| Train/Test split | Time-based on `billing_date` — 80% / 20% |
| Test set size | 5,000 rows |
| Imbalance handling | `class_weight=balanced` + SMOTE on train |

---

## 2. Overall Performance

| Metric | Value |
|---|---|
| Accuracy | 0.9736 |
| Macro F1 | 0.9706 |
| **Rejected Recall** | **0.9571** ← business-critical |
| **Rejected F1** | **0.9742** |

### Classification Report

```
              precision    recall  f1-score   support

        Paid       0.98      0.98      0.98      2976
     Pending       0.94      0.97      0.96      1255
    Rejected       0.99      0.96      0.97       769

    accuracy                           0.97      5000
   macro avg       0.97      0.97      0.97      5000
weighted avg       0.97      0.97      0.97      5000

```

---

## 3. Confusion Matrix

| Actual \ Pred | Paid | Pending | Rejected |
|---|---|---|---|
| **Paid** | 2909 | 62 | 5 |
| **Pending** | 31 | 1223 | 1 |
| **Rejected** | 17 | 16 | 736 |

---

## 4. Priority Business Metric — Rejected Claim Recall

> **Rejected-class Recall = 95.71%**
>
> For hospital finance teams, identifying Rejected claims early enables
> timely re-submission and reduces revenue leakage. A recall of ≥ 0.95
> for the Rejected class is the production target. Current model achieves
> **95.71%**, exceeding this threshold.

---

## 5. Segment Fairness Analysis

### By Insurance Provider
| segment    |   n_samples |   macro_f1 |   accuracy |
|:-----------|------------:|-----------:|-----------:|
| HealthPlus |        1245 |     0.9765 |     0.9767 |
| MediCareX  |        1325 |     0.9754 |     0.9781 |
| CareOne    |        1220 |     0.9653 |     0.9697 |
| SecureLife |        1210 |     0.9641 |     0.9694 |

### By Department
| segment     |   n_samples |   macro_f1 |   accuracy |
|:------------|------------:|-----------:|-----------:|
| General     |         872 |     0.9805 |     0.9817 |
| Cardiology  |         856 |     0.9733 |     0.9766 |
| ER          |         843 |     0.971  |     0.9727 |
| Neurology   |         831 |     0.9671 |     0.9723 |
| ICU         |         780 |     0.9655 |     0.9679 |
| Orthopedics |         818 |     0.9653 |     0.9694 |

### By Gender
| segment   |   n_samples |   macro_f1 |   accuracy |
|:----------|------------:|-----------:|-----------:|
| M         |        2409 |     0.9719 |     0.9751 |
| F         |        2591 |     0.9694 |     0.9722 |

---

## 6. Top SHAP Features (business impact on Rejected prediction)

| feature         |   mean_shap |
|:----------------|------------:|
| billed_amount   |   0.0267999 |
| approved_amount |   0.021652  |
| payment_days    |   0.0198566 |

---

## 7. Limitations & Assumptions

- **Temporal leakage risk:** `payment_days` is recorded only after a claim
  settles — in a real-time inference context this column must be excluded or
  replaced with an estimate. Consider maintaining two model variants.
- **Approved_amount imputation:** Patient-level median imputation was applied
  in Phase 2. In production, use real-time billing API data instead.
- **SMOTE on ordinal-encoded data:** SMOTE generates synthetic interpolations
  between ordinal integers, which is an approximation. Consider SMOTENC for
  mixed numeric/categorical in production.
- **Insurer-level drift:** Rejection policies may change quarterly. Retrain
  every 90 days or when PSI (Population Stability Index) > 0.20.
