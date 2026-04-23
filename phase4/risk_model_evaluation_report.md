# Model A — Visit Risk Classification: Evaluation Report
*Generated: 2026-04-23 09:14:35*

---

## 1. Model Summary

| Property | Value |
|---|---|
| Model | Random Forest (GridSearchCV Tuned) |
| Target | `risk_score` — Low / Medium / High |
| Train/Test split | Time-based on `visit_date` — 80% / 20% |
| Test set size | 5,000 rows |
| Class weight | balanced |
| Leakage guard | No billing columns used |

---

## 2. Overall Performance

| Metric | Value |
|---|---|
| Accuracy | 0.4058 |
| Macro F1 | 0.3326 |
| **High-Risk Recall** | **0.3850** ← business-critical |

### Classification Report

```
              precision    recall  f1-score   support

         Low       0.18      0.09      0.12      1024
      Medium       0.52      0.55      0.53      2480
        High       0.31      0.39      0.34      1496

    accuracy                           0.41      5000
   macro avg       0.34      0.34      0.33      5000
weighted avg       0.39      0.41      0.39      5000

```

---

## 3. Confusion Matrix

| Actual \ Pred | Low | Medium | High |
|---|---|---|---|
| **Low** | 1359 | 867 | 254 |
| **Medium** | 759 | 576 | 161 |
| **High** | 503 | 427 | 94 |

---

## 4. Priority Business Metric — High-Risk Recall

> **High-Risk Recall = 38.50%**
>
> This metric answers: *"Of all patients who are truly High Risk,
> what fraction does the model correctly flag?"*
> For clinical triage, false negatives (missed High Risk) are more costly
> than false positives. A recall ≥ 0.50 is considered operationally useful.

---

## 5. Segment Fairness Analysis

### By Gender
| segment   |   n_samples |   macro_f1 |   accuracy |
|:----------|------------:|-----------:|-----------:|
| F         |        2529 |     0.3333 |     0.4168 |
| M         |        2471 |     0.3313 |     0.3946 |

### By City
| segment   |   n_samples |   macro_f1 |   accuracy |
|:----------|------------:|-----------:|-----------:|
| Bangalore |         830 |     0.3474 |     0.4602 |
| Delhi     |         849 |     0.3379 |     0.4099 |
| Chennai   |         823 |     0.337  |     0.4192 |
| Mumbai    |         816 |     0.3276 |     0.3946 |
| Hyderabad |         893 |     0.3236 |     0.3875 |
| Pune      |         789 |     0.3133 |     0.3625 |

---

## 6. Top SHAP Features (business impact on High-Risk prediction)

| feature              |   mean_shap |
|:---------------------|------------:|
| chronic_flag         |  0.00612367 |
| age                  |  0.00556557 |
| length_of_stay_hours |  0.00555059 |

---

## 7. Limitations & Assumptions

- **Synthetic data:** `risk_score` is assigned independently of features in the
  synthetic dataset, resulting in lower-than-production F1 scores (~0.33 macro).
  In production, risk scores derived from clinical notes and vitals would yield
  significantly higher predictive power.
- **No temporal drift simulation:** The time-based split tests on a future window,
  but the synthetic process is stationary — real drift is expected in production.
- **No billing features used:** By design, to prevent target leakage.
- **Ordinal encoding of categoricals:** Suitable for tree models; logistic
  regression may benefit from one-hot encoding in production.
