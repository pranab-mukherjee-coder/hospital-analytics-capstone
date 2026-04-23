# Data Quality Report — Phase 2 EDA
*Generated: 2026-04-23 09:01:04*

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Source | hospital.db (SQLite) |
| Rows (master join) | 25,000 |
| Columns | 20 |
| Duplicate visit rows | 0 |

---

## 2. Null Value Analysis (pre-imputation)

|                 |   null_count |   null_pct |
|:----------------|-------------:|-----------:|
| approved_amount |         1318 |       5.27 |
| payment_days    |          790 |       3.16 |

### Imputation Strategy
- **Column:** `approved_amount` — 1,318 nulls (5.27%)
- **Column:** `payment_days` — 790 nulls (3.16%)
- **Method:** Patient-level median (`groupby patient_id → transform('median')`)
- **Fallback:** Global median for patients whose entire history is null
- **Rationale:** Patient-level medians capture individual billing behaviour better
  than a global mean, reducing imputation bias without introducing leakage.

---

## 3. Descriptive Statistics (numeric columns)

|       |      age |   length_of_stay_hours |   billed_amount |   approved_amount |   payment_days |
|:------|---------:|-----------------------:|----------------:|------------------:|---------------:|
| count | 25000    |               25000    |         25000   |          23682    |       24210    |
| mean  |    44.77 |                  19.55 |         20870.8 |          16348.1  |          13.05 |
| std   |    17.78 |                  12.31 |         12606.3 |          13778.8  |           7.24 |
| min   |     1    |                   0.5  |           500   |              0    |           1    |
| 25%   |    33    |                   9.96 |         11582.5 |           4603.07 |           8    |
| 50%   |    45    |                  18.2  |         19644.8 |          14379.6  |          13    |
| 75%   |    57    |                  27.31 |         28398.1 |          24845    |          17    |
| max   |    90    |                  78.42 |         88539   |          88539    |          55    |

---

## 4. Categorical Value Distributions

#### gender
| Value | Count |
|---|---|
| F | 12,739 |
| M | 12,261 |

#### city
| Value | Count |
|---|---|
| Hyderabad | 4,370 |
| Pune | 4,221 |
| Bangalore | 4,205 |
| Mumbai | 4,122 |
| Delhi | 4,107 |
| Chennai | 3,975 |

#### insurance_provider
| Value | Count |
|---|---|
| MediCareX | 6,532 |
| CareOne | 6,283 |
| HealthPlus | 6,220 |
| SecureLife | 5,965 |

#### department
| Value | Count |
|---|---|
| General | 4,228 |
| ER | 4,220 |
| Neurology | 4,165 |
| Orthopedics | 4,164 |
| Cardiology | 4,159 |
| ICU | 4,064 |

#### visit_type
| Value | Count |
|---|---|
| ER | 8,382 |
| OPD | 8,381 |
| ICU | 8,237 |

#### risk_score
| Value | Count |
|---|---|
| Low | 12,470 |
| Medium | 7,496 |
| High | 5,034 |

#### claim_status
| Value | Count |
|---|---|
| Paid | 14,940 |
| Pending | 6,263 |
| Rejected | 3,797 |


---

## 5. Outlier Detection & Capping (IQR method)

### Method
- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR
- Values beyond fences are **clipped** (Winsorised) — not removed

| column               |       Q1 |       Q3 |      IQR |   lower_fence |   upper_fence |   outliers_capped |
|:---------------------|---------:|---------:|---------:|--------------:|--------------:|------------------:|
| billed_amount        | 11582.5  | 28398.1  | 16815.6  |     -13641    |      53621.5  |               373 |
| payment_days         |     8    |    17    |     9    |         -5.5  |         30.5  |               511 |
| length_of_stay_hours |     9.96 |    27.31 |    17.35 |        -16.07 |         53.34 |               256 |

---

## 6. Engineered Features

| Feature | dtype | Nulls after engineering |
|---|---|---|
| `is_chronic` | int64 | 0 |
| `days_since_registration` | int64 | 0 |
| `avg_los_per_patient` | float64 | 0 |
| `risk_score_encoded` | int64 | 0 |
| `visit_frequency` | int64 | 0 |
| `visit_month` | int32 | 0 |
| `visit_quarter` | int32 | 0 |
| `log_billed_amount` | float64 | 0 |
| `log_approved_amount` | float64 | 0 |
| `billed_to_approved_ratio` | float64 | 0 |
| `provider_rejection_rate` | float64 | 0 |

### Feature Descriptions
| Feature | Description |
|---|---|
| `visit_frequency` | Total visit count per patient (from master table) |
| `avg_los_per_patient` | Mean `length_of_stay_hours` per patient |
| `provider_rejection_rate` | Fraction of rejected claims for the patient's insurer |
| `days_since_registration` | Days between `registration_date` and `visit_date` |
| `visit_month` | Calendar month of visit (1–12) |
| `visit_quarter` | Calendar quarter of visit (1–4) |
| `billed_to_approved_ratio` | `billed_amount / approved_amount` — billing efficiency |
| `is_chronic` | Binary alias for `chronic_flag` |
| `risk_score_encoded` | Ordinal encoding: Low=0, Medium=1, High=2 |
| `log_billed_amount` | log1p transform of `billed_amount` (reduces skew) |
| `log_approved_amount` | log1p transform of `approved_amount` |

---

## 7. Data Leakage Policy

> **Model A (Risk Classification)** must NOT use any billing columns.
> Billing outcomes occur after the risk score is assigned — including them
> would constitute target/temporal leakage.
>
> Excluded for Model A: `billed_amount`, `approved_amount`,
> `billed_to_approved_ratio`, `log_billed_amount`, `log_approved_amount`,
> `claim_status`, `payment_days`.

---

## 8. model_table.csv Summary

| Property | Value |
|---|---|
| File | `phase2/model_table.csv` |
| Rows | 25,000 |
| Columns | 31 |
| Nulls remaining | 0 |
| Ready for Phase 3 | YES |

---
*End of Data Quality Report*
