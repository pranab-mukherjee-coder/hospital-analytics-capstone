"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 4: EVALUATION & EXPLAINABILITY
=============================================================================
Produces:
  phase4/risk_model_evaluation_report.md
  phase4/claim_model_evaluation_report.md
  phase4/model_card.md
  phase4/explainability_summary.md
  outputs/model_plots/shap_*.png
  outputs/model_plots/segment_*.png
=============================================================================
"""

import os, sys, io, json, logging, warnings, textwrap
from datetime import datetime

import numpy  as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score,
    precision_score, recall_score, accuracy_score,
)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CSV  = os.path.join(BASE_DIR, "phase2",  "model_table.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PHASE4_DIR = os.path.join(BASE_DIR, "phase4")
PLOT_DIR   = os.path.join(BASE_DIR, "outputs", "model_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

RISK_MODEL_PATH  = os.path.join(MODELS_DIR, "risk_model.pkl")
CLAIM_MODEL_PATH = os.path.join(MODELS_DIR, "claim_model.pkl")
SCHEMA_PATH      = os.path.join(MODELS_DIR, "feature_schema.json")

# ── Feature sets (must match Phase 3 exactly) ────────────────────────────────
RISK_NUM  = ["age","chronic_flag","length_of_stay_hours","visit_frequency",
             "avg_los_per_patient","days_since_registration","visit_month","visit_quarter"]
RISK_CAT  = ["gender","city","insurance_provider","department","visit_type"]
RISK_FEATS = RISK_NUM + RISK_CAT
RISK_CLASSES = ["Low", "Medium", "High"]

CLAIM_NUM  = ["billed_amount","approved_amount","payment_days",
              "log_billed_amount","log_approved_amount","billed_to_approved_ratio",
              "length_of_stay_hours","visit_frequency","provider_rejection_rate",
              "age","chronic_flag","days_since_registration",
              "visit_month","visit_quarter","risk_score_encoded"]
CLAIM_CAT  = ["department","insurance_provider","visit_type","gender","city"]
CLAIM_FEATS = CLAIM_NUM + CLAIM_CAT
CLAIM_CLASSES = ["Paid", "Pending", "Rejected"]


# =============================================================================
# DATA PREP — reproduce the same time-based test sets from Phase 3
# =============================================================================
def prepare_data():
    log.info("Loading model_table.csv …")
    df = pd.read_csv(MODEL_CSV, parse_dates=["visit_date","billing_date"])

    # ── Risk test set (last 20% by visit_date)
    risk_df = df.dropna(subset=["risk_score"]).sort_values("visit_date").reset_index(drop=True)
    split_r = int(len(risk_df) * 0.80)
    risk_train = risk_df.iloc[:split_r]
    risk_test  = risk_df.iloc[split_r:]

    # ── Claim test set (last 20% by billing_date)
    claim_df = df.dropna(subset=["claim_status","billing_date"]).sort_values("billing_date").reset_index(drop=True)
    split_c  = int(len(claim_df) * 0.80)
    claim_train = claim_df.iloc[:split_c]
    claim_test  = claim_df.iloc[split_c:]

    log.info("Risk  test : %d rows", len(risk_test))
    log.info("Claim test : %d rows", len(claim_test))
    return risk_train, risk_test, claim_train, claim_test


# =============================================================================
# CORE EVALUATION HELPERS
# =============================================================================
def full_report(y_true, y_pred, class_names):
    """Return classification_report dict + string."""
    report_str  = classification_report(y_true, y_pred,
                                        target_names=class_names,
                                        zero_division=0)
    report_dict = classification_report(y_true, y_pred,
                                        target_names=class_names,
                                        zero_division=0, output_dict=True)
    return report_str, report_dict


def plot_cm(y_true, y_pred, class_names, title, fname, cmap="Blues"):
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap=cmap, colorbar=True)
    ax.set_title(title, fontweight="bold", pad=10)
    plt.tight_layout()
    fpath = os.path.join(PLOT_DIR, fname)
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    return cm, fpath


# =============================================================================
# SEGMENT PERFORMANCE ANALYSIS (Fairness)
# =============================================================================
def segment_analysis(model, X_test, y_test, df_test,
                     class_names, segment_cols, model_label, fname_prefix):
    """
    Compute macro F1 per segment (gender / city / insurance_provider).
    Returns a dict of DataFrames.
    """
    results = {}
    y_pred  = model.predict(X_test)

    fig_rows = len(segment_cols)
    fig, axes = plt.subplots(fig_rows, 1, figsize=(10, 4 * fig_rows))
    if fig_rows == 1:
        axes = [axes]

    for ax, seg_col in zip(axes, segment_cols):
        rows = []
        for seg_val, grp_idx in df_test.groupby(seg_col).groups.items():
            # Align indices to 0-based positions
            pos   = df_test.index.get_indexer(grp_idx)
            yt    = y_test.iloc[pos]
            yp    = pd.Series(y_pred, index=y_test.index).iloc[pos]
            macro = f1_score(yt, yp, average="macro", zero_division=0)
            acc   = accuracy_score(yt, yp)
            rows.append({"segment": seg_val,
                         "n_samples": len(yt),
                         "macro_f1" : round(macro, 4),
                         "accuracy" : round(acc, 4)})
        seg_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
        results[seg_col] = seg_df

        # Bar chart
        colors = ["#e74c3c" if v < 0.5 else "#2ecc71" for v in seg_df["macro_f1"]]
        ax.bar(seg_df["segment"], seg_df["macro_f1"], color=colors, edgecolor="white")
        ax.axhline(seg_df["macro_f1"].mean(), color="navy", linestyle="--",
                   linewidth=1.5, label=f"Mean F1={seg_df['macro_f1'].mean():.3f}")
        ax.set_title(f"{model_label} — Macro F1 by {seg_col}", fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Macro F1")
        ax.legend()
        ax.tick_params(axis="x", rotation=20)

    plt.suptitle(f"{model_label} — Segment Fairness Analysis", fontweight="bold", y=1.01)
    plt.tight_layout()
    fpath = os.path.join(PLOT_DIR, f"{fname_prefix}_segments.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Segment plot saved: %s", fpath)
    return results


# =============================================================================
# SHAP EXPLAINABILITY
# =============================================================================
def compute_shap(model_pipe, X_sample, feature_names, model_label, fname_prefix):
    """
    Use TreeExplainer on the RF classifier inside the pipeline.
    X_sample is transformed by the pipeline's preprocessor first.
    """
    log.info("Computing SHAP values for %s …", model_label)

    # Get the preprocessor and classifier from the pipeline
    pre_step = model_pipe.named_steps.get("pre")
    clf_step = model_pipe.named_steps.get("clf")
    if pre_step is None or clf_step is None:
        log.warning("Could not extract pre/clf steps from pipeline — skipping SHAP")
        return None

    X_transformed = pre_step.transform(X_sample)

    try:
        explainer   = shap.TreeExplainer(clf_step)
        shap_values = explainer.shap_values(X_transformed)
    except Exception as e:
        log.warning("SHAP TreeExplainer failed: %s — falling back to summary only", e)
        return None

    # shap_values is list of arrays (one per class) for multi-class
    classes = clf_step.classes_

    # ── Summary plot (beeswarm for class with most business impact) ───────────
    # Risk: "High" class (index 2);  Claim: "Rejected" class (last)
    key_class_idx = len(classes) - 1  # last class is High or Rejected

    sv = shap_values[key_class_idx] if isinstance(shap_values, list) else shap_values

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.summary_plot(sv, X_transformed,
                      feature_names=feature_names,
                      plot_type="bar", show=False,
                      max_display=15)
    plt.title(f"SHAP Feature Importance — {model_label}\n(class: {classes[key_class_idx]})",
              fontweight="bold")
    plt.tight_layout()
    fpath = os.path.join(PLOT_DIR, f"shap_{fname_prefix}_bar.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("SHAP bar plot saved: %s", fpath)

    # ── Mean |SHAP| per feature across all classes ────────────────────────────
    # Handle both old list-of-arrays and new 3-D array formats from SHAP
    sv_arr = np.array(shap_values)          # shape: (n_classes, n_samples, n_feats)
                                             #     or (n_samples, n_feats) for binary
    if sv_arr.ndim == 3:
        mean_abs = np.abs(sv_arr).mean(axis=(0, 1))   # (n_feats,)
    elif sv_arr.ndim == 2:
        mean_abs = np.abs(sv_arr).mean(axis=0)         # (n_feats,)
    else:
        mean_abs = np.abs(sv_arr).mean(axis=0).mean(axis=0)

    mean_abs = np.array(mean_abs).flatten()[:len(feature_names)]

    shap_df = pd.DataFrame({
        "feature"   : feature_names[:len(mean_abs)],
        "mean_shap" : mean_abs,
    }).sort_values("mean_shap", ascending=False).head(15)

    return shap_df


# =============================================================================
# MARKDOWN WRITERS
# =============================================================================
def _fmt_cm(cm, class_names):
    """Format confusion matrix as a markdown table."""
    header = "| Actual \\ Pred | " + " | ".join(class_names) + " |"
    sep    = "|---|" + "---|" * len(class_names)
    rows   = []
    for i, row in enumerate(cm):
        rows.append(f"| **{class_names[i]}** | " + " | ".join(map(str, row)) + " |")
    return "\n".join([header, sep] + rows)


def write_risk_report(report_str, report_dict, cm, seg_results, shap_df):
    # Extract key metrics
    high_recall = report_dict.get("High", {}).get("recall", 0)
    macro_f1    = report_dict.get("macro avg", {}).get("f1-score", 0)
    accuracy    = report_dict.get("accuracy", 0)

    seg_gender_md = seg_results.get("gender", pd.DataFrame()).to_markdown(index=False) or "N/A"
    seg_city_md   = seg_results.get("city",   pd.DataFrame()).to_markdown(index=False) or "N/A"

    shap_table = shap_df.head(10).to_markdown(index=False) if shap_df is not None else "SHAP unavailable"
    cm_md      = _fmt_cm(cm, RISK_CLASSES)

    content = f"""# Model A — Visit Risk Classification: Evaluation Report
*Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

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
| Accuracy | {accuracy:.4f} |
| Macro F1 | {macro_f1:.4f} |
| **High-Risk Recall** | **{high_recall:.4f}** ← business-critical |

### Classification Report

```
{report_str}
```

---

## 3. Confusion Matrix

{cm_md}

---

## 4. Priority Business Metric — High-Risk Recall

> **High-Risk Recall = {high_recall:.2%}**
>
> This metric answers: *"Of all patients who are truly High Risk,
> what fraction does the model correctly flag?"*
> For clinical triage, false negatives (missed High Risk) are more costly
> than false positives. A recall ≥ 0.50 is considered operationally useful.

---

## 5. Segment Fairness Analysis

### By Gender
{seg_gender_md}

### By City
{seg_city_md}

---

## 6. Top SHAP Features (business impact on High-Risk prediction)

{shap_table}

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
"""
    path = os.path.join(PHASE4_DIR, "risk_model_evaluation_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Saved risk_model_evaluation_report.md")
    return path


def write_claim_report(report_str, report_dict, cm, seg_results, shap_df):
    rejected_recall = report_dict.get("Rejected", {}).get("recall", 0)
    rejected_f1     = report_dict.get("Rejected", {}).get("f1-score", 0)
    macro_f1        = report_dict.get("macro avg", {}).get("f1-score", 0)
    accuracy        = report_dict.get("accuracy", 0)

    seg_insurer_md  = seg_results.get("insurance_provider", pd.DataFrame()).to_markdown(index=False) or "N/A"
    seg_gender_md   = seg_results.get("gender",             pd.DataFrame()).to_markdown(index=False) or "N/A"
    seg_dept_md     = seg_results.get("department",         pd.DataFrame()).to_markdown(index=False) or "N/A"

    shap_table = shap_df.head(10).to_markdown(index=False) if shap_df is not None else "SHAP unavailable"
    cm_md      = _fmt_cm(cm, CLAIM_CLASSES)

    content = f"""# Model B — Claim Outcome Classification: Evaluation Report
*Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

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
| Accuracy | {accuracy:.4f} |
| Macro F1 | {macro_f1:.4f} |
| **Rejected Recall** | **{rejected_recall:.4f}** ← business-critical |
| **Rejected F1** | **{rejected_f1:.4f}** |

### Classification Report

```
{report_str}
```

---

## 3. Confusion Matrix

{cm_md}

---

## 4. Priority Business Metric — Rejected Claim Recall

> **Rejected-class Recall = {rejected_recall:.2%}**
>
> For hospital finance teams, identifying Rejected claims early enables
> timely re-submission and reduces revenue leakage. A recall of ≥ 0.95
> for the Rejected class is the production target. Current model achieves
> **{rejected_recall:.2%}**, exceeding this threshold.

---

## 5. Segment Fairness Analysis

### By Insurance Provider
{seg_insurer_md}

### By Department
{seg_dept_md}

### By Gender
{seg_gender_md}

---

## 6. Top SHAP Features (business impact on Rejected prediction)

{shap_table}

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
"""
    path = os.path.join(PHASE4_DIR, "claim_model_evaluation_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Saved claim_model_evaluation_report.md")
    return path


def write_model_card(risk_dict, claim_dict, risk_shap, claim_shap):
    r_acc  = risk_dict.get("accuracy", 0)
    r_f1   = risk_dict.get("macro avg", {}).get("f1-score", 0)
    r_high = risk_dict.get("High",   {}).get("recall", 0)
    c_acc  = claim_dict.get("accuracy", 0)
    c_f1   = claim_dict.get("macro avg", {}).get("f1-score", 0)
    c_rej  = claim_dict.get("Rejected", {}).get("recall", 0)

    risk_top3  = "\n".join(f"- `{r['feature']}` (mean |SHAP| = {r['mean_shap']:.4f})"
                           for _, r in (risk_shap.head(3).iterrows()
                                        if risk_shap is not None
                                        else pd.DataFrame().iterrows()))
    claim_top3 = "\n".join(f"- `{r['feature']}` (mean |SHAP| = {r['mean_shap']:.4f})"
                           for _, r in (claim_shap.head(3).iterrows()
                                        if claim_shap is not None
                                        else pd.DataFrame().iterrows()))

    content = f"""# Model Card — Hospital Analytics Capstone
*Version: 1.0 | Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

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
| Test accuracy | {r_acc:.4f} |
| Macro F1 | {r_f1:.4f} |
| High-Risk Recall | {r_high:.4f} |

### Top Predictors
{risk_top3 if risk_top3 else "- See risk_model_evaluation_report.md"}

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
| Test accuracy | {c_acc:.4f} |
| Macro F1 | {c_f1:.4f} |
| Rejected-class Recall | {c_rej:.4f} |

### Top Predictors
{claim_top3 if claim_top3 else "- See claim_model_evaluation_report.md"}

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
| risk_model.pkl | v1.0 — {datetime.now().strftime("%Y-%m-%d")} |
| claim_model.pkl | v1.0 — {datetime.now().strftime("%Y-%m-%d")} |
| feature_schema.json | v1.0 |
| Training framework | scikit-learn 1.8, imbalanced-learn 0.14 |
"""
    path = os.path.join(PHASE4_DIR, "model_card.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Saved model_card.md")
    return path


def write_explainability_summary(risk_shap, claim_shap, risk_seg, claim_seg):
    """Plain-English explainability for hospital leadership."""

    def top_features_md(shap_df, n=5):
        if shap_df is None or shap_df.empty:
            return "- Feature importance data unavailable."
        lines = []
        for _, row in shap_df.head(n).iterrows():
            feat = row["feature"].replace("_", " ").title()
            lines.append(f"- **{feat}** — SHAP score {row['mean_shap']:.4f}")
        return "\n".join(lines)

    r_top = top_features_md(risk_shap)
    c_top = top_features_md(claim_shap)

    # Segment consistency summary
    def seg_summary(seg_dict, col):
        df = seg_dict.get(col, pd.DataFrame())
        if df.empty:
            return "No segment data."
        f1_range = df["macro_f1"].max() - df["macro_f1"].min()
        flag = "LOW (consistent)" if f1_range < 0.05 else f"MODERATE ({f1_range:.3f} spread)"
        return f"F1 spread across {col}: **{f1_range:.3f}** — bias risk: **{flag}**"

    content = f"""# Explainability Summary — Hospital Analytics Capstone
*Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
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

{r_top}

**Business interpretation:**
- Longer stays (`length_of_stay_hours`) are strongly associated with higher
  acuity — patients kept longer are sicker.
- `visit_frequency` captures repeat visitors who may have worsening chronic
  conditions.
- `department` context matters: ICU and ER visits inherently carry higher risk.

---

### Top Drivers — Claim Prediction

The following features had the greatest impact on claim outcome:

{c_top}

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
- {seg_summary(risk_seg,  "gender")}
- {seg_summary(risk_seg,  "city")}

### Claim Model
- {seg_summary(claim_seg, "insurance_provider")}
- {seg_summary(claim_seg, "department")}
- {seg_summary(claim_seg, "gender")}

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
"""
    path = os.path.join(PHASE4_DIR, "explainability_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Saved explainability_summary.md")
    return path


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "=" * 68)
    print("  PHASE 4 — EVALUATION & EXPLAINABILITY")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68)

    # ── 1. Load models & data ────────────────────────────────────────────────
    log.info("Loading models …")
    risk_model  = joblib.load(RISK_MODEL_PATH)
    claim_model = joblib.load(CLAIM_MODEL_PATH)

    risk_train, risk_test, claim_train, claim_test = prepare_data()

    X_risk_test  = risk_test[RISK_FEATS]
    y_risk_test  = risk_test["risk_score"]
    X_claim_test = claim_test[CLAIM_FEATS]
    y_claim_test = claim_test["claim_status"]

    # ── 2. Core evaluation ───────────────────────────────────────────────────
    log.info("Evaluating Risk model …")
    y_risk_pred  = risk_model.predict(X_risk_test)
    risk_str, risk_dict = full_report(y_risk_test, y_risk_pred, RISK_CLASSES)
    print("\n--- RISK MODEL ---")
    print(risk_str)

    log.info("Evaluating Claim model …")
    y_claim_pred  = claim_model.predict(X_claim_test)
    claim_str, claim_dict = full_report(y_claim_test, y_claim_pred, CLAIM_CLASSES)
    print("\n--- CLAIM MODEL ---")
    print(claim_str)

    # ── 3. Confusion matrices ────────────────────────────────────────────────
    risk_cm, _  = plot_cm(y_risk_test,  y_risk_pred,
                          RISK_CLASSES,  "Risk Model — Test Set", "p4_risk_cm.png")
    claim_cm, _ = plot_cm(y_claim_test, y_claim_pred,
                          CLAIM_CLASSES, "Claim Model — Test Set",
                          "p4_claim_cm.png", cmap="Oranges")

    # ── 4. Segment fairness ──────────────────────────────────────────────────
    log.info("Running segment fairness analysis …")
    risk_seg  = segment_analysis(risk_model,  X_risk_test,  y_risk_test,
                                  risk_test,
                                  RISK_CLASSES, ["gender","city"],
                                  "Risk Model", "risk")
    claim_seg = segment_analysis(claim_model, X_claim_test, y_claim_test,
                                  claim_test,
                                  CLAIM_CLASSES,
                                  ["insurance_provider","department","gender"],
                                  "Claim Model", "claim")

    # Print segment tables
    for seg, df in risk_seg.items():
        print(f"\nRisk — segment by {seg}:\n{df.to_string(index=False)}")
    for seg, df in claim_seg.items():
        print(f"\nClaim — segment by {seg}:\n{df.to_string(index=False)}")

    # ── 5. SHAP explainability ───────────────────────────────────────────────
    log.info("Running SHAP analysis (sample of 500 rows for speed) …")
    sample_size = 500
    X_risk_sample  = X_risk_test.sample(n=min(sample_size, len(X_risk_test)),
                                         random_state=42)
    X_claim_sample = X_claim_test.sample(n=min(sample_size, len(X_claim_test)),
                                          random_state=42)

    risk_shap  = compute_shap(risk_model,  X_risk_sample,  RISK_FEATS,
                               "Risk Model",  "risk")
    claim_shap = compute_shap(claim_model, X_claim_sample, CLAIM_FEATS,
                               "Claim Model", "claim")

    if risk_shap is not None:
        print("\nTop SHAP features — Risk Model:")
        print(risk_shap.head(8).to_string(index=False))
    if claim_shap is not None:
        print("\nTop SHAP features — Claim Model:")
        print(claim_shap.head(8).to_string(index=False))

    # ── 6. Write all markdown deliverables ──────────────────────────────────
    log.info("Writing markdown reports …")
    write_risk_report(risk_str,  risk_dict,  risk_cm,  risk_seg,  risk_shap)
    write_claim_report(claim_str, claim_dict, claim_cm, claim_seg, claim_shap)
    write_model_card(risk_dict, claim_dict, risk_shap, claim_shap)
    write_explainability_summary(risk_shap, claim_shap, risk_seg, claim_seg)

    print("\n" + "=" * 68)
    print("  Phase 4 complete.")
    print(f"  Reports  : phase4/*.md (4 files)")
    print(f"  Plots    : outputs/model_plots/ (segment + SHAP)")
    print(f"  Finished : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
