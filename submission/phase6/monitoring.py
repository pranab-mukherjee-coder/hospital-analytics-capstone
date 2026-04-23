"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 6: MONITORING & DRIFT DETECTION
=============================================================================
Responsibilities
  1. Data validation  — missing values, numeric ranges, unseen categories
  2. Feature drift    — Population Stability Index (PSI) on numeric features
                        Chi-square test on categorical features
                        Evidently DataDriftReport (HTML) when available
  3. Prediction drift — track class distribution shift over time
  4. Audit log        — model version registry + prediction log summariser
  5. Reporting        — write drift_detection_report.md + evidently HTML

Usage
  python phase6/monitoring.py              # full run
  python phase6/monitoring.py --validate-only   # data checks only
=============================================================================
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                                  encoding="utf-8", errors="replace")

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
PHASE6_DIR = Path(__file__).resolve().parent
MODEL_CSV  = BASE_DIR / "phase2" / "model_table.csv"
PRED_LOG   = BASE_DIR / "outputs" / "prediction_log.jsonl"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR   = OUTPUT_DIR / "model_plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Try importing Evidently (graceful fallback if not installed) ─────────────
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently import ColumnMapping
    EVIDENTLY_AVAILABLE = True
    log.info("Evidently available — HTML drift reports will be generated.")
except ImportError:
    EVIDENTLY_AVAILABLE = False
    log.warning("Evidently not installed — using PSI/chi-sq drift detection only.")

# ── Matplotlib (non-interactive) ─────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid", font_scale=1.05)

# ── Feature definitions ──────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "age", "length_of_stay_hours", "billed_amount", "approved_amount",
    "payment_days", "visit_frequency", "avg_los_per_patient",
    "days_since_registration", "billed_to_approved_ratio",
    "provider_rejection_rate",
]
CATEGORICAL_FEATURES = [
    "gender", "city", "insurance_provider", "department",
    "visit_type", "risk_score", "claim_status",
]

# ── Valid domain ranges / categories (from project spec & Phase 3) ──────────
VALID_RANGES = {
    "age"                   : (0,    120),
    "length_of_stay_hours"  : (0,    500),
    "billed_amount"         : (0,    200_000),
    "approved_amount"       : (0,    200_000),
    "payment_days"          : (0,    365),
    "visit_frequency"       : (1,    500),
    "days_since_registration": (0,   10_000),
    "visit_month"           : (1,    12),
    "visit_quarter"         : (1,    4),
    "chronic_flag"          : (0,    1),
    "risk_score_encoded"    : (0,    2),
}
VALID_CATEGORIES = {
    "gender"            : {"M", "F"},
    "visit_type"        : {"OPD", "ER", "ICU"},
    "risk_score"        : {"Low", "Medium", "High"},
    "claim_status"      : {"Paid", "Pending", "Rejected"},
    "insurance_provider": {"CareOne", "HealthPlus", "MediCareX", "SecureLife"},
    "city"              : {"Bangalore", "Chennai", "Delhi",
                           "Hyderabad", "Mumbai", "Pune"},
    "department"        : {"Cardiology", "ER", "General",
                           "ICU", "Neurology", "Orthopedics"},
}

PSI_THRESHOLD     = 0.20   # Population Stability Index — alert if > 0.20
CHI2_P_THRESHOLD  = 0.05   # Chi-square p-value — alert if < 0.05


# =============================================================================
# 1. DATA VALIDATION
# =============================================================================
def validate_dataframe(df: pd.DataFrame, label: str = "dataset") -> Dict:
    """
    Checks:
      A) Missing values
      B) Numeric ranges (out-of-bounds)
      C) Unseen / invalid categories
    Returns a structured report dict.
    """
    log.info("Validating %s (%d rows) …", label, len(df))
    issues = []

    # A — Missing values
    null_counts = df.isnull().sum()
    for col, cnt in null_counts[null_counts > 0].items():
        pct = cnt / len(df) * 100
        issues.append({
            "check"  : "missing_values",
            "column" : col,
            "count"  : int(cnt),
            "pct"    : round(pct, 2),
            "severity": "HIGH" if pct > 5 else "MEDIUM",
        })

    # B — Numeric out-of-bounds
    for col, (lo, hi) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        cnt  = mask.sum()
        if cnt > 0:
            issues.append({
                "check"   : "out_of_range",
                "column"  : col,
                "count"   : int(cnt),
                "pct"     : round(cnt / len(df) * 100, 2),
                "expected": f"[{lo}, {hi}]",
                "severity": "HIGH",
            })

    # C — Unseen / invalid categories
    for col, valid_set in VALID_CATEGORIES.items():
        if col not in df.columns:
            continue
        unseen = set(df[col].dropna().unique()) - valid_set
        if unseen:
            issues.append({
                "check"   : "unseen_category",
                "column"  : col,
                "count"   : int(df[col].isin(unseen).sum()),
                "values"  : sorted(str(x) for x in unseen),
                "severity": "HIGH",
            })

    result = {
        "label"      : label,
        "rows"       : len(df),
        "issues"     : issues,
        "pass"       : len(issues) == 0,
        "high_count" : sum(1 for i in issues if i["severity"] == "HIGH"),
        "medium_count": sum(1 for i in issues if i["severity"] == "MEDIUM"),
    }

    if result["pass"]:
        log.info("  Validation PASSED — no issues found.")
    else:
        log.warning("  Validation found %d issue(s) (%d HIGH, %d MEDIUM)",
                    len(issues), result["high_count"], result["medium_count"])
    return result


# =============================================================================
# 2. PSI — POPULATION STABILITY INDEX (numeric drift)
# =============================================================================
def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """
    PSI = sum((actual% - expected%) * ln(actual% / expected%))
    < 0.10  : No drift
    0.10–0.20: Minor drift
    > 0.20  : Significant drift — model retraining recommended
    """
    ref_clean = reference.dropna()
    cur_clean = current.dropna()

    # Use reference distribution to define bins
    breakpoints = np.percentile(ref_clean, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)          # remove duplicates
    if len(breakpoints) < 3:
        return 0.0                                 # not enough distinct values

    ref_counts = np.histogram(ref_clean, bins=breakpoints)[0]
    cur_counts = np.histogram(cur_clean, bins=breakpoints)[0]

    # Add small epsilon to avoid log(0)
    eps = 1e-6
    ref_pct = (ref_counts + eps) / (len(ref_clean) + eps * len(ref_counts))
    cur_pct = (cur_counts + eps) / (len(cur_clean) + eps * len(cur_counts))

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


# =============================================================================
# 3. CHI-SQUARE TEST (categorical drift)
# =============================================================================
def chi2_drift(reference: pd.Series, current: pd.Series) -> Tuple[float, float]:
    """Returns (chi2_stat, p_value). Low p → distribution has shifted."""
    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()
    all_cats   = ref_counts.index.union(cur_counts.index)
    ref_v = np.array([ref_counts.get(c, 0) for c in all_cats], dtype=float)
    cur_v = np.array([cur_counts.get(c, 0) for c in all_cats], dtype=float)
    # Add small smoothing to avoid zero cells
    ref_v = ref_v + 0.5
    cur_v = cur_v + 0.5
    # Scale current to same total as reference so chi-sq sum constraint holds
    cur_v = cur_v / cur_v.sum() * ref_v.sum()
    chi2, p = stats.chisquare(cur_v, f_exp=ref_v)
    return float(chi2), float(p)


# =============================================================================
# 4. FULL DRIFT ANALYSIS
# =============================================================================
def run_drift_analysis(
    reference_df: pd.DataFrame,
    current_df:   pd.DataFrame,
) -> Dict:
    """
    Compare reference (training) vs current (test / production) distributions.
    Returns structured drift report.
    """
    log.info("Running drift analysis …")
    log.info("  Reference: %d rows | Current: %d rows",
             len(reference_df), len(current_df))

    num_results  = []
    cat_results  = []
    drifted_cols = []

    # ── Numeric features — PSI ───────────────────────────────────────────────
    for col in NUMERIC_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        score = psi(reference_df[col], current_df[col])
        drift = score > PSI_THRESHOLD
        num_results.append({
            "feature"  : col,
            "psi"      : round(score, 4),
            "drift"    : drift,
            "severity" : "HIGH" if score > 0.25 else
                         ("MEDIUM" if score > 0.10 else "LOW"),
        })
        if drift:
            drifted_cols.append(col)

    # ── Categorical features — Chi-square ────────────────────────────────────
    for col in CATEGORICAL_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        chi2, p_val = chi2_drift(reference_df[col], current_df[col])
        drift = p_val < CHI2_P_THRESHOLD
        cat_results.append({
            "feature"  : col,
            "chi2_stat": round(chi2, 4),
            "p_value"  : round(p_val, 4),
            "drift"    : drift,
            "severity" : "HIGH"   if (drift and p_val < 0.01) else
                         ("MEDIUM" if drift else "LOW"),
        })
        if drift:
            drifted_cols.append(col)

    result = {
        "timestamp"      : datetime.now(timezone.utc).isoformat(),
        "reference_rows" : len(reference_df),
        "current_rows"   : len(current_df),
        "numeric_drift"  : num_results,
        "categorical_drift": cat_results,
        "drifted_features": drifted_cols,
        "drift_detected" : len(drifted_cols) > 0,
        "psi_threshold"  : PSI_THRESHOLD,
        "chi2_threshold" : CHI2_P_THRESHOLD,
    }
    log.info("  Drifted features (%d): %s",
             len(drifted_cols), drifted_cols or "none")
    return result


# =============================================================================
# 5. PREDICTION DRIFT
# =============================================================================
def analyse_prediction_drift(log_path: Path) -> Optional[Dict]:
    """
    Read prediction_log.jsonl and check if the class distribution
    has shifted compared to the training distribution.
    """
    if not log_path.exists():
        log.warning("Prediction log not found: %s", log_path)
        return None

    records = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return None

    df_log = pd.DataFrame(records)
    log.info("Prediction log: %d records from %s to %s",
             len(df_log),
             df_log["timestamp"].min()[:10],
             df_log["timestamp"].max()[:10])

    # Split by endpoint
    risk_preds  = df_log[df_log["endpoint"] == "/predict/risk"]["prediction"]
    claim_preds = df_log[df_log["endpoint"] == "/predict/claim"]["prediction"]

    # Expected distributions from training (Phase 3)
    risk_expected  = {"Low": 0.50, "Medium": 0.30, "High": 0.20}
    claim_expected = {"Paid": 0.60, "Pending": 0.25, "Rejected": 0.15}

    def dist_drift(actual_series, expected_dist):
        if len(actual_series) < 10:
            return {"status": "insufficient_data", "n": len(actual_series)}
        actual_dist = actual_series.value_counts(normalize=True).to_dict()
        max_shift   = max(abs(actual_dist.get(k, 0) - v)
                          for k, v in expected_dist.items())
        return {
            "actual_distribution" : {k: round(v, 4)
                                     for k, v in actual_dist.items()},
            "expected_distribution": expected_dist,
            "max_shift"           : round(max_shift, 4),
            "drift_detected"      : max_shift > 0.10,
            "n_predictions"       : len(actual_series),
        }

    return {
        "risk_prediction_drift" : dist_drift(risk_preds,  risk_expected),
        "claim_prediction_drift": dist_drift(claim_preds, claim_expected),
        "revenue_alert_rate"    : (
            round(df_log[df_log["endpoint"] == "/predict/claim"]
                  .get("revenue_alert", pd.Series(dtype=bool))
                  .mean(), 4)
            if "revenue_alert" in df_log.columns else None
        ),
        "total_predictions": len(df_log),
    }


# =============================================================================
# 6. EVIDENTLY HTML REPORT
# =============================================================================
def run_evidently_report(
    reference_df: pd.DataFrame,
    current_df:   pd.DataFrame,
    report_path:  Path,
):
    if not EVIDENTLY_AVAILABLE:
        log.info("Evidently not available — skipping HTML report.")
        return

    log.info("Generating Evidently DataDrift + DataQuality HTML report …")

    # Select only columns that both DataFrames share
    shared_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
                   if c in reference_df.columns and c in current_df.columns]

    ref = reference_df[shared_cols].copy()
    cur = current_df[shared_cols].copy()

    column_mapping = ColumnMapping(
        numerical_features   = [c for c in NUMERIC_FEATURES   if c in shared_cols],
        categorical_features = [c for c in CATEGORICAL_FEATURES if c in shared_cols],
    )

    try:
        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=ref, current_data=cur,
                   column_mapping=column_mapping)
        report.save_html(str(report_path))
        log.info("Evidently report saved: %s", report_path)
    except Exception as exc:
        log.warning("Evidently report failed: %s", exc)


# =============================================================================
# 7. DRIFT VISUALISATION
# =============================================================================
def plot_drift_summary(drift_result: Dict):
    num_df = pd.DataFrame(drift_result["numeric_drift"])
    cat_df = pd.DataFrame(drift_result["categorical_drift"])

    if num_df.empty and cat_df.empty:
        return

    n_plots = (1 if not num_df.empty else 0) + (1 if not cat_df.empty else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    idx = 0
    # PSI bar chart
    if not num_df.empty:
        ax = axes[idx]; idx += 1
        colors = ["#e74c3c" if d else "#2ecc71"
                  for d in num_df["drift"]]
        ax.barh(num_df["feature"], num_df["psi"],
                color=colors, edgecolor="white")
        ax.axvline(PSI_THRESHOLD, color="navy", linestyle="--",
                   linewidth=1.5, label=f"Threshold={PSI_THRESHOLD}")
        ax.set_title("Numeric Feature Drift (PSI)", fontweight="bold")
        ax.set_xlabel("PSI Score")
        ax.legend()

    # Chi-sq p-values
    if not cat_df.empty:
        ax = axes[idx]
        colors = ["#e74c3c" if d else "#2ecc71"
                  for d in cat_df["drift"]]
        ax.barh(cat_df["feature"], -np.log10(cat_df["p_value"] + 1e-10),
                color=colors, edgecolor="white")
        ax.axvline(-np.log10(CHI2_P_THRESHOLD), color="navy",
                   linestyle="--", linewidth=1.5,
                   label=f"Threshold p={CHI2_P_THRESHOLD}")
        ax.set_title("Categorical Feature Drift (-log10 p-value)", fontweight="bold")
        ax.set_xlabel("-log10(p-value)  [higher = more drift]")
        ax.legend()

    plt.suptitle("Feature Drift Summary", fontweight="bold", y=1.02)
    plt.tight_layout()
    fpath = PLOT_DIR / "drift_summary.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Drift plot saved: %s", fpath)


# =============================================================================
# 8. MODEL VERSION AUDIT LOG
# =============================================================================
def write_model_audit_log():
    schema_path = MODELS_DIR / "feature_schema.json"
    if not schema_path.exists():
        log.warning("feature_schema.json not found.")
        return {}

    with open(schema_path) as f:
        schema = json.load(f)

    audit = {
        "audit_timestamp" : datetime.now(timezone.utc).isoformat(),
        "schema_version"  : schema.get("schema_version", "1.0"),
        "models": {
            "risk_model" : {
                "artifact"   : str(MODELS_DIR / "risk_model.pkl"),
                "exists"     : (MODELS_DIR / "risk_model.pkl").exists(),
                "size_mb"    : round((MODELS_DIR / "risk_model.pkl").stat().st_size
                                     / 1e6, 2)
                               if (MODELS_DIR / "risk_model.pkl").exists() else None,
            },
            "claim_model": {
                "artifact"   : str(MODELS_DIR / "claim_model.pkl"),
                "exists"     : (MODELS_DIR / "claim_model.pkl").exists(),
                "size_mb"    : round((MODELS_DIR / "claim_model.pkl").stat().st_size
                                     / 1e6, 2)
                               if (MODELS_DIR / "claim_model.pkl").exists() else None,
            },
        },
    }

    audit_path = PHASE6_DIR / "model_audit_log.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    log.info("Model audit log saved: %s", audit_path)
    return audit


# =============================================================================
# 9. DRIFT DETECTION REPORT (markdown)
# =============================================================================
def write_drift_report(
    validation_result: Dict,
    drift_result:      Dict,
    pred_drift:        Optional[Dict],
    audit:             Dict,
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Validation section ────────────────────────────────────────────────────
    if validation_result["pass"]:
        val_summary = "**PASSED** — no data quality issues detected."
        val_table   = "_No issues._"
    else:
        val_summary = (f"**{len(validation_result['issues'])} issue(s) found** "
                       f"({validation_result['high_count']} HIGH, "
                       f"{validation_result['medium_count']} MEDIUM)")
        rows = []
        for iss in validation_result["issues"]:
            rows.append(
                f"| {iss['check']} | {iss['column']} | "
                f"{iss.get('count','')} | {iss.get('pct','')}% | "
                f"{iss['severity']} |"
            )
        val_table = (
            "| Check | Column | Count | Pct | Severity |\n"
            "|---|---|---|---|---|\n" + "\n".join(rows)
        )

    # ── Numeric drift table ───────────────────────────────────────────────────
    num_rows = "\n".join(
        f"| {r['feature']} | {r['psi']} | "
        f"{'🔴 DRIFT' if r['drift'] else '✅ OK'} | {r['severity']} |"
        for r in drift_result["numeric_drift"]
    )
    num_table = ("| Feature | PSI | Status | Severity |\n"
                 "|---|---|---|---|\n" + num_rows) if num_rows else "_No numeric features._"

    # ── Categorical drift table ───────────────────────────────────────────────
    cat_rows = "\n".join(
        f"| {r['feature']} | {r['chi2_stat']} | {r['p_value']} | "
        f"{'🔴 DRIFT' if r['drift'] else '✅ OK'} | {r['severity']} |"
        for r in drift_result["categorical_drift"]
    )
    cat_table = ("| Feature | Chi2 | P-value | Status | Severity |\n"
                 "|---|---|---|---|---|\n" + cat_rows) if cat_rows else "_No categorical features._"

    # ── Prediction drift section ──────────────────────────────────────────────
    if pred_drift is None:
        pred_section = "_Prediction log not found or empty._"
    else:
        rd = pred_drift.get("risk_prediction_drift", {})
        cd = pred_drift.get("claim_prediction_drift", {})
        r_alert = "YES" if rd.get("drift_detected") else "NO"
        c_alert = "YES" if cd.get("drift_detected") else "NO"
        pred_section = f"""
| Metric | Value |
|---|---|
| Total predictions logged | {pred_drift.get('total_predictions', 0)} |
| Risk prediction drift | {r_alert} (max shift = {rd.get('max_shift', 'N/A')}) |
| Claim prediction drift | {c_alert} (max shift = {cd.get('max_shift', 'N/A')}) |
| Revenue alert rate | {pred_drift.get('revenue_alert_rate', 'N/A')} |
"""

    # ── Model audit section ───────────────────────────────────────────────────
    if audit and "models" in audit:
        risk_sz  = audit["models"]["risk_model"].get("size_mb",  "?")
        claim_sz = audit["models"]["claim_model"].get("size_mb", "?")
        audit_section = f"""
| Artifact | Exists | Size (MB) |
|---|---|---|
| risk_model.pkl | {audit['models']['risk_model']['exists']} | {risk_sz} |
| claim_model.pkl | {audit['models']['claim_model']['exists']} | {claim_sz} |
"""
    else:
        audit_section = "_Audit log unavailable._"

    overall = "DRIFT DETECTED" if drift_result["drift_detected"] else "NO DRIFT"
    overall_emoji = "ALERT" if drift_result["drift_detected"] else "OK"

    content = f"""# Drift Detection Report — Hospital Analytics
*Generated: {now}*

---

## Executive Summary

| Metric | Value |
|---|---|
| Overall drift status | **{overall_emoji}: {overall}** |
| Reference set size | {drift_result['reference_rows']:,} rows |
| Current set size | {drift_result['current_rows']:,} rows |
| Drifted features | {len(drift_result['drifted_features'])} |
| PSI threshold | {drift_result['psi_threshold']} |
| Chi-sq p threshold | {drift_result['chi2_threshold']} |

{'### Drifted Features: ' + ', '.join(f'`{f}`' for f in drift_result['drifted_features']) if drift_result['drifted_features'] else '### No features exceeded drift thresholds.'}

---

## 1. Data Validation — Current Dataset

**Result:** {val_summary}

{val_table}

---

## 2. Numeric Feature Drift (PSI)

> **PSI interpretation:**
> - < 0.10 → No significant change
> - 0.10–0.20 → Minor change, monitor closely
> - \> 0.20 → Significant drift — consider retraining

{num_table}

---

## 3. Categorical Feature Drift (Chi-square test)

> Low p-value (< {CHI2_P_THRESHOLD}) indicates the distribution has shifted
> significantly from the training reference.

{cat_table}

---

## 4. Prediction Drift

{pred_section}

---

## 5. Model Artifact Audit

{audit_section}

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
"""

    report_path = PHASE6_DIR / "drift_detection_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Drift detection report saved: %s", report_path)
    return report_path


# =============================================================================
# 10. GOVERNANCE DOCUMENT
# =============================================================================
def write_governance_doc():
    content = """\
# Governance & Compliance Document — Hospital Analytics Capstone
*Version: 1.0 | Date: """ + datetime.now().strftime("%Y-%m-%d") + """*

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
"""
    gov_path = PHASE6_DIR / "governance_compliance_doc.md"
    with open(gov_path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("Governance doc saved: %s", gov_path)
    return gov_path


# =============================================================================
# MAIN
# =============================================================================
def main(validate_only: bool = False):
    print("\n" + "=" * 68)
    print("  PHASE 6 — MONITORING & DRIFT DETECTION")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68 + "\n")

    # ── Load data ────────────────────────────────────────────────────────────
    log.info("Loading model_table.csv …")
    df = pd.read_csv(MODEL_CSV, parse_dates=["visit_date", "billing_date"])
    df_sorted = df.sort_values("visit_date").reset_index(drop=True)
    split     = int(len(df_sorted) * 0.80)
    ref_df    = df_sorted.iloc[:split]   # training data = reference
    cur_df    = df_sorted.iloc[split:]   # test data  = "current production"
    log.info("Reference: %d rows | Current: %d rows", len(ref_df), len(cur_df))

    # ── 1. Data validation ───────────────────────────────────────────────────
    val_result = validate_dataframe(cur_df, "current (test) dataset")

    print("\n  Data Validation Summary:")
    if val_result["pass"]:
        print("    PASSED — clean data")
    else:
        for iss in val_result["issues"]:
            print(f"    [{iss['severity']:6s}] {iss['check']:<20} "
                  f"col={iss['column']:<25} n={iss.get('count','?')}")

    if validate_only:
        print("\n  (--validate-only: stopping here)\n")
        return

    # ── 2. Drift analysis ────────────────────────────────────────────────────
    drift_result = run_drift_analysis(ref_df, cur_df)

    print("\n  Numeric drift (PSI):")
    for r in drift_result["numeric_drift"]:
        flag = "DRIFT" if r["drift"] else "ok   "
        print(f"    {flag}  {r['feature']:<30} PSI={r['psi']:.4f}")

    print("\n  Categorical drift (chi-sq):")
    for r in drift_result["categorical_drift"]:
        flag = "DRIFT" if r["drift"] else "ok   "
        print(f"    {flag}  {r['feature']:<30} p={r['p_value']:.4f}")

    # ── 3. Prediction drift ──────────────────────────────────────────────────
    pred_drift = analyse_prediction_drift(PRED_LOG)
    if pred_drift:
        print(f"\n  Prediction log: {pred_drift['total_predictions']} records")
        print(f"    Risk drift  : {pred_drift['risk_prediction_drift'].get('drift_detected')}")
        print(f"    Claim drift : {pred_drift['claim_prediction_drift'].get('drift_detected')}")

    # ── 4. Visualise drift ───────────────────────────────────────────────────
    plot_drift_summary(drift_result)

    # ── 5. Evidently HTML report ─────────────────────────────────────────────
    evidently_path = PHASE6_DIR / "evidently_drift_report.html"
    run_evidently_report(ref_df, cur_df, evidently_path)

    # ── 6. Model audit log ───────────────────────────────────────────────────
    audit = write_model_audit_log()

    # ── 7. Write drift markdown report ──────────────────────────────────────
    write_drift_report(val_result, drift_result, pred_drift, audit)

    # ── 8. Governance document ───────────────────────────────────────────────
    write_governance_doc()

    print("\n" + "=" * 68)
    print("  Phase 6 complete.")
    print(f"  drift_detection_report.md   : phase6/")
    print(f"  governance_compliance_doc.md: phase6/")
    print(f"  drift_summary.png           : outputs/model_plots/")
    if EVIDENTLY_AVAILABLE and evidently_path.exists():
        print(f"  evidently_drift_report.html : phase6/")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    main(validate_only=args.validate_only)
