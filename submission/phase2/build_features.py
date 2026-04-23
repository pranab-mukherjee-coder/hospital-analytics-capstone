"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 2: EDA & FEATURE ENGINEERING PIPELINE
=============================================================================
Purpose  : Load the master joined dataframe from hospital.db, perform data
           quality analysis, impute nulls, cap outliers, engineer features,
           and produce model_table.csv ready for Phase 3 modelling.

Outputs
  phase2/model_table.csv          — fully-featured, cleaned master table
  phase2/data_quality_report.md   — markdown report (auto-generated)
  outputs/eda_plots/              — PNG charts for EDA section
=============================================================================
"""

import os
import sys
import io
import sqlite3
import logging
import json
import warnings
from datetime import datetime

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH     = os.path.join(BASE_DIR, "phase1", "hospital.db")
PHASE2_DIR  = os.path.join(BASE_DIR, "phase2")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
PLOT_DIR    = os.path.join(OUTPUT_DIR, "eda_plots")
MODEL_TABLE = os.path.join(PHASE2_DIR, "model_table.csv")
DQ_REPORT   = os.path.join(PHASE2_DIR, "data_quality_report.md")

os.makedirs(PLOT_DIR, exist_ok=True)

# ── Plot style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = sns.color_palette("muted", 8)


# =============================================================================
# STEP 1 — LOAD MASTER DATAFRAME FROM SQLite
# =============================================================================
def load_master(db_path: str) -> pd.DataFrame:
    """
    Join patients → visits → billing into a single master dataframe.
    LEFT JOINs preserve all visit rows even if billing is missing.
    """
    log.info("Connecting to %s", db_path)
    conn = sqlite3.connect(db_path)

    sql = """
        SELECT
            -- Patient demographics
            p.patient_id,
            p.age,
            p.gender,
            p.city,
            p.insurance_provider,
            p.chronic_flag,
            p.registration_date,

            -- Visit features
            v.visit_id,
            v.visit_date,
            v.department,
            v.visit_type,
            v.length_of_stay_hours,
            v.risk_score,
            v.doctor_id,

            -- Billing features
            b.bill_id,
            b.billed_amount,
            b.approved_amount,
            b.claim_status,
            b.payment_days,
            b.billing_date
        FROM  patients p
        JOIN  visits   v ON p.patient_id = v.patient_id
        LEFT  JOIN billing b ON v.visit_id = b.visit_id
        ORDER BY v.visit_date;
    """
    df = pd.read_sql_query(sql, conn)
    conn.close()

    # ── Parse date columns ───────────────────────────────────────────────────
    for col in ("registration_date", "visit_date", "billing_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")

    log.info("Master dataframe loaded: %s rows × %s columns", *df.shape)
    return df


# =============================================================================
# STEP 2 — DATA QUALITY ANALYSIS (before imputation)
# =============================================================================
def analyse_quality(df: pd.DataFrame) -> dict:
    """
    Produce a structured quality report: null counts, dtypes, value ranges.
    Returns a dict used later to write data_quality_report.md.
    """
    log.info("Analysing data quality …")

    report = {}

    # ── Shape ────────────────────────────────────────────────────────────────
    report["shape"] = {"rows": df.shape[0], "cols": df.shape[1]}

    # ── Null summary ─────────────────────────────────────────────────────────
    null_counts = df.isnull().sum()
    null_pct    = (null_counts / len(df) * 100).round(2)
    null_df     = pd.DataFrame({
        "null_count": null_counts,
        "null_pct"  : null_pct,
    }).query("null_count > 0").sort_values("null_count", ascending=False)
    report["nulls"] = null_df

    # ── Numeric descriptive stats ────────────────────────────────────────────
    numeric_cols = ["age", "length_of_stay_hours", "billed_amount",
                    "approved_amount", "payment_days"]
    report["desc"] = df[numeric_cols].describe().round(2)

    # ── Categorical value counts ─────────────────────────────────────────────
    cat_cols = ["gender", "city", "insurance_provider",
                "department", "visit_type", "risk_score", "claim_status"]
    report["cats"] = {c: df[c].value_counts().to_dict() for c in cat_cols}

    # ── Duplicate rows ───────────────────────────────────────────────────────
    report["duplicates"] = df.duplicated(subset=["visit_id"]).sum()

    # Print summary
    print("\n" + "═" * 60)
    print("  DATA QUALITY SNAPSHOT (pre-imputation)")
    print("═" * 60)
    print(f"  Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Duplicate rows : {report['duplicates']}")
    print("\n  Null counts:")
    print(null_df.to_string())
    print("\n  Numeric stats:")
    print(report["desc"].to_string())

    return report


# =============================================================================
# STEP 3 — IMPUTATION (patient-level median — advanced strategy)
# =============================================================================
def impute_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy: fill each null with the median of the same patient_id group.
    If a patient has no non-null value (edge case), fall back to global median.

    Columns imputed:
      - approved_amount   (1,318 nulls)
      - payment_days      (  790 nulls)
    """
    log.info("Imputing nulls …")
    df = df.copy()

    for col in ("approved_amount", "payment_days"):
        before = df[col].isnull().sum()

        # Patient-level median
        patient_medians = (
            df.groupby("patient_id")[col]
              .transform("median")
        )
        df[col] = df[col].fillna(patient_medians)

        # Global median fallback for patients with ALL nulls
        global_med = df[col].median()
        df[col]    = df[col].fillna(global_med)

        after = df[col].isnull().sum()
        log.info("  %-20s  nulls before=%d  after=%d", col, before, after)

    return df


# =============================================================================
# STEP 4 — DISTRIBUTION ANALYSIS & BAR CHARTS
# =============================================================================
def plot_distributions(df: pd.DataFrame):
    """
    Bar charts for: department, visit_type, insurance_provider, city.
    Saved to outputs/eda_plots/.
    """
    log.info("Plotting distributions …")

    cat_plots = {
        "department"        : "Visit Volume by Department",
        "visit_type"        : "Visit Volume by Visit Type",
        "insurance_provider": "Visit Volume by Insurance Provider",
        "city"              : "Visit Volume by City",
        "risk_score"        : "Visit Volume by Risk Score",
        "claim_status"      : "Billing Records by Claim Status",
    }

    for col, title in cat_plots.items():
        counts = df[col].value_counts().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(counts.index, counts.values,
                      color=COLORS[:len(counts)], edgecolor="white", linewidth=0.8)
        # Value labels on bars
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + counts.values.max() * 0.01,
                    f"{int(bar.get_height()):,}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontweight="bold", pad=12)
        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("Count")
        plt.tight_layout()
        fpath = os.path.join(PLOT_DIR, f"dist_{col}.png")
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        plt.close()
        log.info("  Saved %s", fpath)


# =============================================================================
# STEP 5 — OUTLIER DETECTION & CAPPING (IQR method)
# =============================================================================
def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect outliers using the 1.5 × IQR rule.
    Cap values at lower / upper fence (Winsorisation) rather than dropping.

    Columns treated: billed_amount, payment_days, length_of_stay_hours
    """
    log.info("Detecting and capping outliers (IQR method) …")
    df = df.copy()

    outlier_cols = ["billed_amount", "payment_days", "length_of_stay_hours"]
    outlier_summary = []

    fig, axes = plt.subplots(1, len(outlier_cols), figsize=(15, 5))

    for i, col in enumerate(outlier_cols):
        q1  = df[col].quantile(0.25)
        q3  = df[col].quantile(0.75)
        iqr = q3 - q1
        lo  = q1 - 1.5 * iqr
        hi  = q3 + 1.5 * iqr

        n_outliers = ((df[col] < lo) | (df[col] > hi)).sum()

        # Cap (Winsorise)
        df[col] = df[col].clip(lower=lo, upper=hi)

        outlier_summary.append({
            "column"   : col,
            "Q1"       : round(q1, 2),
            "Q3"       : round(q3, 2),
            "IQR"      : round(iqr, 2),
            "lower_fence": round(lo, 2),
            "upper_fence": round(hi, 2),
            "outliers_capped": int(n_outliers),
        })
        log.info("  %-25s  Q1=%.1f  Q3=%.1f  capped=%d",
                 col, q1, q3, n_outliers)

        # Boxplot after capping
        axes[i].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                        boxprops=dict(facecolor=COLORS[i], alpha=0.7))
        axes[i].set_title(f"{col}\n(after capping)", fontweight="bold", fontsize=10)
        axes[i].set_xlabel("")

    plt.suptitle("Boxplots After IQR Outlier Capping", fontweight="bold", y=1.02)
    plt.tight_layout()
    fpath = os.path.join(PLOT_DIR, "outlier_boxplots.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Boxplot saved: %s", fpath)

    # Print table
    print("\n" + "─" * 70)
    print("  OUTLIER SUMMARY (IQR capping applied)")
    print("─" * 70)
    print(pd.DataFrame(outlier_summary).to_string(index=False))

    return df, outlier_summary


# =============================================================================
# STEP 6 — FEATURE ENGINEERING
# =============================================================================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all engineered features required for Phase 3 models.

    Feature list
    ────────────
    visit_frequency           — how many times this patient visited overall
    avg_los_per_patient       — patient's mean length_of_stay_hours
    provider_rejection_rate   — % rejected claims for this insurance_provider
    days_since_registration   — visit_date minus registration_date (days)
    visit_month               — calendar month of visit_date (1–12)
    visit_quarter             — calendar quarter of visit_date (1–4)
    billed_to_approved_ratio  — billed_amount / approved_amount (billing efficiency)
    is_chronic                — alias for chronic_flag (for readability)
    risk_score_encoded        — ordinal: Low=0, Medium=1, High=2
    """
    log.info("Engineering features …")
    df = df.copy()

    # ── Visit frequency per patient ──────────────────────────────────────────
    visit_freq = df.groupby("patient_id")["visit_id"].transform("count")
    df["visit_frequency"] = visit_freq

    # ── Average LOS per patient ──────────────────────────────────────────────
    df["avg_los_per_patient"] = (
        df.groupby("patient_id")["length_of_stay_hours"]
          .transform("mean")
          .round(3)
    )

    # ── Provider rejection rate ──────────────────────────────────────────────
    # Based on the FULL billing dataset — not per-patient (stable rate)
    rejection_map = (
        df.groupby("insurance_provider")["claim_status"]
          .apply(lambda s: (s == "Rejected").mean())
          .round(4)
    )
    df["provider_rejection_rate"] = df["insurance_provider"].map(rejection_map)

    # ── Days since registration ──────────────────────────────────────────────
    df["days_since_registration"] = (
        (df["visit_date"] - df["registration_date"])
        .dt.days
        .clip(lower=0)        # safety: no negative registration gaps
    )

    # ── Time-based features from visit_date ──────────────────────────────────
    df["visit_month"]   = df["visit_date"].dt.month
    df["visit_quarter"] = df["visit_date"].dt.quarter

    # ── Billing efficiency ratio ─────────────────────────────────────────────
    # Protect against division by zero (approved_amount already imputed)
    df["billed_to_approved_ratio"] = (
        df["billed_amount"] / df["approved_amount"].replace(0, np.nan)
    ).round(4)
    # Cap extreme ratios at 99th percentile
    cap_val = df["billed_to_approved_ratio"].quantile(0.99)
    df["billed_to_approved_ratio"] = df["billed_to_approved_ratio"].clip(upper=cap_val)

    # ── Readability / modelling helpers ─────────────────────────────────────
    df["is_chronic"] = df["chronic_flag"].astype(int)

    risk_order = {"Low": 0, "Medium": 1, "High": 2}
    df["risk_score_encoded"] = df["risk_score"].map(risk_order)

    # ── Log-transformed billing (handles skew for linear models) ─────────────
    df["log_billed_amount"]   = np.log1p(df["billed_amount"])
    df["log_approved_amount"] = np.log1p(df["approved_amount"])

    engineered = [
        "visit_frequency", "avg_los_per_patient", "provider_rejection_rate",
        "days_since_registration", "visit_month", "visit_quarter",
        "billed_to_approved_ratio", "is_chronic", "risk_score_encoded",
        "log_billed_amount", "log_approved_amount",
    ]
    log.info("  Engineered %d new features: %s", len(engineered), engineered)

    # ── Feature correlation heatmap (numeric columns) ────────────────────────
    num_cols = [
        "age", "length_of_stay_hours", "billed_amount", "approved_amount",
        "payment_days", "visit_frequency", "avg_los_per_patient",
        "provider_rejection_rate", "days_since_registration",
        "billed_to_approved_ratio",
    ]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, linewidths=0.5,
        ax=ax, annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Matrix (numeric features)", fontweight="bold", pad=14)
    plt.tight_layout()
    fpath = os.path.join(PLOT_DIR, "feature_correlation.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Correlation heatmap saved: %s", fpath)

    return df


# =============================================================================
# STEP 7 — ADDITIONAL EDA PLOTS
# =============================================================================
def plot_eda_deep(df: pd.DataFrame):
    """Extended EDA: billed_amount by department, risk by visit_type, etc."""
    log.info("Generating extended EDA plots …")

    # ── Billed amount distribution by department ─────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    df.boxplot(column="billed_amount", by="department", ax=ax,
               patch_artist=True, notch=False)
    ax.set_title("Billed Amount Distribution by Department", fontweight="bold")
    plt.suptitle("")
    ax.set_xlabel("Department")
    ax.set_ylabel("Billed Amount (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "billed_by_dept.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Risk score breakdown by visit_type ───────────────────────────────────
    risk_vt = (
        df.groupby(["visit_type", "risk_score"])
          .size()
          .unstack(fill_value=0)
    )
    # Reorder columns if they exist
    cols_order = [c for c in ["Low", "Medium", "High"] if c in risk_vt.columns]
    risk_vt    = risk_vt[cols_order]
    risk_vt.plot(kind="bar", figsize=(8, 5), colormap="RdYlGn_r", edgecolor="white")
    plt.title("Risk Score Distribution by Visit Type", fontweight="bold")
    plt.xlabel("Visit Type")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.legend(title="Risk Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "risk_by_visit_type.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Claim status by insurance provider ──────────────────────────────────
    claim_ip = (
        df.groupby(["insurance_provider", "claim_status"])
          .size()
          .unstack(fill_value=0)
    )
    cols_order = [c for c in ["Paid", "Pending", "Rejected"] if c in claim_ip.columns]
    claim_ip   = claim_ip[cols_order]
    claim_ip.plot(kind="bar", figsize=(10, 5), colormap="Set2", edgecolor="white")
    plt.title("Claim Status by Insurance Provider", fontweight="bold")
    plt.xlabel("Insurance Provider")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.legend(title="Claim Status")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "claim_by_provider.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Payment days distribution ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["payment_days"].dropna(), bins=40,
            color=COLORS[2], edgecolor="white", alpha=0.85)
    ax.set_title("Payment Days Distribution (after imputation)", fontweight="bold")
    ax.set_xlabel("Payment Days")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "payment_days_hist.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Visit volume over time (monthly) ─────────────────────────────────────
    monthly = (
        df.set_index("visit_date")
          .resample("ME")["visit_id"]
          .count()
          .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly["visit_date"], monthly["visit_id"],
            marker="o", linewidth=2, color=COLORS[0])
    ax.fill_between(monthly["visit_date"], monthly["visit_id"],
                    alpha=0.15, color=COLORS[0])
    ax.set_title("Monthly Visit Volume", fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Visits")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "monthly_visits.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Age distribution by risk score ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    for rs, grp in df.groupby("risk_score"):
        ax.hist(grp["age"], bins=25, alpha=0.55, label=rs)
    ax.set_title("Age Distribution by Risk Score", fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Frequency")
    ax.legend(title="Risk Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "age_by_risk.png"), dpi=150, bbox_inches="tight")
    plt.close()

    log.info("  Extended EDA plots saved to %s", PLOT_DIR)


# =============================================================================
# STEP 8 — SAVE model_table.csv
# =============================================================================
def save_model_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and order all columns needed for Phase 3 models.
    Saves to phase2/model_table.csv.
    """
    # Columns to include (raw + engineered; dates as string for portability)
    keep_cols = [
        # IDs / keys
        "patient_id", "visit_id", "bill_id",

        # Patient features (Model A)
        "age", "gender", "city", "insurance_provider",
        "chronic_flag", "is_chronic", "registration_date",
        "days_since_registration",

        # Visit features (Model A + B)
        "visit_date", "department", "visit_type",
        "length_of_stay_hours", "avg_los_per_patient",
        "risk_score", "risk_score_encoded",
        "doctor_id", "visit_frequency",
        "visit_month", "visit_quarter",

        # Billing features (Model B only — exclude from Model A to avoid leakage)
        "billed_amount", "approved_amount",
        "log_billed_amount", "log_approved_amount",
        "billed_to_approved_ratio",
        "claim_status", "payment_days", "billing_date",

        # Engineered
        "provider_rejection_rate",
    ]

    # Keep only cols that actually exist
    keep_cols = [c for c in keep_cols if c in df.columns]
    model_df  = df[keep_cols].copy()

    # Convert date columns to ISO string for CSV portability
    for col in ("registration_date", "visit_date", "billing_date"):
        if col in model_df.columns:
            model_df[col] = model_df[col].dt.strftime("%Y-%m-%d")

    # When approved_amount = 0, billed_to_approved_ratio is undefined (Inf).
    # Fill with 0.0 — signals "nothing approved" for models; avoids NaN in CSV.
    if "billed_to_approved_ratio" in model_df.columns:
        model_df["billed_to_approved_ratio"] = (
            model_df["billed_to_approved_ratio"].fillna(0.0)
        )

    model_df.to_csv(MODEL_TABLE, index=False)
    log.info("model_table.csv saved: %s rows × %s cols → %s",
             *model_df.shape, MODEL_TABLE)

    return model_df


# =============================================================================
# STEP 9 — WRITE data_quality_report.md
# =============================================================================
def write_quality_report(report: dict, outlier_summary: list,
                         df_after: pd.DataFrame, model_df: pd.DataFrame):
    """Generate a markdown data quality report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    null_md = report["nulls"].to_markdown()
    desc_md = report["desc"].to_markdown()

    # Cat value counts table
    cat_sections = ""
    for col, counts in report["cats"].items():
        rows = "\n".join(f"| {k} | {v:,} |" for k, v in counts.items())
        cat_sections += f"\n#### {col}\n| Value | Count |\n|---|---|\n{rows}\n"

    # Outlier table
    out_df  = pd.DataFrame(outlier_summary)
    out_md  = out_df.to_markdown(index=False)

    # Engineered features
    eng_cols = [c for c in model_df.columns
                if c in ("visit_frequency", "avg_los_per_patient",
                         "provider_rejection_rate", "days_since_registration",
                         "visit_month", "visit_quarter", "billed_to_approved_ratio",
                         "is_chronic", "risk_score_encoded",
                         "log_billed_amount", "log_approved_amount")]
    eng_rows = "\n".join(f"| `{c}` | {model_df[c].dtype} | {model_df[c].isnull().sum()} |"
                         for c in eng_cols)

    content = f"""# Data Quality Report — Phase 2 EDA
*Generated: {now}*

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Source | hospital.db (SQLite) |
| Rows (master join) | {report['shape']['rows']:,} |
| Columns | {report['shape']['cols']} |
| Duplicate visit rows | {report['duplicates']} |

---

## 2. Null Value Analysis (pre-imputation)

{null_md}

### Imputation Strategy
- **Column:** `approved_amount` — 1,318 nulls (5.27%)
- **Column:** `payment_days` — 790 nulls (3.16%)
- **Method:** Patient-level median (`groupby patient_id → transform('median')`)
- **Fallback:** Global median for patients whose entire history is null
- **Rationale:** Patient-level medians capture individual billing behaviour better
  than a global mean, reducing imputation bias without introducing leakage.

---

## 3. Descriptive Statistics (numeric columns)

{desc_md}

---

## 4. Categorical Value Distributions
{cat_sections}

---

## 5. Outlier Detection & Capping (IQR method)

### Method
- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR
- Values beyond fences are **clipped** (Winsorised) — not removed

{out_md}

---

## 6. Engineered Features

| Feature | dtype | Nulls after engineering |
|---|---|---|
{eng_rows}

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
| Rows | {model_df.shape[0]:,} |
| Columns | {model_df.shape[1]} |
| Nulls remaining | {model_df.isnull().sum().sum()} |
| Ready for Phase 3 | YES |

---
*End of Data Quality Report*
"""

    with open(DQ_REPORT, "w", encoding="utf-8") as f:
        f.write(content)
    log.info("data_quality_report.md saved: %s", DQ_REPORT)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "=" * 68)
    print("  PHASE 2 — EDA & FEATURE ENGINEERING PIPELINE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68 + "\n")

    # 1. Load master dataframe
    df = load_master(DB_PATH)

    # 2. Data quality analysis (pre-imputation snapshot)
    quality_report = analyse_quality(df)

    # 3. Impute nulls
    df = impute_nulls(df)

    # 4. Distribution plots
    plot_distributions(df)

    # 5. Outlier detection + capping
    df, outlier_summary = cap_outliers(df)

    # 6. Feature engineering
    df = engineer_features(df)

    # 7. Extended EDA plots
    plot_eda_deep(df)

    # 8. Save model_table.csv
    model_df = save_model_table(df)

    # 9. Write data quality report
    write_quality_report(quality_report, outlier_summary, df, model_df)

    print("\n" + "=" * 68)
    print("  Phase 2 pipeline complete.")
    print(f"  model_table.csv  : {MODEL_TABLE}")
    print(f"  DQ report        : {DQ_REPORT}")
    print(f"  EDA plots        : {PLOT_DIR}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
