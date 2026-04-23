"""
Creates 01_eda.ipynb programmatically using nbformat.
Run AFTER build_features.py has generated model_table.csv.
"""
import nbformat as nbf
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE2_DIR = os.path.join(BASE_DIR, "phase2")
NB_PATH    = os.path.join(PHASE2_DIR, "01_eda.ipynb")

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language"    : "python",
    "name"        : "python3",
}

cells = []

def md(src):
    return nbf.v4.new_markdown_cell(src)

def code(src):
    return nbf.v4.new_code_cell(src)


# ─── Title ───────────────────────────────────────────────────────────────────
cells.append(md("""# Phase 2 — Exploratory Data Analysis & Feature Engineering
**Hospital Analytics Capstone Project**

This notebook covers:
1. Loading the master joined dataframe from `hospital.db`
2. Data quality analysis (nulls, dtypes, distributions)
3. Imputation using patient-level medians
4. Outlier detection & capping (IQR method)
5. Feature engineering
6. Saving `model_table.csv` for Phase 3
"""))

# ─── Imports ──────────────────────────────────────────────────────────────────
cells.append(md("## 1. Imports & Configuration"))
cells.append(code("""\
import os, sys, sqlite3, warnings
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

# Paths
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(".")))
# When running from phase2/, adjust path:
BASE_DIR   = os.path.abspath(os.path.join(os.getcwd(), ".."))
DB_PATH    = os.path.join(BASE_DIR, "phase1", "hospital.db")
PHASE2_DIR = os.path.join(BASE_DIR, "phase2")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR   = os.path.join(OUTPUT_DIR, "eda_plots")

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
print("Paths configured.")
print(f"  DB      : {DB_PATH}")
print(f"  Plots   : {PLOT_DIR}")
"""))

# ─── Load data ────────────────────────────────────────────────────────────────
cells.append(md("## 2. Load Master Dataframe from SQLite"))
cells.append(code("""\
conn = sqlite3.connect(DB_PATH)

sql = '''
    SELECT
        p.patient_id, p.age, p.gender, p.city,
        p.insurance_provider, p.chronic_flag, p.registration_date,
        v.visit_id, v.visit_date, v.department, v.visit_type,
        v.length_of_stay_hours, v.risk_score, v.doctor_id,
        b.bill_id, b.billed_amount, b.approved_amount,
        b.claim_status, b.payment_days, b.billing_date
    FROM  patients p
    JOIN  visits   v ON p.patient_id = v.patient_id
    LEFT  JOIN billing b ON v.visit_id = b.visit_id
    ORDER BY v.visit_date
'''
df = pd.read_sql_query(sql, conn)
conn.close()

# Parse dates
for col in ("registration_date", "visit_date", "billing_date"):
    df[col] = pd.to_datetime(df[col], errors="coerce")

print(f"Shape: {df.shape}")
df.head()
"""))

# ─── Schema ───────────────────────────────────────────────────────────────────
cells.append(md("### 2.1 Schema & Dtypes"))
cells.append(code("""\
df.dtypes.to_frame("dtype")
"""))

# ─── Null analysis ────────────────────────────────────────────────────────────
cells.append(md("## 3. Null Value Analysis"))
cells.append(code("""\
null_summary = pd.DataFrame({
    "null_count": df.isnull().sum(),
    "null_pct"  : (df.isnull().sum() / len(df) * 100).round(2),
}).query("null_count > 0").sort_values("null_count", ascending=False)

print("Columns with nulls:")
null_summary
"""))

cells.append(code("""\
# Visualise null counts
fig, ax = plt.subplots(figsize=(7, 3))
null_summary["null_count"].plot(kind="barh", ax=ax, color=["#e07b54","#5b9bd5"])
for i, (idx, row) in enumerate(null_summary.iterrows()):
    ax.text(row["null_count"] + 5, i, f'{row["null_pct"]}%', va="center", fontsize=10)
ax.set_title("Null Counts per Column", fontweight="bold")
ax.set_xlabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nulls_bar.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

# ─── Descriptive stats ────────────────────────────────────────────────────────
cells.append(md("## 4. Descriptive Statistics"))
cells.append(code("""\
num_cols = ["age","length_of_stay_hours","billed_amount","approved_amount","payment_days"]
df[num_cols].describe().round(2)
"""))

# ─── Distributions ───────────────────────────────────────────────────────────
cells.append(md("## 5. Distribution Analysis"))
cells.append(code("""\
cat_cols = ["department","visit_type","insurance_provider","city","risk_score","claim_status"]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    counts = df[col].value_counts()
    axes[i].bar(counts.index, counts.values,
                color=sns.color_palette("muted", len(counts)))
    axes[i].set_title(col.replace("_"," ").title(), fontweight="bold")
    axes[i].set_ylabel("Count")
    axes[i].tick_params(axis="x", rotation=20)

plt.suptitle("Categorical Feature Distributions", fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "categorical_distributions.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

# ─── Imputation ──────────────────────────────────────────────────────────────
cells.append(md("""\
## 6. Null Imputation — Patient-Level Median Strategy

For `approved_amount` (5.27% null) and `payment_days` (3.16% null):
- **Strategy:** fill with the **median of the same `patient_id`** group
- **Fallback:** global median if the patient has no non-null values
- **Why:** captures per-patient billing behaviour; avoids global mean bias
"""))
cells.append(code("""\
df_imp = df.copy()

for col in ("approved_amount", "payment_days"):
    before = df_imp[col].isnull().sum()
    patient_med = df_imp.groupby("patient_id")[col].transform("median")
    df_imp[col] = df_imp[col].fillna(patient_med)
    df_imp[col] = df_imp[col].fillna(df_imp[col].median())   # global fallback
    after = df_imp[col].isnull().sum()
    print(f"{col:25s}  nulls: {before:,} → {after}")

print("\\nImputation complete.")
"""))

# ─── Outlier detection ────────────────────────────────────────────────────────
cells.append(md("## 7. Outlier Detection & Capping (IQR)"))
cells.append(code("""\
def iqr_cap(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    n_out = ((series < lo) | (series > hi)).sum()
    return series.clip(lo, hi), lo, hi, n_out

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
outlier_cols = ["billed_amount", "payment_days", "length_of_stay_hours"]

for i, col in enumerate(outlier_cols):
    df_imp[col], lo, hi, n = iqr_cap(df_imp[col])
    axes[i].boxplot(df_imp[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor="#5b9bd5", alpha=0.7))
    axes[i].set_title(f"{col}\\n(capped {n:,} outliers)", fontweight="bold", fontsize=10)
    print(f"{col:30s}  fence=[{lo:.1f}, {hi:.1f}]  capped={n:,}")

plt.suptitle("Boxplots After IQR Capping", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "boxplots_after_cap.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

# ─── Feature engineering ────────────────────────────────────────────────────
cells.append(md("## 8. Feature Engineering"))
cells.append(code("""\
df_feat = df_imp.copy()

# Visit frequency per patient
df_feat["visit_frequency"] = df_feat.groupby("patient_id")["visit_id"].transform("count")

# Average LOS per patient
df_feat["avg_los_per_patient"] = (
    df_feat.groupby("patient_id")["length_of_stay_hours"].transform("mean").round(3)
)

# Provider rejection rate
rej_map = (df_feat.groupby("insurance_provider")["claim_status"]
                  .apply(lambda s: (s=="Rejected").mean()).round(4))
df_feat["provider_rejection_rate"] = df_feat["insurance_provider"].map(rej_map)

# Days since registration
df_feat["days_since_registration"] = (
    (df_feat["visit_date"] - df_feat["registration_date"]).dt.days.clip(lower=0)
)

# Time features
df_feat["visit_month"]   = df_feat["visit_date"].dt.month
df_feat["visit_quarter"] = df_feat["visit_date"].dt.quarter

# Billing efficiency
df_feat["billed_to_approved_ratio"] = (
    df_feat["billed_amount"] / df_feat["approved_amount"].replace(0, np.nan)
).round(4).clip(upper=df_feat["billed_amount"].quantile(0.99))

# Helpers
df_feat["is_chronic"]         = df_feat["chronic_flag"].astype(int)
df_feat["risk_score_encoded"] = df_feat["risk_score"].map({"Low":0,"Medium":1,"High":2})
df_feat["log_billed_amount"]  = np.log1p(df_feat["billed_amount"])
df_feat["log_approved_amount"]= np.log1p(df_feat["approved_amount"])

new_feats = ["visit_frequency","avg_los_per_patient","provider_rejection_rate",
             "days_since_registration","visit_month","visit_quarter",
             "billed_to_approved_ratio","is_chronic","risk_score_encoded",
             "log_billed_amount","log_approved_amount"]

print(f"Engineered {len(new_feats)} new features:")
df_feat[new_feats].describe().round(3)
"""))

# ─── Correlation heatmap ─────────────────────────────────────────────────────
cells.append(md("### 8.1 Feature Correlation Matrix"))
cells.append(code("""\
num_feats = ["age","length_of_stay_hours","billed_amount","approved_amount",
             "payment_days","visit_frequency","avg_los_per_patient",
             "provider_rejection_rate","days_since_registration","billed_to_approved_ratio"]

corr = df_feat[num_feats].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, annot_kws={"size":8})
ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

# ─── Extended EDA ────────────────────────────────────────────────────────────
cells.append(md("## 9. Extended EDA"))
cells.append(code("""\
# Risk score by department (heatmap)
risk_dept = (df_feat.groupby(["department","risk_score"]).size()
                    .unstack(fill_value=0))
risk_dept_pct = risk_dept.div(risk_dept.sum(axis=1), axis=0).round(3) * 100

fig, ax = plt.subplots(figsize=(8,4))
sns.heatmap(risk_dept_pct, annot=True, fmt=".1f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "% of visits"})
ax.set_title("Risk Score % by Department", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "risk_dept_heatmap.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(code("""\
# Monthly visit trends
monthly = df_feat.set_index("visit_date").resample("ME")["visit_id"].count().reset_index()
fig, ax = plt.subplots(figsize=(12,4))
ax.plot(monthly["visit_date"], monthly["visit_id"], marker="o", linewidth=2)
ax.fill_between(monthly["visit_date"], monthly["visit_id"], alpha=0.15)
ax.set_title("Monthly Visit Volume", fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("Visits")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "monthly_visits.png"), dpi=150, bbox_inches="tight")
plt.show()
"""))

# ─── Save model_table ────────────────────────────────────────────────────────
cells.append(md("## 10. Save model_table.csv"))
cells.append(code("""\
keep_cols = [
    "patient_id","visit_id","bill_id",
    "age","gender","city","insurance_provider","chronic_flag","is_chronic",
    "registration_date","days_since_registration",
    "visit_date","department","visit_type","length_of_stay_hours",
    "avg_los_per_patient","risk_score","risk_score_encoded","doctor_id",
    "visit_frequency","visit_month","visit_quarter",
    "billed_amount","approved_amount","log_billed_amount","log_approved_amount",
    "billed_to_approved_ratio","claim_status","payment_days","billing_date",
    "provider_rejection_rate",
]
keep_cols = [c for c in keep_cols if c in df_feat.columns]
model_df  = df_feat[keep_cols].copy()

for col in ("registration_date","visit_date","billing_date"):
    if col in model_df.columns:
        model_df[col] = model_df[col].dt.strftime("%Y-%m-%d")

out_path = os.path.join(PHASE2_DIR, "model_table.csv")
model_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print(f"Shape: {model_df.shape}")
print(f"Nulls remaining: {model_df.isnull().sum().sum()}")
model_df.head()
"""))

cells.append(md("""\
---
## Summary

| Step | Result |
|---|---|
| Master rows | 25,000 |
| Nulls imputed | approved_amount (1,318) + payment_days (790) |
| Outliers capped | IQR on billed_amount, payment_days, length_of_stay_hours |
| Features engineered | 11 new columns |
| model_table.csv | 25,000 rows, ready for Phase 3 |

**Next:** Phase 3 — Model Development (`02_risk_model.ipynb`, `03_claim_model.ipynb`)
"""))

nb.cells = cells

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook created: {NB_PATH}")
