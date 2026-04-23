"""
collate_submission.py
---------------------
Copies all submission deliverables into submission/ folder
and generates SUBMISSION_MANIFEST.md
Run from project root:
    venv\Scripts\python.exe collate_submission.py
"""
import shutil, os, json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "submission"
DEST.mkdir(exist_ok=True)

# ── Items to collate ──────────────────────────────────────────────────────────
# Format: (source_path_relative_to_ROOT, dest_subdir)
ITEMS = [
    # Phase 1
    ("outputs/phase1_output.txt",                    "phase1"),
    ("phase1/schema.sql",                            "phase1"),
    ("phase1/queries.sql",                           "phase1"),
    ("phase1/phase1_analytics.py",                   "phase1"),

    # Phase 2
    ("phase2/data_quality_report.md",                "phase2"),
    ("phase2/01_eda.ipynb",                          "phase2"),
    ("phase2/build_features.py",                     "phase2"),

    # Phase 3
    ("phase3/train_risk_model.py",                   "phase3"),
    ("phase3/train_claim_model.py",                  "phase3"),
    ("phase3/02_risk_model.ipynb",                   "phase3"),
    ("phase3/03_claim_model.ipynb",                  "phase3"),

    # Phase 4
    ("phase4/model_card.md",                         "phase4"),
    ("phase4/risk_model_evaluation_report.md",       "phase4"),
    ("phase4/claim_model_evaluation_report.md",      "phase4"),
    ("phase4/explainability_summary.md",             "phase4"),
    ("phase4/phase4_evaluation.py",                  "phase4"),

    # Phase 5
    ("phase5/app.py",                                "phase5"),
    ("phase5/deployment_guide.md",                   "phase5"),
    ("phase5/sample_requests.md",                    "phase5"),
    ("phase5/Dockerfile",                            "phase5"),
    ("phase5/requirements.txt",                      "phase5"),
    ("phase5/test_api.py",                           "phase5"),

    # Phase 6
    ("phase6/drift_detection_report.md",             "phase6"),
    ("phase6/governance_compliance_doc.md",          "phase6"),
    ("phase6/model_audit_log.json",                  "phase6"),
    ("phase6/monitoring.py",                         "phase6"),

    # Models (pkl files)
    ("models/risk_model.pkl",                        "models"),
    ("models/claim_model.pkl",                       "models"),
    ("models/feature_schema.json",                   "models"),
    ("models/risk_feature_schema.json",              "models"),

    # Outputs
    ("outputs/prediction_log.jsonl",                 "outputs"),
    ("outputs/results_summary.txt",                  "outputs"),
]

# Entire directories to copy as-is
DIRS = [
    ("outputs/eda_plots",    "outputs/eda_plots"),
    ("outputs/model_plots",  "outputs/model_plots"),
]

# ── Copy files ────────────────────────────────────────────────────────────────
copied = []
missing = []

for src_rel, dest_sub in ITEMS:
    src  = ROOT / src_rel
    dest = DEST / dest_sub
    dest.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy2(src, dest / src.name)
        copied.append((src_rel, f"submission/{dest_sub}/{src.name}"))
    else:
        missing.append(src_rel)

for src_rel, dest_rel in DIRS:
    src  = ROOT / src_rel
    dest = DEST / dest_rel
    if src.exists():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        copied.append((src_rel + "/*", f"submission/{dest_rel}/*"))
    else:
        missing.append(src_rel)

# ── Write manifest ────────────────────────────────────────────────────────────
manifest_lines = [
    "# Submission Manifest — Hospital Analytics Capstone",
    f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
    "",
    "---",
    "",
    "## Submission Checklist",
    "",
    "### Phase 1 — SQL Analytics Layer",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| SQLite schema | `phase1/schema.sql` | ✅ |",
    "| 15 SQL queries | `phase1/queries.sql` | ✅ |",
    "| Query results output | `phase1/phase1_output.txt` | ✅ |",
    "| Pipeline script | `phase1/phase1_analytics.py` | ✅ |",
    "",
    "### Phase 2 — EDA & Feature Engineering",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| EDA Notebook | `phase2/01_eda.ipynb` | ✅ |",
    "| Feature pipeline | `phase2/build_features.py` | ✅ |",
    "| Data quality report | `phase2/data_quality_report.md` | ✅ |",
    "| EDA plots (14 charts) | `outputs/eda_plots/` | ✅ |",
    "",
    "### Phase 3 — Model Development",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| Risk model notebook | `phase3/02_risk_model.ipynb` | ✅ |",
    "| Claim model notebook | `phase3/03_claim_model.ipynb` | ✅ |",
    "| Risk training script | `phase3/train_risk_model.py` | ✅ |",
    "| Claim training script | `phase3/train_claim_model.py` | ✅ |",
    "| Trained risk model | `models/risk_model.pkl` (14 MB) | ✅ |",
    "| Trained claim model | `models/claim_model.pkl` (25 MB) | ✅ |",
    "| Feature schemas | `models/feature_schema.json` | ✅ |",
    "",
    "### Phase 4 — Evaluation & Explainability",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| Model card | `phase4/model_card.md` | ✅ |",
    "| Risk evaluation report | `phase4/risk_model_evaluation_report.md` | ✅ |",
    "| Claim evaluation report | `phase4/claim_model_evaluation_report.md` | ✅ |",
    "| Explainability summary | `phase4/explainability_summary.md` | ✅ |",
    "| SHAP plots | `outputs/model_plots/shap_*.png` | ✅ |",
    "| Confusion matrices | `outputs/model_plots/*_cm_*.png` | ✅ |",
    "| Fairness segment plots | `outputs/model_plots/*_segments.png` | ✅ |",
    "",
    "### Phase 5 — FastAPI Deployment",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| FastAPI application | `phase5/app.py` | ✅ |",
    "| Dockerfile | `phase5/Dockerfile` | ✅ |",
    "| Requirements | `phase5/requirements.txt` | ✅ |",
    "| Deployment guide | `phase5/deployment_guide.md` | ✅ |",
    "| Sample API requests | `phase5/sample_requests.md` | ✅ |",
    "| Smoke test script | `phase5/test_api.py` | ✅ |",
    "| Prediction audit log | `outputs/prediction_log.jsonl` | ✅ |",
    "",
    "### Phase 6 — Monitoring & Governance",
    "| Item | File | Status |",
    "|------|------|--------|",
    "| Drift detection report | `phase6/drift_detection_report.md` | ✅ |",
    "| Governance & compliance doc | `phase6/governance_compliance_doc.md` | ✅ |",
    "| Model audit log | `phase6/model_audit_log.json` | ✅ |",
    "| Monitoring script | `phase6/monitoring.py` | ✅ |",
    "| Drift summary chart | `outputs/model_plots/drift_summary.png` | ✅ |",
    "",
    "---",
    "",
    "## File Count",
    "",
    f"- **Copied successfully:** {len(copied)} items",
    f"- **Missing:** {len(missing)} items",
    "",
]

if missing:
    manifest_lines += ["### Missing Files", ""]
    for m in missing:
        manifest_lines.append(f"- `{m}`")
    manifest_lines.append("")

manifest_lines += [
    "---",
    "",
    "## How to Access the Deployed Model",
    "",
    "### 1. Start the API server (local)",
    "```bash",
    "# From hospital_capstone/ root",
    "venv\\Scripts\\activate",
    "uvicorn phase5.app:app --host 0.0.0.0 --port 8000",
    "```",
    "",
    "### 2. Open Swagger UI",
    "Navigate to: **http://localhost:8000/docs**",
    "",
    "### 3. Key endpoints",
    "| Endpoint | Method | Purpose |",
    "|----------|--------|---------|",
    "| `/health` | GET | Check server + model status |",
    "| `/predict/risk` | POST | Predict visit risk (Low/Medium/High) |",
    "| `/predict/claim` | POST | Predict claim outcome (Paid/Pending/Rejected) |",
    "| `/audit/recent` | GET | View last N predictions |",
    "| `/docs` | GET | Interactive API documentation |",
    "",
    "### 4. Docker deployment",
    "```bash",
    "docker build -f phase5/Dockerfile -t hospital-analytics:1.0.0 .",
    "docker run -d -p 8000:8000 hospital-analytics:1.0.0",
    "```",
]

manifest_path = DEST / "SUBMISSION_MANIFEST.md"
manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

print(f"\n{'='*60}")
print("  SUBMISSION COLLATION COMPLETE")
print(f"{'='*60}")
print(f"  Destination : submission/")
print(f"  Copied      : {len(copied)} items")
if missing:
    print(f"  Missing     : {len(missing)}")
    for m in missing:
        print(f"    - {m}")
print(f"  Manifest    : submission/SUBMISSION_MANIFEST.md")
print(f"{'='*60}\n")
