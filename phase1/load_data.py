"""
load_data.py — Phase 1: Hospital Analytics Database Loader
=============================================================
Builds an SQLite database from raw CSV files, applying schema from schema.sql,
then executes all queries from queries.sql and exports results to results_summary.txt.

Usage:
    python load_data.py

Outputs:
    hospital.db             — SQLite database
    results_summary.txt     — Human-readable query results
    results_summary.csv/    — Per-query CSVs for downstream use
"""

import sqlite3
import pandas as pd
import os
import sys
import logging
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = Path("/mnt/project")
DB_PATH     = BASE_DIR / "hospital.db"
RESULTS_DIR = BASE_DIR / "query_results"
SUMMARY_TXT = BASE_DIR / "results_summary.txt"

CSV_FILES = {
    "patients": DATA_DIR / "patients.csv",
    "visits":   DATA_DIR / "visits.csv",
    "billing":  DATA_DIR / "billing.csv",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── Schema DDL ────────────────────────────────────────────────────────────────
SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS visits;
DROP TABLE IF EXISTS patients;
DROP VIEW IF EXISTS v_full_visit;
DROP VIEW IF EXISTS v_dept_kpi_summary;
DROP VIEW IF EXISTS v_insurer_kpi_summary;

CREATE TABLE patients (
    patient_id          INTEGER     PRIMARY KEY,
    age                 INTEGER     NOT NULL,
    gender              TEXT        NOT NULL,
    city                TEXT        NOT NULL,
    insurance_provider  TEXT        NOT NULL,
    chronic_flag        INTEGER     NOT NULL DEFAULT 0,
    registration_date   TEXT        NOT NULL
);

CREATE TABLE visits (
    visit_id                INTEGER     PRIMARY KEY,
    patient_id              INTEGER     NOT NULL,
    visit_date              TEXT        NOT NULL,
    department              TEXT        NOT NULL,
    visit_type              TEXT        NOT NULL,
    length_of_stay_hours    REAL,
    risk_score              TEXT        NOT NULL,
    doctor_id               INTEGER     NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
);

CREATE TABLE billing (
    bill_id             INTEGER     PRIMARY KEY,
    visit_id            INTEGER     NOT NULL UNIQUE,
    billed_amount       REAL        NOT NULL,
    approved_amount     REAL,
    claim_status        TEXT        NOT NULL,
    payment_days        REAL,
    billing_date        TEXT        NOT NULL,
    FOREIGN KEY (visit_id) REFERENCES visits (visit_id)
);

CREATE INDEX IF NOT EXISTS idx_patients_city               ON patients (city);
CREATE INDEX IF NOT EXISTS idx_patients_insurance_provider ON patients (insurance_provider);
CREATE INDEX IF NOT EXISTS idx_patients_chronic_flag       ON patients (chronic_flag);
CREATE INDEX IF NOT EXISTS idx_patients_registration_date  ON patients (registration_date);

CREATE INDEX IF NOT EXISTS idx_visits_patient_id   ON visits (patient_id);
CREATE INDEX IF NOT EXISTS idx_visits_department   ON visits (department);
CREATE INDEX IF NOT EXISTS idx_visits_risk_score   ON visits (risk_score);
CREATE INDEX IF NOT EXISTS idx_visits_visit_date   ON visits (visit_date);
CREATE INDEX IF NOT EXISTS idx_visits_doctor_id    ON visits (doctor_id);
CREATE INDEX IF NOT EXISTS idx_visits_dept_risk    ON visits (department, risk_score);

CREATE INDEX IF NOT EXISTS idx_billing_visit_id      ON billing (visit_id);
CREATE INDEX IF NOT EXISTS idx_billing_claim_status  ON billing (claim_status);
CREATE INDEX IF NOT EXISTS idx_billing_billing_date  ON billing (billing_date);
CREATE INDEX IF NOT EXISTS idx_billing_status_amt    ON billing (claim_status, billed_amount);
"""


# ── Business Queries ───────────────────────────────────────────────────────────
QUERIES = {

    # ── Operational ──────────────────────────────────────────────────────────
    "A1_top_dept_visit_volume": """
        SELECT
            department,
            COUNT(*) AS total_visits,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM visits), 2) AS pct_of_total
        FROM visits
        GROUP BY department
        ORDER BY total_visits DESC
        LIMIT 10
    """,

    "A2_top_dept_avg_los": """
        SELECT
            department,
            ROUND(AVG(length_of_stay_hours), 2) AS avg_los_hours,
            ROUND(AVG(length_of_stay_hours) / 24.0, 2) AS avg_los_days,
            COUNT(*) AS visit_count
        FROM visits
        WHERE length_of_stay_hours IS NOT NULL
        GROUP BY department
        ORDER BY avg_los_hours DESC
        LIMIT 5
    """,

    "A3_high_risk_pct_by_dept": """
        SELECT
            department,
            COUNT(*) AS total_visits,
            SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END) AS high_risk_visits,
            ROUND(SUM(CASE WHEN risk_score='High' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS high_risk_pct
        FROM visits
        GROUP BY department
        ORDER BY high_risk_pct DESC
    """,

    "A4_avg_visits_per_patient_by_city": """
        SELECT
            p.city,
            COUNT(v.visit_id) AS total_visits,
            COUNT(DISTINCT v.patient_id) AS unique_patients,
            ROUND(COUNT(v.visit_id) * 1.0 / COUNT(DISTINCT v.patient_id), 2) AS avg_visits_per_patient
        FROM visits v
        JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY p.city
        ORDER BY avg_visits_per_patient DESC
    """,

    "A5_doctors_high_risk": """
        SELECT
            doctor_id,
            COUNT(*) AS high_risk_visits,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM visits WHERE risk_score='High'), 2) AS pct_of_all_high_risk
        FROM visits
        WHERE risk_score = 'High'
        GROUP BY doctor_id
        ORDER BY high_risk_visits DESC
        LIMIT 10
    """,

    # ── Financial ────────────────────────────────────────────────────────────
    "B1_top_insurer_billed": """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id) AS total_claims,
            ROUND(SUM(b.billed_amount), 2) AS total_billed,
            ROUND(AVG(b.billed_amount), 2) AS avg_billed_per_claim,
            ROUND(SUM(b.billed_amount) * 100.0 / (SELECT SUM(billed_amount) FROM billing), 2) AS pct_of_total_billed
        FROM billing b
        JOIN visits v  ON b.visit_id = v.visit_id
        JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY total_billed DESC
    """,

    "B2_insurer_rejection_rate": """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id) AS total_claims,
            SUM(CASE WHEN b.claim_status='Rejected' THEN 1 ELSE 0 END) AS rejected_claims,
            ROUND(SUM(CASE WHEN b.claim_status='Rejected' THEN 1 ELSE 0 END) * 100.0 / COUNT(b.bill_id), 2) AS rejection_rate_pct
        FROM billing b
        JOIN visits v  ON b.visit_id = v.visit_id
        JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY rejection_rate_pct DESC
        LIMIT 5
    """,

    "B3_avg_payment_delay_by_insurer": """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id) AS total_claims,
            SUM(CASE WHEN b.payment_days IS NULL THEN 1 ELSE 0 END) AS missing_payment_days,
            ROUND(AVG(b.payment_days), 2) AS avg_payment_days,
            ROUND(MIN(b.payment_days), 2) AS min_payment_days,
            ROUND(MAX(b.payment_days), 2) AS max_payment_days
        FROM billing b
        JOIN visits v  ON b.visit_id = v.visit_id
        JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY avg_payment_days DESC
    """,

    "B4_revenue_realization_by_dept": """
        SELECT
            v.department,
            ROUND(SUM(b.billed_amount), 2) AS total_billed,
            ROUND(SUM(COALESCE(b.approved_amount, 0)), 2) AS total_approved,
            ROUND(SUM(COALESCE(b.approved_amount, 0)) * 100.0 / SUM(b.billed_amount), 2) AS realization_rate_pct,
            ROUND(SUM(b.billed_amount) - SUM(COALESCE(b.approved_amount, 0)), 2) AS revenue_gap
        FROM billing b
        JOIN visits v ON b.visit_id = v.visit_id
        GROUP BY v.department
        ORDER BY realization_rate_pct ASC
    """,

    "B5_high_billed_zero_approved": """
        SELECT
            b.bill_id,
            b.visit_id,
            v.department,
            p.insurance_provider,
            b.billed_amount,
            COALESCE(b.approved_amount, 0) AS approved_amount,
            b.claim_status,
            b.billing_date
        FROM billing b
        JOIN visits v   ON b.visit_id = v.visit_id
        JOIN patients p ON v.patient_id = p.patient_id
        WHERE b.billed_amount >= (
            SELECT billed_amount FROM billing ORDER BY billed_amount DESC
            LIMIT 1 OFFSET (SELECT CAST(COUNT(*)*0.25 AS INTEGER) FROM billing)
        )
        AND (b.approved_amount IS NULL OR b.approved_amount = 0)
        ORDER BY b.billed_amount DESC
    """,

    # ── Data Quality ─────────────────────────────────────────────────────────
    "C1_visits_missing_billing": """
        SELECT v.visit_id, v.patient_id, v.visit_date, v.department, v.risk_score
        FROM visits v
        LEFT JOIN billing b ON v.visit_id = b.visit_id
        WHERE b.bill_id IS NULL
        ORDER BY v.visit_date
    """,

    "C2_orphan_billing_records": """
        SELECT b.bill_id, b.visit_id, b.billed_amount, b.claim_status, b.billing_date
        FROM billing b
        LEFT JOIN visits v ON b.visit_id = v.visit_id
        WHERE v.visit_id IS NULL
        ORDER BY b.billing_date
    """,

    "C3_duplicate_patients": """
        SELECT patient_id, COUNT(*) AS occurrence_count
        FROM patients
        GROUP BY patient_id
        HAVING COUNT(*) > 1
        ORDER BY occurrence_count DESC
    """,

    "C4_missing_invalid_fields": """
        SELECT 'length_of_stay_hours' AS field_name,
               COUNT(*) AS total_records,
               SUM(CASE WHEN length_of_stay_hours IS NULL OR length_of_stay_hours <= 0 THEN 1 ELSE 0 END) AS invalid_count,
               ROUND(SUM(CASE WHEN length_of_stay_hours IS NULL OR length_of_stay_hours <= 0 THEN 1 ELSE 0 END)*100.0/COUNT(*),2) AS invalid_pct
        FROM visits
        UNION ALL
        SELECT 'payment_days', COUNT(*),
               SUM(CASE WHEN payment_days IS NULL OR payment_days < 0 THEN 1 ELSE 0 END),
               ROUND(SUM(CASE WHEN payment_days IS NULL OR payment_days < 0 THEN 1 ELSE 0 END)*100.0/COUNT(*),2)
        FROM billing
        UNION ALL
        SELECT 'approved_amount', COUNT(*),
               SUM(CASE WHEN approved_amount IS NULL THEN 1 ELSE 0 END),
               ROUND(SUM(CASE WHEN approved_amount IS NULL THEN 1 ELSE 0 END)*100.0/COUNT(*),2)
        FROM billing
    """,

    "C5_visits_missing_insurer": """
        SELECT v.visit_id, v.patient_id, v.visit_date, v.department, p.insurance_provider
        FROM visits v
        JOIN patients p ON v.patient_id = p.patient_id
        WHERE p.insurance_provider IS NULL OR TRIM(p.insurance_provider) = ''
        ORDER BY v.visit_date
    """,
}


# ── Query Descriptions (for report) ──────────────────────────────────────────
QUERY_DESCRIPTIONS = {
    "A1_top_dept_visit_volume":         "Top 10 Departments by Visit Volume",
    "A2_top_dept_avg_los":              "Top 5 Departments by Avg Length of Stay",
    "A3_high_risk_pct_by_dept":         "High Risk Visit % by Department",
    "A4_avg_visits_per_patient_by_city":"Avg Visits per Patient by City",
    "A5_doctors_high_risk":             "Top 10 Doctors Handling High-Risk Visits",
    "B1_top_insurer_billed":            "Top Insurers by Total Billed Amount",
    "B2_insurer_rejection_rate":        "Top 5 Insurers by Claim Rejection Rate",
    "B3_avg_payment_delay_by_insurer":  "Avg Payment Delay by Insurance Provider",
    "B4_revenue_realization_by_dept":   "Revenue Realization Rate by Department",
    "B5_high_billed_zero_approved":     "High-Billed Visits with Zero/Null Approved Amount",
    "C1_visits_missing_billing":        "Visits with No Billing Record (DQ Check)",
    "C2_orphan_billing_records":        "Orphan Billing Records with No Visit (DQ Check)",
    "C3_duplicate_patients":            "Duplicate Patient IDs (DQ Check)",
    "C4_missing_invalid_fields":        "Missing / Invalid Field Summary (DQ Check)",
    "C5_visits_missing_insurer":        "Visits with Missing Insurance Provider (DQ Check)",
}


def load_csvs(conn: sqlite3.Connection) -> None:
    """Load all three CSVs into SQLite tables."""
    for table_name, csv_path in CSV_FILES.items():
        log.info(f"Loading {table_name} from {csv_path}")
        df = pd.read_csv(csv_path)
        df.to_sql(table_name, conn, if_exists="append", index=False)
        log.info(f"  → {len(df):,} rows loaded into [{table_name}]")


def run_query(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    """Execute a SELECT query and return as DataFrame."""
    return pd.read_sql_query(sql, conn)


def format_df(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Format DataFrame as aligned text table for the report."""
    if df.empty:
        return "  [No rows returned — this is expected for some data quality checks]\n"
    return df.head(max_rows).to_string(index=False) + "\n"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Build database ────────────────────────────────────────────────────────
    log.info(f"Creating database at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)
    log.info("Schema created successfully")

    load_csvs(conn)
    conn.commit()
    log.info("CSV data committed to database")

    # ── Execute all queries & export results ──────────────────────────────────
    results = {}
    report_lines = [
        "=" * 80,
        "  HOSPITAL ANALYTICS — PHASE 1 RESULTS SUMMARY",
        "=" * 80,
        "",
    ]

    for query_id, sql in QUERIES.items():
        description = QUERY_DESCRIPTIONS.get(query_id, query_id)
        log.info(f"Running: {query_id}")
        try:
            df = run_query(conn, sql)
            results[query_id] = df

            # Save individual CSV
            df.to_csv(RESULTS_DIR / f"{query_id}.csv", index=False)

            # Add to report
            report_lines += [
                f"\n{'─'*80}",
                f"  {description}",
                f"  Query ID: {query_id}",
                f"  Rows returned: {len(df)}",
                f"{'─'*80}",
                format_df(df),
            ]
        except Exception as e:
            log.error(f"  FAILED: {e}")
            report_lines.append(f"  ERROR: {e}\n")

    # ── Write text report ─────────────────────────────────────────────────────
    report_lines += [
        "=" * 80,
        "  PHASE 1 COMPLETE — ALL QUERIES EXECUTED",
        "=" * 80,
    ]
    SUMMARY_TXT.write_text("\n".join(report_lines), encoding="utf-8")
    log.info(f"Results saved to {SUMMARY_TXT}")
    log.info(f"Per-query CSVs saved to {RESULTS_DIR}/")

    conn.close()
    log.info("Database connection closed. Phase 1 COMPLETE.")

    # Print brief summary table
    print("\n" + "="*60)
    print("  PHASE 1 QUERY EXECUTION SUMMARY")
    print("="*60)
    for query_id, df in results.items():
        print(f"  {QUERY_DESCRIPTIONS[query_id]:<45} → {len(df):>5} rows")
    print("="*60)


if __name__ == "__main__":
    main()
