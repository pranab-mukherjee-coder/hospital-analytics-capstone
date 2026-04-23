"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 1: SQL ANALYTICS LAYER
=============================================================================
Purpose  : Build SQLite database from raw CSVs, create schema with PKs/FKs/
           indexes, and execute all 15 business + quality queries.
Database : hospital.db  (SQLite — portable, no server required)
Output   : Console + outputs/phase1_output.txt  (copy for PDF/Word export)
Author   : Capstone Project — Senior AI Architect Track
=============================================================================
"""

import sqlite3
import pandas as pd
import os
import sys
import textwrap
from datetime import datetime

# ── Path configuration ──────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
PHASE1_DIR = os.path.join(BASE_DIR, "phase1")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DB_PATH    = os.path.join(PHASE1_DIR, "hospital.db")
LOG_PATH   = os.path.join(OUTPUT_DIR, "phase1_output.txt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Tee: write to both console and file ─────────────────────────────────────
class Tee:
    def __init__(self, filepath):
        # Force UTF-8 on the terminal stream so Unicode symbols don't crash cp1252
        self.terminal = open(sys.stdout.fileno(), "w", encoding="utf-8", closefd=False)
        self.log      = open(filepath, "w", encoding="utf-8")

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# ── Helpers ──────────────────────────────────────────────────────────────────
def section(title: str, query_num: int = None):
    label = f"[Q{query_num:02d}] " if query_num else ""
    bar   = "=" * 78
    print(f"\n{bar}")
    print(f"  {label}{title}")
    print(f"{bar}")


def show(df: pd.DataFrame, max_rows: int = 20):
    """Pretty-print a DataFrame with row counts."""
    pd.set_option("display.max_columns",    None)
    pd.set_option("display.width",          120)
    pd.set_option("display.float_format",   "{:,.2f}".format)
    print(df.to_string(index=False, max_rows=max_rows))
    print(f"\n  ↳ {len(df)} row(s) returned")


def run_query(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    """Execute SQL and return a DataFrame."""
    return pd.read_sql_query(textwrap.dedent(sql), conn)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — CREATE DATABASE SCHEMA
# ═════════════════════════════════════════════════════════════════════════════
def create_schema(conn: sqlite3.Connection):
    """
    Create three tables with primary keys, foreign keys, and indexes.
    Raw CSVs are loaded as-is — no data cleaning at this stage.
    """
    cur = conn.cursor()

    # Enable FK enforcement in SQLite
    cur.execute("PRAGMA foreign_keys = ON;")

    # ── patients ────────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id         INTEGER PRIMARY KEY,
            age                INTEGER,
            gender             TEXT,
            city               TEXT,
            insurance_provider TEXT,
            chronic_flag       INTEGER,
            registration_date  TEXT
        );
    """)

    # ── visits ──────────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS visits (
            visit_id             INTEGER PRIMARY KEY,
            patient_id           INTEGER NOT NULL,
            visit_date           TEXT,
            department           TEXT,
            visit_type           TEXT,
            length_of_stay_hours REAL,
            risk_score           TEXT,
            doctor_id            INTEGER,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        );
    """)

    # ── billing ─────────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS billing (
            bill_id         INTEGER PRIMARY KEY,
            visit_id        INTEGER NOT NULL,
            billed_amount   REAL,
            approved_amount REAL,       -- nullable: 1,318 nulls expected
            claim_status    TEXT,
            payment_days    REAL,       -- nullable: 790 nulls expected
            billing_date    TEXT,
            FOREIGN KEY (visit_id) REFERENCES visits(visit_id)
        );
    """)

    # ── Indexes for query performance ────────────────────────────────────────
    index_ddl = [
        "CREATE INDEX IF NOT EXISTS idx_visits_visit_date    ON visits  (visit_date);",
        "CREATE INDEX IF NOT EXISTS idx_visits_department    ON visits  (department);",
        "CREATE INDEX IF NOT EXISTS idx_patients_insurance   ON patients(insurance_provider);",
        "CREATE INDEX IF NOT EXISTS idx_billing_claim_status ON billing (claim_status);",
        "CREATE INDEX IF NOT EXISTS idx_visits_patient_id    ON visits  (patient_id);",
        "CREATE INDEX IF NOT EXISTS idx_billing_visit_id     ON billing (visit_id);",
    ]
    for ddl in index_ddl:
        cur.execute(ddl)

    conn.commit()
    print("  ✓ Schema created  (patients, visits, billing + 6 indexes)")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — LOAD RAW CSV DATA
# ═════════════════════════════════════════════════════════════════════════════
def load_data(conn: sqlite3.Connection):
    """
    Load raw CSV files into SQLite tables using pandas.
    if_exists='replace' allows re-running the script idempotently.
    """
    tables = {
        "patients": os.path.join(DATA_DIR, "patients.csv"),
        "visits"  : os.path.join(DATA_DIR, "visits.csv"),
        "billing" : os.path.join(DATA_DIR, "billing.csv"),
    }

    for table_name, csv_path in tables.items():
        df = pd.read_csv(csv_path)
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"  ✓ Loaded {table_name:<10} — {len(df):,} rows, {df.shape[1]} columns")

    conn.commit()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — VALIDATE LOAD
# ═════════════════════════════════════════════════════════════════════════════
def validate_load(conn: sqlite3.Connection):
    """Quick row-count sanity check after CSV load."""
    for tbl in ("patients", "visits", "billing"):
        n = pd.read_sql_query(f"SELECT COUNT(*) AS cnt FROM {tbl}", conn)["cnt"][0]
        print(f"  ✓ {tbl:<12} row count: {n:,}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — OPERATIONAL ANALYSIS QUERIES  (Q01 – Q05)
# ═════════════════════════════════════════════════════════════════════════════
def operational_queries(conn: sqlite3.Connection):

    # Q01 — Top 10 departments by total visit volume
    section("Top 10 Departments by Total Visit Volume", 1)
    sql = """
        SELECT
            department,
            COUNT(visit_id)                          AS total_visits,
            ROUND(100.0 * COUNT(visit_id)
                  / (SELECT COUNT(*) FROM visits), 2) AS pct_of_total
        FROM  visits
        GROUP BY department
        ORDER BY total_visits DESC
        LIMIT 10;
    """
    show(run_query(conn, sql))

    # Q02 — Top 5 departments with highest average length_of_stay_hours
    section("Top 5 Departments by Average Length of Stay (hours)", 2)
    sql = """
        SELECT
            department,
            ROUND(AVG(length_of_stay_hours), 2) AS avg_los_hours,
            COUNT(visit_id)                      AS visit_count
        FROM  visits
        WHERE length_of_stay_hours IS NOT NULL
        GROUP BY department
        ORDER BY avg_los_hours DESC
        LIMIT 5;
    """
    show(run_query(conn, sql))

    # Q03 — % of High Risk visits per department
    section("Percentage of High-Risk Visits per Department", 3)
    sql = """
        SELECT
            department,
            COUNT(visit_id)                                        AS total_visits,
            SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)  AS high_risk_visits,
            ROUND(
                100.0 * SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)
                      / COUNT(visit_id), 2
            )                                                       AS high_risk_pct
        FROM  visits
        GROUP BY department
        ORDER BY high_risk_pct DESC;
    """
    show(run_query(conn, sql))

    # Q04 — Average number of visits per patient by city
    section("Average Visits per Patient by City", 4)
    sql = """
        SELECT
            p.city,
            COUNT(DISTINCT p.patient_id)                              AS patient_count,
            COUNT(v.visit_id)                                         AS total_visits,
            ROUND(
                1.0 * COUNT(v.visit_id) / COUNT(DISTINCT p.patient_id), 2
            )                                                          AS avg_visits_per_patient
        FROM  patients p
        LEFT  JOIN visits v ON p.patient_id = v.patient_id
        GROUP BY p.city
        ORDER BY avg_visits_per_patient DESC;
    """
    show(run_query(conn, sql))

    # Q05 — Doctors handling the highest number of High Risk visits
    section("Top 10 Doctors by High-Risk Visit Count", 5)
    sql = """
        SELECT
            doctor_id,
            COUNT(visit_id)                                         AS high_risk_visits,
            COUNT(DISTINCT patient_id)                              AS unique_patients,
            GROUP_CONCAT(DISTINCT department)                       AS departments_covered
        FROM  visits
        WHERE risk_score = 'High'
        GROUP BY doctor_id
        ORDER BY high_risk_visits DESC
        LIMIT 10;
    """
    show(run_query(conn, sql))


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — FINANCIAL ANALYSIS QUERIES  (Q06 – Q10)
# ═════════════════════════════════════════════════════════════════════════════
def financial_queries(conn: sqlite3.Connection):

    # Q06 — Top 10 insurance providers by total billed_amount
    section("Top 10 Insurance Providers by Total Billed Amount", 6)
    sql = """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id)                       AS total_bills,
            ROUND(SUM(b.billed_amount), 2)         AS total_billed,
            ROUND(AVG(b.billed_amount), 2)         AS avg_bill_amount
        FROM  billing  b
        JOIN  visits   v ON b.visit_id   = v.visit_id
        JOIN  patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY total_billed DESC
        LIMIT 10;
    """
    show(run_query(conn, sql))

    # Q07 — Top 5 insurance providers with highest claim rejection rate
    section("Top 5 Insurance Providers by Claim Rejection Rate", 7)
    sql = """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id)                                            AS total_claims,
            SUM(CASE WHEN b.claim_status = 'Rejected' THEN 1 ELSE 0 END) AS rejected_claims,
            ROUND(
                100.0 * SUM(CASE WHEN b.claim_status = 'Rejected' THEN 1 ELSE 0 END)
                      / COUNT(b.bill_id), 2
            )                                                             AS rejection_rate_pct
        FROM  billing  b
        JOIN  visits   v ON b.visit_id   = v.visit_id
        JOIN  patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY rejection_rate_pct DESC
        LIMIT 5;
    """
    show(run_query(conn, sql))

    # Q08 — Average payment_days delay by insurance provider
    section("Average Payment Days Delay by Insurance Provider", 8)
    sql = """
        SELECT
            p.insurance_provider,
            COUNT(b.bill_id)                                        AS total_bills,
            SUM(CASE WHEN b.payment_days IS NULL THEN 1 ELSE 0 END) AS null_payment_days,
            ROUND(AVG(b.payment_days), 2)                           AS avg_payment_days,
            ROUND(MIN(b.payment_days), 2)                           AS min_payment_days,
            ROUND(MAX(b.payment_days), 2)                           AS max_payment_days
        FROM  billing  b
        JOIN  visits   v ON b.visit_id   = v.visit_id
        JOIN  patients p ON v.patient_id = p.patient_id
        WHERE b.payment_days IS NOT NULL
        GROUP BY p.insurance_provider
        ORDER BY avg_payment_days DESC;
    """
    show(run_query(conn, sql))

    # Q09 — Revenue realization ratio by department
    section("Revenue Realization Ratio (approved / billed) by Department", 9)
    sql = """
        SELECT
            v.department,
            ROUND(SUM(b.billed_amount),   2)  AS total_billed,
            ROUND(SUM(b.approved_amount), 2)  AS total_approved,
            ROUND(
                100.0 * SUM(b.approved_amount) / NULLIF(SUM(b.billed_amount), 0), 2
            )                                  AS realization_rate_pct
        FROM  billing b
        JOIN  visits  v ON b.visit_id = v.visit_id
        WHERE b.approved_amount IS NOT NULL
        GROUP BY v.department
        ORDER BY realization_rate_pct DESC;
    """
    show(run_query(conn, sql))

    # Q10 — Visits with billed_amount > 0 but approved_amount = 0 or NULL
    section("Top 10 Visits: Billed > 0 but Approved = 0 or NULL (Revenue at Risk)", 10)
    sql = """
        SELECT
            b.bill_id,
            b.visit_id,
            v.department,
            v.visit_type,
            b.claim_status,
            ROUND(b.billed_amount,   2) AS billed_amount,
            ROUND(b.approved_amount, 2) AS approved_amount,
            b.billing_date
        FROM  billing b
        JOIN  visits  v ON b.visit_id = v.visit_id
        WHERE b.billed_amount > 0
          AND (b.approved_amount = 0 OR b.approved_amount IS NULL)
        ORDER BY b.billed_amount DESC
        LIMIT 10;
    """
    show(run_query(conn, sql))


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — DATA QUALITY & INTEGRITY CHECKS  (Q11 – Q15)
# ═════════════════════════════════════════════════════════════════════════════
def quality_queries(conn: sqlite3.Connection):

    # Q11 — Visits with no corresponding billing record (orphaned visits)
    section("Visits with No Corresponding Billing Record (Orphaned Visits)", 11)
    sql = """
        SELECT
            v.visit_id,
            v.patient_id,
            v.visit_date,
            v.department,
            v.visit_type,
            v.risk_score
        FROM  visits   v
        LEFT  JOIN billing b ON v.visit_id = b.visit_id
        WHERE b.bill_id IS NULL
        LIMIT 20;
    """
    df = run_query(conn, sql)
    if df.empty:
        print("  ✓ No orphaned visits found — every visit has a billing record.")
    else:
        show(df)

    # Q12 — Billing records with no corresponding visit (orphaned billing)
    section("Billing Records with No Corresponding Visit (Orphaned Billing)", 12)
    sql = """
        SELECT
            b.bill_id,
            b.visit_id,
            b.billed_amount,
            b.claim_status,
            b.billing_date
        FROM  billing b
        LEFT  JOIN visits v ON b.visit_id = v.visit_id
        WHERE v.visit_id IS NULL
        LIMIT 20;
    """
    df = run_query(conn, sql)
    if df.empty:
        print("  ✓ No orphaned billing records found — every bill links to a valid visit.")
    else:
        show(df)

    # Q13 — Patients with duplicate patient_id values
    section("Patients with Duplicate patient_id Values", 13)
    sql = """
        SELECT
            patient_id,
            COUNT(*) AS occurrence_count
        FROM  patients
        GROUP BY patient_id
        HAVING COUNT(*) > 1
        ORDER BY occurrence_count DESC;
    """
    df = run_query(conn, sql)
    if df.empty:
        print("  ✓ No duplicate patient_id values — primary key integrity confirmed.")
    else:
        show(df)

    # Q14 — Records with missing or invalid length_of_stay_hours or payment_days
    section("Records with Missing or Non-Positive length_of_stay_hours / payment_days", 14)

    sql_los = """
        SELECT
            'visits'                AS source_table,
            'length_of_stay_hours'  AS field_name,
            COUNT(*)                AS total_records,
            SUM(CASE WHEN length_of_stay_hours IS NULL  THEN 1 ELSE 0 END) AS null_count,
            SUM(CASE WHEN length_of_stay_hours <= 0     THEN 1 ELSE 0 END) AS zero_or_negative
        FROM visits;
    """
    sql_pd = """
        SELECT
            'billing'       AS source_table,
            'payment_days'  AS field_name,
            COUNT(*)        AS total_records,
            SUM(CASE WHEN payment_days IS NULL THEN 1 ELSE 0 END) AS null_count,
            SUM(CASE WHEN payment_days <= 0    THEN 1 ELSE 0 END) AS zero_or_negative
        FROM billing;
    """
    df_los = run_query(conn, sql_los)
    df_pd  = run_query(conn, sql_pd)
    show(pd.concat([df_los, df_pd], ignore_index=True))

    # Q15 — Visits linked to patients with missing insurance_provider
    section("Visits Linked to Patients with Missing insurance_provider", 15)
    sql = """
        SELECT
            v.visit_id,
            p.patient_id,
            p.insurance_provider,
            v.visit_date,
            v.department,
            v.risk_score
        FROM  visits   v
        JOIN  patients p ON v.patient_id = p.patient_id
        WHERE p.insurance_provider IS NULL
           OR TRIM(p.insurance_provider) = ''
        LIMIT 20;
    """
    df = run_query(conn, sql)
    if df.empty:
        print("  ✓ All patients have a valid insurance_provider.")
    else:
        show(df)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 7 — SUMMARY STATISTICS TABLE
# ═════════════════════════════════════════════════════════════════════════════
def summary_stats(conn: sqlite3.Connection):
    section("Database Summary — Table Statistics")
    sql = """
        SELECT 'patients' AS table_name,
               COUNT(*)   AS row_count,
               7          AS column_count
        FROM patients
        UNION ALL
        SELECT 'visits',  COUNT(*), 8 FROM visits
        UNION ALL
        SELECT 'billing', COUNT(*), 7 FROM billing;
    """
    show(run_query(conn, sql))

    # Null summary for billing
    section("Null Value Summary — billing table")
    sql = """
        SELECT
            COUNT(*)                                                    AS total_billing_rows,
            SUM(CASE WHEN approved_amount IS NULL THEN 1 ELSE 0 END)   AS null_approved_amount,
            SUM(CASE WHEN payment_days    IS NULL THEN 1 ELSE 0 END)   AS null_payment_days
        FROM billing;
    """
    show(run_query(conn, sql))


# ═════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATION
# ═════════════════════════════════════════════════════════════════════════════
def main():
    tee = Tee(LOG_PATH)
    sys.stdout = tee

    print("=" * 78)
    print("  HOSPITAL ANALYTICS CAPSTONE — PHASE 1: SQL ANALYTICS LAYER")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Database : {DB_PATH}")
    print(f"  Log file : {LOG_PATH}")
    print("=" * 78)

    # Remove existing DB so schema is always re-created cleanly
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"\n  ⚠ Existing hospital.db removed — rebuilding from scratch.")

    conn = sqlite3.connect(DB_PATH)

    print("\n── STEP 1: Creating schema ─────────────────────────────────────────────")
    create_schema(conn)

    print("\n── STEP 2: Loading CSVs ────────────────────────────────────────────────")
    load_data(conn)

    print("\n── STEP 3: Validating load ─────────────────────────────────────────────")
    validate_load(conn)

    summary_stats(conn)

    print("\n\n" + "█" * 78)
    print("  SECTION A — OPERATIONAL ANALYSIS  (Q01–Q05)")
    print("█" * 78)
    operational_queries(conn)

    print("\n\n" + "█" * 78)
    print("  SECTION B — FINANCIAL ANALYSIS  (Q06–Q10)")
    print("█" * 78)
    financial_queries(conn)

    print("\n\n" + "█" * 78)
    print("  SECTION C — DATA QUALITY & INTEGRITY CHECKS  (Q11–Q15)")
    print("█" * 78)
    quality_queries(conn)

    conn.close()
    print("\n" + "=" * 78)
    print("  Phase 1 complete.  All 15 queries executed successfully.")
    print(f"  Output saved to: {LOG_PATH}")
    print("=" * 78)

    sys.stdout = tee.terminal
    tee.close()


if __name__ == "__main__":
    main()
