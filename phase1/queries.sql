-- =============================================================================
-- HOSPITAL ANALYTICS — BUSINESS QUERIES
-- Phase 1 — SQL Analytics Layer
-- =============================================================================
-- All queries use the schema defined in schema.sql
-- Run after loading CSVs via load_data.py
-- =============================================================================


-- =============================================================================
-- SECTION A: OPERATIONAL ANALYSIS
-- =============================================================================

-- A1. Top 10 departments by total visit volume
-- Business use: Capacity planning, staffing, resource allocation
-- ----------------------------------------------------------------------------
SELECT
    department,
    COUNT(*)                                    AS total_visits,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_total
FROM visits
GROUP BY department
ORDER BY total_visits DESC
LIMIT 10;


-- A2. Top 5 departments with highest average length of stay
-- Business use: Identify departments driving bed occupancy and operational cost
-- ----------------------------------------------------------------------------
SELECT
    department,
    ROUND(AVG(length_of_stay_hours), 2)         AS avg_los_hours,
    ROUND(AVG(length_of_stay_hours) / 24.0, 2)  AS avg_los_days,
    COUNT(*)                                     AS visit_count
FROM visits
WHERE length_of_stay_hours IS NOT NULL
GROUP BY department
ORDER BY avg_los_hours DESC
LIMIT 5;


-- A3. Percentage of High Risk visits per department
-- Business use: Clinical risk distribution — flags departments needing triage support
-- ----------------------------------------------------------------------------
SELECT
    department,
    COUNT(*)                                                             AS total_visits,
    SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)               AS high_risk_visits,
    ROUND(
        SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                                                                    AS high_risk_pct
FROM visits
GROUP BY department
ORDER BY high_risk_pct DESC;


-- A4. Average number of visits per patient by city
-- Business use: Engagement and chronic care burden by geography
-- ----------------------------------------------------------------------------
SELECT
    p.city,
    COUNT(v.visit_id)                                                   AS total_visits,
    COUNT(DISTINCT v.patient_id)                                        AS unique_patients,
    ROUND(COUNT(v.visit_id) * 1.0 / COUNT(DISTINCT v.patient_id), 2)   AS avg_visits_per_patient
FROM visits v
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.city
ORDER BY avg_visits_per_patient DESC;


-- A5. Doctors handling the highest number of High Risk visits
-- Business use: Identify overloaded high-acuity physicians; inform staffing decisions
-- ----------------------------------------------------------------------------
SELECT
    doctor_id,
    COUNT(*)                                                            AS high_risk_visits,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM visits WHERE risk_score='High'), 2) AS pct_of_all_high_risk
FROM visits
WHERE risk_score = 'High'
GROUP BY doctor_id
ORDER BY high_risk_visits DESC
LIMIT 10;


-- =============================================================================
-- SECTION B: FINANCIAL ANALYSIS
-- =============================================================================

-- B1. Top 10 insurance providers by total billed amount
-- Business use: Payer mix analysis; revenue exposure per insurer
-- ----------------------------------------------------------------------------
SELECT
    p.insurance_provider,
    COUNT(b.bill_id)                            AS total_claims,
    ROUND(SUM(b.billed_amount), 2)              AS total_billed,
    ROUND(AVG(b.billed_amount), 2)              AS avg_billed_per_claim,
    ROUND(SUM(b.billed_amount) * 100.0 /
          SUM(SUM(b.billed_amount)) OVER (), 2) AS pct_of_total_billed
FROM billing b
JOIN visits v  ON b.visit_id = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY total_billed DESC
LIMIT 10;


-- B2. Top 5 insurance providers with highest claim rejection rate
-- Business use: Payer reliability benchmarking; revenue leakage risk
-- ----------------------------------------------------------------------------
SELECT
    p.insurance_provider,
    COUNT(b.bill_id)                                AS total_claims,
    SUM(CASE WHEN b.claim_status='Rejected' THEN 1 ELSE 0 END) AS rejected_claims,
    ROUND(
        SUM(CASE WHEN b.claim_status='Rejected' THEN 1 ELSE 0 END) * 100.0
        / COUNT(b.bill_id), 2
    )                                               AS rejection_rate_pct
FROM billing b
JOIN visits v  ON b.visit_id = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY rejection_rate_pct DESC
LIMIT 5;


-- B3. Average payment delay (payment_days) by insurance provider
-- Business use: Cash flow forecasting; late-payer identification
-- ----------------------------------------------------------------------------
SELECT
    p.insurance_provider,
    COUNT(b.bill_id)                        AS total_claims,
    SUM(CASE WHEN b.payment_days IS NULL THEN 1 ELSE 0 END) AS missing_payment_days,
    ROUND(AVG(b.payment_days), 2)           AS avg_payment_days,
    ROUND(MIN(b.payment_days), 2)           AS min_payment_days,
    ROUND(MAX(b.payment_days), 2)           AS max_payment_days
FROM billing b
JOIN visits v  ON b.visit_id = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY avg_payment_days DESC;


-- B4. Revenue realization ratio (approved_amount / billed_amount) by department
-- Business use: Identifies departments losing the most revenue through rejections/partial approvals
-- ----------------------------------------------------------------------------
SELECT
    v.department,
    ROUND(SUM(b.billed_amount), 2)                                  AS total_billed,
    ROUND(SUM(COALESCE(b.approved_amount, 0)), 2)                   AS total_approved,
    ROUND(
        SUM(COALESCE(b.approved_amount, 0)) * 100.0
        / NULLIF(SUM(b.billed_amount), 0), 2
    )                                                               AS realization_rate_pct,
    ROUND(SUM(b.billed_amount) - SUM(COALESCE(b.approved_amount, 0)), 2) AS revenue_gap
FROM billing b
JOIN visits v ON b.visit_id = v.visit_id
GROUP BY v.department
ORDER BY realization_rate_pct ASC;


-- B5. Visits where billed_amount is high but approved_amount is zero or missing
-- Business use: Revenue leakage detection; candidates for claims review workflow
-- High threshold: top 25% of billed amounts (>= 30,000 as a proxy — adjust after EDA)
-- ----------------------------------------------------------------------------
SELECT
    b.bill_id,
    b.visit_id,
    v.department,
    p.insurance_provider,
    b.billed_amount,
    COALESCE(b.approved_amount, 0)          AS approved_amount,
    b.claim_status,
    b.billing_date
FROM billing b
JOIN visits v   ON b.visit_id = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
WHERE b.billed_amount >= (
    SELECT PERCENTILE_APPROX_HIGH FROM (
        SELECT billed_amount,
               NTILE(4) OVER (ORDER BY billed_amount) AS quartile
        FROM billing
    ) WHERE quartile = 4
    LIMIT 1
)
AND (b.approved_amount IS NULL OR b.approved_amount = 0)
ORDER BY b.billed_amount DESC
LIMIT 50;

-- SQLite-compatible version of B5 (no window PERCENTILE):
-- Uses pre-computed threshold (top quartile from EDA: ~37,500)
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
ORDER BY b.billed_amount DESC;


-- =============================================================================
-- SECTION C: DATA QUALITY AND INTEGRITY CHECKS
-- =============================================================================

-- C1. Visits that do NOT have a corresponding billing record
-- Business impact: These visits have no revenue capture — immediate action required
-- ----------------------------------------------------------------------------
SELECT
    v.visit_id,
    v.patient_id,
    v.visit_date,
    v.department,
    v.risk_score
FROM visits v
LEFT JOIN billing b ON v.visit_id = b.visit_id
WHERE b.bill_id IS NULL
ORDER BY v.visit_date;


-- C2. Billing records that do NOT have a corresponding visit (orphan billing)
-- Business impact: Fraudulent or corrupt records; compliance risk
-- ----------------------------------------------------------------------------
SELECT
    b.bill_id,
    b.visit_id,
    b.billed_amount,
    b.claim_status,
    b.billing_date
FROM billing b
LEFT JOIN visits v ON b.visit_id = v.visit_id
WHERE v.visit_id IS NULL
ORDER BY b.billing_date;


-- C3. Patients with duplicate patient_id values
-- Business impact: Merging/de-duplication needed; skews per-patient metrics
-- Note: In SQLite with PK constraint this should return 0 rows. Verifies constraint.
-- ----------------------------------------------------------------------------
SELECT
    patient_id,
    COUNT(*) AS occurrence_count
FROM patients
GROUP BY patient_id
HAVING COUNT(*) > 1
ORDER BY occurrence_count DESC;


-- C4. Records with missing or invalid length_of_stay_hours or payment_days
-- Business impact: Affects LOS analysis accuracy and payment delay calculations
-- ----------------------------------------------------------------------------
-- Missing length_of_stay_hours
SELECT
    'length_of_stay_hours'  AS field_name,
    COUNT(*)                AS total_records,
    SUM(CASE WHEN length_of_stay_hours IS NULL OR length_of_stay_hours <= 0 THEN 1 ELSE 0 END) AS invalid_count,
    ROUND(
        SUM(CASE WHEN length_of_stay_hours IS NULL OR length_of_stay_hours <= 0 THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                       AS invalid_pct
FROM visits

UNION ALL

-- Missing payment_days
SELECT
    'payment_days'          AS field_name,
    COUNT(*)                AS total_records,
    SUM(CASE WHEN payment_days IS NULL OR payment_days < 0 THEN 1 ELSE 0 END) AS invalid_count,
    ROUND(
        SUM(CASE WHEN payment_days IS NULL OR payment_days < 0 THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                       AS invalid_pct
FROM billing

UNION ALL

-- Missing approved_amount
SELECT
    'approved_amount'       AS field_name,
    COUNT(*)                AS total_records,
    SUM(CASE WHEN approved_amount IS NULL THEN 1 ELSE 0 END) AS invalid_count,
    ROUND(
        SUM(CASE WHEN approved_amount IS NULL THEN 1 ELSE 0 END) * 100.0
        / COUNT(*), 2
    )                       AS invalid_pct
FROM billing;


-- C5. Visits linked to patients with missing insurance provider information
-- Business impact: Cannot route claims; revenue risk
-- Note: Our data has no NULLs in insurance_provider, but this query is the required check
-- ----------------------------------------------------------------------------
SELECT
    v.visit_id,
    v.patient_id,
    v.visit_date,
    v.department,
    p.insurance_provider
FROM visits v
JOIN patients p ON v.patient_id = p.patient_id
WHERE p.insurance_provider IS NULL
   OR TRIM(p.insurance_provider) = ''
ORDER BY v.visit_date;


-- =============================================================================
-- SECTION D: SUMMARY KPI DASHBOARD VIEW (for reporting)
-- =============================================================================

-- Department KPI Summary: combines operational + financial metrics in one view
CREATE VIEW IF NOT EXISTS v_dept_kpi_summary AS
SELECT
    v.department,
    COUNT(v.visit_id)                                                   AS total_visits,
    ROUND(AVG(v.length_of_stay_hours), 2)                               AS avg_los_hours,
    SUM(CASE WHEN v.risk_score = 'High' THEN 1 ELSE 0 END)             AS high_risk_count,
    ROUND(SUM(CASE WHEN v.risk_score='High' THEN 1.0 ELSE 0 END)
          / COUNT(v.visit_id) * 100, 2)                                 AS high_risk_pct,
    ROUND(SUM(b.billed_amount), 2)                                      AS total_billed,
    ROUND(SUM(COALESCE(b.approved_amount, 0)), 2)                       AS total_approved,
    ROUND(SUM(COALESCE(b.approved_amount, 0)) * 100.0
          / NULLIF(SUM(b.billed_amount), 0), 2)                         AS realization_rate_pct
FROM visits v
LEFT JOIN billing b ON v.visit_id = b.visit_id
GROUP BY v.department;


-- Insurance Provider KPI Summary
CREATE VIEW IF NOT EXISTS v_insurer_kpi_summary AS
SELECT
    p.insurance_provider,
    COUNT(b.bill_id)                                                    AS total_claims,
    ROUND(SUM(b.billed_amount), 2)                                      AS total_billed,
    ROUND(AVG(b.payment_days), 2)                                       AS avg_payment_days,
    SUM(CASE WHEN b.claim_status='Rejected' THEN 1 ELSE 0 END)         AS rejected_claims,
    ROUND(SUM(CASE WHEN b.claim_status='Rejected' THEN 1.0 ELSE 0)
          / COUNT(b.bill_id) * 100, 2)                                  AS rejection_rate_pct,
    ROUND(SUM(COALESCE(b.approved_amount,0)) * 100.0
          / NULLIF(SUM(b.billed_amount), 0), 2)                         AS realization_rate_pct
FROM billing b
JOIN visits v   ON b.visit_id = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider;
