-- =============================================================================
-- HOSPITAL ANALYTICS DATABASE SCHEMA
-- Phase 1 — SQL Analytics Layer
-- Capstone Project: Healthcare Intelligence System
-- =============================================================================
-- Assumptions:
--   • SQLite dialect (portable; swap DATE types to TEXT for SQLite compatibility)
--   • All CSVs loaded into tables below
--   • approved_amount allows NULL (1,318 missing) — represents unprocessed claims
--   • payment_days allows NULL (790 missing) — payment not yet completed
-- =============================================================================

PRAGMA journal_mode = WAL;       -- Better concurrent read performance
PRAGMA foreign_keys = ON;        -- Enforce referential integrity


-- =============================================================================
-- TABLE 1: patients
-- Grain: One row per unique patient
-- =============================================================================
CREATE TABLE IF NOT EXISTS patients (
    patient_id          INTEGER     PRIMARY KEY,    -- Unique patient identifier
    age                 INTEGER     NOT NULL CHECK (age BETWEEN 0 AND 130),
    gender              TEXT        NOT NULL CHECK (gender IN ('M', 'F')),
    city                TEXT        NOT NULL CHECK (city IN ('Bangalore','Chennai','Delhi','Hyderabad','Mumbai','Pune')),
    insurance_provider  TEXT        NOT NULL CHECK (insurance_provider IN ('CareOne','HealthPlus','MediCareX','SecureLife')),
    chronic_flag        INTEGER     NOT NULL DEFAULT 0 CHECK (chronic_flag IN (0, 1)),
    registration_date   TEXT        NOT NULL        -- ISO date: YYYY-MM-DD
);

-- Index: frequently filtered columns in analytics queries
CREATE INDEX IF NOT EXISTS idx_patients_city               ON patients (city);
CREATE INDEX IF NOT EXISTS idx_patients_insurance_provider ON patients (insurance_provider);
CREATE INDEX IF NOT EXISTS idx_patients_chronic_flag       ON patients (chronic_flag);
-- registration_date used for time-based feature engineering in Phase 2
CREATE INDEX IF NOT EXISTS idx_patients_registration_date  ON patients (registration_date);


-- =============================================================================
-- TABLE 2: visits
-- Grain: One row per hospital visit
-- =============================================================================
CREATE TABLE IF NOT EXISTS visits (
    visit_id                INTEGER     PRIMARY KEY,
    patient_id              INTEGER     NOT NULL,
    visit_date              TEXT        NOT NULL,   -- ISO date: YYYY-MM-DD
    department              TEXT        NOT NULL CHECK (department IN ('Cardiology','ER','General','ICU','Neurology','Orthopedics')),
    visit_type              TEXT        NOT NULL CHECK (visit_type IN ('ER','ICU','OPD')),
    length_of_stay_hours    REAL,                   -- NULL allowed for data quality checks
    risk_score              TEXT        NOT NULL CHECK (risk_score IN ('Low','Medium','High')),
    doctor_id               INTEGER     NOT NULL,

    FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
);

-- Indexes: support JOINs, filters, aggregations in operational queries
CREATE INDEX IF NOT EXISTS idx_visits_patient_id   ON visits (patient_id);
CREATE INDEX IF NOT EXISTS idx_visits_department   ON visits (department);
CREATE INDEX IF NOT EXISTS idx_visits_risk_score   ON visits (risk_score);
CREATE INDEX IF NOT EXISTS idx_visits_visit_date   ON visits (visit_date);   -- time-based splits in Phase 3
CREATE INDEX IF NOT EXISTS idx_visits_doctor_id    ON visits (doctor_id);
-- Composite: high-risk visit lookups by department (used in Phase 4 fairness analysis)
CREATE INDEX IF NOT EXISTS idx_visits_dept_risk    ON visits (department, risk_score);


-- =============================================================================
-- TABLE 3: billing
-- Grain: One billing record per visit (1:1 relationship with visits)
-- =============================================================================
CREATE TABLE IF NOT EXISTS billing (
    bill_id             INTEGER     PRIMARY KEY,
    visit_id            INTEGER     NOT NULL UNIQUE,    -- 1:1 with visits
    billed_amount       REAL        NOT NULL CHECK (billed_amount >= 0),
    approved_amount     REAL        CHECK (approved_amount >= 0),   -- NULL = unprocessed
    claim_status        TEXT        NOT NULL CHECK (claim_status IN ('Paid','Pending','Rejected')),
    payment_days        REAL        CHECK (payment_days >= 0),      -- NULL = not yet paid
    billing_date        TEXT        NOT NULL,           -- ISO date: YYYY-MM-DD

    FOREIGN KEY (visit_id) REFERENCES visits (visit_id)
);

-- Indexes: support financial aggregation and JOIN performance
CREATE INDEX IF NOT EXISTS idx_billing_visit_id      ON billing (visit_id);
CREATE INDEX IF NOT EXISTS idx_billing_claim_status  ON billing (claim_status);
CREATE INDEX IF NOT EXISTS idx_billing_billing_date  ON billing (billing_date);
-- Composite: revenue analysis by status + amount
CREATE INDEX IF NOT EXISTS idx_billing_status_amt    ON billing (claim_status, billed_amount);


-- =============================================================================
-- BUSINESS VIEWS (reusable across all downstream queries)
-- =============================================================================

-- Full denormalized view: visit + patient + billing joined
-- Use this as base for ad-hoc operational and financial reporting
CREATE VIEW IF NOT EXISTS v_full_visit AS
SELECT
    v.visit_id,
    v.visit_date,
    v.department,
    v.visit_type,
    v.length_of_stay_hours,
    v.risk_score,
    v.doctor_id,
    p.patient_id,
    p.age,
    p.gender,
    p.city,
    p.insurance_provider,
    p.chronic_flag,
    p.registration_date,
    b.bill_id,
    b.billed_amount,
    b.approved_amount,
    b.claim_status,
    b.payment_days,
    b.billing_date
FROM visits v
JOIN patients  p ON v.patient_id = p.patient_id
LEFT JOIN billing b ON v.visit_id = b.visit_id;
