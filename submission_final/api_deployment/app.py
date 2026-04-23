"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 5: FastAPI DEPLOYMENT
=============================================================================
Endpoints
  GET  /health            — liveness + model version check
  POST /predict/risk      — visit risk classification (Low/Medium/High)
  POST /predict/claim     — claim outcome prediction  (Paid/Pending/Rejected)

Features
  • Pydantic v2 request/response validation with field-level constraints
  • Prediction audit log  → outputs/prediction_log.jsonl  (one JSON per line)
  • Per-request latency tracking
  • Input feature hashing (SHA-256) for deduplication & audit trail
  • Structured logging via Python logging module
  • Model hot-reload endpoint for operations team
=============================================================================
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  [%(name)s]  %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("hospital_api")

# ── Paths (resolved relative to this file so Docker COPY works correctly) ────
BASE_DIR    = Path(__file__).resolve().parent.parent
MODELS_DIR  = BASE_DIR / "models"
SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
LOG_PATH    = BASE_DIR / "outputs" / "prediction_log.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Model version metadata ────────────────────────────────────────────────────
MODEL_VERSION = "1.0.0"
BUILD_DATE    = "2026-04-23"

# ── Feature ordering (must exactly match Phase 3 training) ───────────────────
RISK_FEATURES = [
    "age", "chronic_flag", "length_of_stay_hours", "visit_frequency",
    "avg_los_per_patient", "days_since_registration", "visit_month",
    "visit_quarter", "gender", "city", "insurance_provider",
    "department", "visit_type",
]

CLAIM_FEATURES = [
    "billed_amount", "approved_amount", "payment_days",
    "log_billed_amount", "log_approved_amount", "billed_to_approved_ratio",
    "length_of_stay_hours", "visit_frequency", "provider_rejection_rate",
    "age", "chronic_flag", "days_since_registration", "visit_month",
    "visit_quarter", "risk_score_encoded",
    "department", "insurance_provider", "visit_type", "gender", "city",
]

RISK_CLASSES  = ["Low", "Medium", "High"]
CLAIM_CLASSES = ["Paid", "Pending", "Rejected"]

VALID_DEPARTMENTS  = {"Cardiology", "ER", "General", "ICU", "Neurology", "Orthopedics"}
VALID_VISIT_TYPES  = {"OPD", "ER", "ICU"}
VALID_INSURERS     = {"CareOne", "HealthPlus", "MediCareX", "SecureLife"}
VALID_CITIES       = {"Bangalore", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"}
VALID_GENDERS      = {"M", "F"}
VALID_RISK_SCORES  = {"Low", "Medium", "High"}


# =============================================================================
# MODEL REGISTRY  (loaded once at startup, thread-safe for reads)
# =============================================================================
class ModelRegistry:
    risk_model:  Any = None
    claim_model: Any = None
    schema:      Dict = {}

    @classmethod
    def load(cls):
        log.info("Loading risk_model.pkl …")
        cls.risk_model  = joblib.load(MODELS_DIR / "risk_model.pkl")
        log.info("Loading claim_model.pkl …")
        cls.claim_model = joblib.load(MODELS_DIR / "claim_model.pkl")
        if SCHEMA_PATH.exists():
            with open(SCHEMA_PATH) as f:
                cls.schema = json.load(f)
        log.info("Models loaded. Version=%s", MODEL_VERSION)

    @classmethod
    def ready(cls) -> bool:
        return cls.risk_model is not None and cls.claim_model is not None


# =============================================================================
# AUDIT LOGGER
# =============================================================================
def audit_log(
    request_id:    str,
    endpoint:      str,
    model_version: str,
    input_hash:    str,
    prediction:    str,
    probabilities: Dict[str, float],
    latency_ms:    float,
    extra:         Optional[Dict] = None,
):
    record = {
        "timestamp"    : datetime.now(timezone.utc).isoformat(),
        "request_id"   : request_id,
        "endpoint"     : endpoint,
        "model_version": model_version,
        "input_hash"   : input_hash,
        "prediction"   : prediction,
        "probabilities": probabilities,
        "latency_ms"   : round(latency_ms, 3),
    }
    if extra:
        record.update(extra)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def feature_hash(data: Dict) -> str:
    """SHA-256 of the sorted JSON payload — stable, order-independent."""
    canonical = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# =============================================================================
# PYDANTIC SCHEMAS — REQUEST / RESPONSE
# =============================================================================

# ── Risk ─────────────────────────────────────────────────────────────────────
class RiskRequest(BaseModel):
    """Input schema for POST /predict/risk — patient + visit features only."""
    age:                    int   = Field(..., ge=0,   le=120,   description="Patient age in years")
    chronic_flag:           int   = Field(..., ge=0,   le=1,     description="1 = patient has chronic condition")
    length_of_stay_hours:   float = Field(..., ge=0.0, le=500.0, description="Hours in hospital for this visit")
    visit_frequency:        int   = Field(..., ge=1,   le=200,   description="Total past visit count for this patient")
    avg_los_per_patient:    float = Field(..., ge=0.0, le=500.0, description="Patient's average length-of-stay across all visits")
    days_since_registration: int  = Field(..., ge=0,             description="Days between registration and this visit")
    visit_month:            int   = Field(..., ge=1,   le=12,    description="Calendar month of visit (1–12)")
    visit_quarter:          int   = Field(..., ge=1,   le=4,     description="Calendar quarter of visit (1–4)")
    gender:                 str   = Field(...,                   description="Patient gender: M or F")
    city:                   str   = Field(...,                   description="Patient city")
    insurance_provider:     str   = Field(...,                   description="Insurance provider name")
    department:             str   = Field(...,                   description="Treating department")
    visit_type:             str   = Field(...,                   description="Visit type: OPD, ER, or ICU")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        if v not in VALID_GENDERS:
            raise ValueError(f"gender must be one of {VALID_GENDERS}")
        return v

    @field_validator("visit_type")
    @classmethod
    def validate_visit_type(cls, v):
        if v not in VALID_VISIT_TYPES:
            raise ValueError(f"visit_type must be one of {VALID_VISIT_TYPES}")
        return v

    @field_validator("department")
    @classmethod
    def validate_department(cls, v):
        if v not in VALID_DEPARTMENTS:
            raise ValueError(f"department must be one of {VALID_DEPARTMENTS}")
        return v

    @field_validator("city")
    @classmethod
    def validate_city(cls, v):
        if v not in VALID_CITIES:
            raise ValueError(f"city must be one of {VALID_CITIES}")
        return v

    @field_validator("insurance_provider")
    @classmethod
    def validate_insurer(cls, v):
        if v not in VALID_INSURERS:
            raise ValueError(f"insurance_provider must be one of {VALID_INSURERS}")
        return v

    @model_validator(mode="after")
    def validate_quarter_month_consistency(self):
        expected_quarter = math.ceil(self.visit_month / 3)
        if self.visit_quarter != expected_quarter:
            raise ValueError(
                f"visit_quarter={self.visit_quarter} is inconsistent "
                f"with visit_month={self.visit_month} (expected Q{expected_quarter})"
            )
        return self


class RiskResponse(BaseModel):
    request_id:       str
    prediction:       str
    confidence:       float
    probabilities:    Dict[str, float]
    model_version:    str
    latency_ms:       float
    input_hash:       str


# ── Claim ─────────────────────────────────────────────────────────────────────
class ClaimRequest(BaseModel):
    """Input schema for POST /predict/claim — billing + operational features."""
    billed_amount:          float = Field(..., ge=0.0,   description="Total amount billed")
    approved_amount:        float = Field(..., ge=0.0,   description="Amount approved by insurer")
    payment_days:           float = Field(..., ge=0.0,   description="Days taken for payment")
    length_of_stay_hours:   float = Field(..., ge=0.0,   description="Hours in hospital for this visit")
    visit_frequency:        int   = Field(..., ge=1,     description="Patient's total visit count")
    provider_rejection_rate: float = Field(..., ge=0.0, le=1.0, description="Historical rejection rate of this insurer")
    age:                    int   = Field(..., ge=0,  le=120,    description="Patient age")
    chronic_flag:           int   = Field(..., ge=0,  le=1,      description="Chronic condition flag")
    days_since_registration: int  = Field(..., ge=0,             description="Days since patient registration")
    visit_month:            int   = Field(..., ge=1,  le=12,     description="Month of visit (1–12)")
    visit_quarter:          int   = Field(..., ge=1,  le=4,      description="Quarter of visit (1–4)")
    risk_score_encoded:     int   = Field(..., ge=0,  le=2,      description="Risk score: Low=0, Medium=1, High=2")
    department:             str   = Field(...,                   description="Treating department")
    insurance_provider:     str   = Field(...,                   description="Insurance provider")
    visit_type:             str   = Field(...,                   description="Visit type: OPD, ER, or ICU")
    gender:                 str   = Field(...,                   description="Patient gender: M or F")
    city:                   str   = Field(...,                   description="Patient city")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        if v not in VALID_GENDERS:
            raise ValueError(f"gender must be one of {VALID_GENDERS}")
        return v

    @field_validator("visit_type")
    @classmethod
    def validate_visit_type(cls, v):
        if v not in VALID_VISIT_TYPES:
            raise ValueError(f"visit_type must be one of {VALID_VISIT_TYPES}")
        return v

    @field_validator("department")
    @classmethod
    def validate_department(cls, v):
        if v not in VALID_DEPARTMENTS:
            raise ValueError(f"department must be one of {VALID_DEPARTMENTS}")
        return v

    @field_validator("city")
    @classmethod
    def validate_city(cls, v):
        if v not in VALID_CITIES:
            raise ValueError(f"city must be one of {VALID_CITIES}")
        return v

    @field_validator("insurance_provider")
    @classmethod
    def validate_insurer(cls, v):
        if v not in VALID_INSURERS:
            raise ValueError(f"insurance_provider must be one of {VALID_INSURERS}")
        return v

    @model_validator(mode="after")
    def derive_log_and_ratio(self):
        """Compute derived features so the caller doesn't need to pre-compute them."""
        self.log_billed_amount    = float(np.log1p(self.billed_amount))
        self.log_approved_amount  = float(np.log1p(self.approved_amount))
        denom = self.approved_amount if self.approved_amount > 0 else None
        self.billed_to_approved_ratio = (
            float(self.billed_amount / denom) if denom else 0.0
        )
        # Cap ratio at a reasonable maximum (matches Phase 2 99th pct cap)
        self.billed_to_approved_ratio = min(self.billed_to_approved_ratio, 50.0)
        return self

    # These fields are auto-derived in the validator above
    log_billed_amount:         float = Field(default=0.0)
    log_approved_amount:       float = Field(default=0.0)
    billed_to_approved_ratio:  float = Field(default=0.0)


class ClaimResponse(BaseModel):
    request_id:       str
    prediction:       str
    confidence:       float
    probabilities:    Dict[str, float]
    revenue_alert:    bool          # True when prediction is "Rejected"
    model_version:    str
    latency_ms:       float
    input_hash:       str


# ── Health ─────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status:        str
    model_version: str
    build_date:    str
    models_loaded: bool
    log_file:      str
    uptime_sec:    float


# =============================================================================
# FASTAPI APP
# =============================================================================
_start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup; nothing to release (joblib objects are in-memory)."""
    ModelRegistry.load()
    yield


app = FastAPI(
    title       = "Hospital Analytics API",
    description = "Risk classification and claim outcome prediction for hospital operations.",
    version     = MODEL_VERSION,
    lifespan    = lifespan,
)


# ── Middleware: log every request ─────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - t0) * 1000
    log.info("%s %s  →  %d  (%.1f ms)",
             request.method, request.url.path,
             response.status_code, elapsed)
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs."},
    )


# =============================================================================
# ENDPOINTS
# =============================================================================

# ── GET /health ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health():
    """Liveness + readiness check. Returns 503 if models are not loaded."""
    if not ModelRegistry.ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet.",
        )
    return HealthResponse(
        status        = "ok",
        model_version = MODEL_VERSION,
        build_date    = BUILD_DATE,
        models_loaded = True,
        log_file      = str(LOG_PATH),
        uptime_sec    = round(time.time() - _start_time, 1),
    )


# ── POST /predict/risk ────────────────────────────────────────────────────────
@app.post("/predict/risk", response_model=RiskResponse, tags=["Predictions"])
def predict_risk(payload: RiskRequest):
    """
    Predict visit risk level (Low / Medium / High).

    Rules
    -----
    - No billing fields accepted — leakage prevention enforced at API level.
    - visit_quarter must be consistent with visit_month.
    - Returns class probabilities and the SHA-256 hash of the input.
    """
    if not ModelRegistry.ready():
        raise HTTPException(status_code=503, detail="Model not ready.")

    t0         = time.perf_counter()
    request_id = str(uuid.uuid4())
    raw_dict   = payload.model_dump()
    in_hash    = feature_hash(raw_dict)

    # Build ordered feature DataFrame
    row = pd.DataFrame([{f: raw_dict[f] for f in RISK_FEATURES}])

    try:
        proba_arr  = ModelRegistry.risk_model.predict_proba(row)[0]
        pred_class = RISK_CLASSES[int(np.argmax(proba_arr))]
        confidence = float(np.max(proba_arr))
        proba_dict = {c: round(float(p), 4)
                      for c, p in zip(RISK_CLASSES, proba_arr)}
    except Exception as exc:
        log.error("Risk inference failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    latency = (time.perf_counter() - t0) * 1000

    audit_log(
        request_id    = request_id,
        endpoint      = "/predict/risk",
        model_version = MODEL_VERSION,
        input_hash    = in_hash,
        prediction    = pred_class,
        probabilities = proba_dict,
        latency_ms    = latency,
    )

    return RiskResponse(
        request_id    = request_id,
        prediction    = pred_class,
        confidence    = round(confidence, 4),
        probabilities = proba_dict,
        model_version = MODEL_VERSION,
        latency_ms    = round(latency, 2),
        input_hash    = in_hash,
    )


# ── POST /predict/claim ────────────────────────────────────────────────────────
@app.post("/predict/claim", response_model=ClaimResponse, tags=["Predictions"])
def predict_claim(payload: ClaimRequest):
    """
    Predict insurance claim outcome (Paid / Pending / Rejected).

    Notes
    -----
    - `log_billed_amount`, `log_approved_amount`, `billed_to_approved_ratio`
      are derived automatically — do NOT pass them; they will be overwritten.
    - `revenue_alert=true` in the response means the model predicts Rejected.
    """
    if not ModelRegistry.ready():
        raise HTTPException(status_code=503, detail="Model not ready.")

    t0         = time.perf_counter()
    request_id = str(uuid.uuid4())
    raw_dict   = payload.model_dump()
    in_hash    = feature_hash(raw_dict)

    row = pd.DataFrame([{f: raw_dict[f] for f in CLAIM_FEATURES}])

    try:
        proba_arr  = ModelRegistry.claim_model.predict_proba(row)[0]
        pred_class = CLAIM_CLASSES[int(np.argmax(proba_arr))]
        confidence = float(np.max(proba_arr))
        proba_dict = {c: round(float(p), 4)
                      for c, p in zip(CLAIM_CLASSES, proba_arr)}
    except Exception as exc:
        log.error("Claim inference failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    latency       = (time.perf_counter() - t0) * 1000
    revenue_alert = pred_class == "Rejected"

    audit_log(
        request_id    = request_id,
        endpoint      = "/predict/claim",
        model_version = MODEL_VERSION,
        input_hash    = in_hash,
        prediction    = pred_class,
        probabilities = proba_dict,
        latency_ms    = latency,
        extra         = {"revenue_alert": revenue_alert},
    )

    if revenue_alert:
        log.warning("REVENUE ALERT  request_id=%s  input_hash=%s",
                    request_id, in_hash)

    return ClaimResponse(
        request_id    = request_id,
        prediction    = pred_class,
        confidence    = round(confidence, 4),
        probabilities = proba_dict,
        revenue_alert = revenue_alert,
        model_version = MODEL_VERSION,
        latency_ms    = round(latency, 2),
        input_hash    = in_hash,
    )


# ── GET /audit/recent  (operational convenience) ─────────────────────────────
@app.get("/audit/recent", tags=["Operations"])
def recent_audit(n: int = 10):
    """Return the last N prediction log entries."""
    if not LOG_PATH.exists():
        return {"records": []}
    with open(LOG_PATH, encoding="utf-8") as f:
        lines = f.readlines()
    records = [json.loads(l) for l in lines[-n:] if l.strip()]
    return {"count": len(records), "records": records}


# =============================================================================
# LOCAL DEV ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False, log_level="info")
