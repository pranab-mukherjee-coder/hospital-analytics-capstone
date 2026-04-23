"""
Smoke-test for the Hospital Analytics API.
Starts uvicorn in a subprocess, fires test requests, verifies responses.
"""
import subprocess, sys, io, time, json, os, signal
import urllib.request, urllib.error
from pathlib import Path

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
PY       = str(BASE_DIR / "venv" / "Scripts" / "python.exe")
APP_MOD  = "phase5.app:app"
PORT     = 8001   # use 8001 so we don't collide with any running server

PASSED = 0
FAILED = 0

def check(label, condition, detail=""):
    global PASSED, FAILED
    if condition:
        print(f"  [PASS]  {label}")
        PASSED += 1
    else:
        print(f"  [FAIL]  {label}  {detail}")
        FAILED += 1

def get(path):
    url = f"http://127.0.0.1:{PORT}{path}"
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())

def post(path, payload):
    url  = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(url, data=data,
                                   headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read()), r.status
    except urllib.error.HTTPError as e:
        return json.loads(e.read()), e.code

def wait_ready(max_wait=30):
    for _ in range(max_wait * 2):
        try:
            get("/health")
            return True
        except Exception:
            time.sleep(0.5)
    return False

# ── Sample payloads ──────────────────────────────────────────────────────────
RISK_OK = {
    "age": 65, "chronic_flag": 1,
    "length_of_stay_hours": 36.0, "visit_frequency": 5,
    "avg_los_per_patient": 28.0, "days_since_registration": 600,
    "visit_month": 11, "visit_quarter": 4,
    "gender": "M", "city": "Delhi",
    "insurance_provider": "SecureLife",
    "department": "ICU", "visit_type": "ICU",
}

RISK_LOW = {
    "age": 25, "chronic_flag": 0,
    "length_of_stay_hours": 1.5, "visit_frequency": 1,
    "avg_los_per_patient": 1.5, "days_since_registration": 30,
    "visit_month": 6, "visit_quarter": 2,
    "gender": "F", "city": "Pune",
    "insurance_provider": "CareOne",
    "department": "General", "visit_type": "OPD",
}

CLAIM_OK = {
    "billed_amount": 48000.0, "approved_amount": 0.0,
    "payment_days": 40.0, "length_of_stay_hours": 60.0,
    "visit_frequency": 7, "provider_rejection_rate": 0.157,
    "age": 68, "chronic_flag": 1, "days_since_registration": 900,
    "visit_month": 3, "visit_quarter": 1, "risk_score_encoded": 2,
    "department": "Cardiology", "insurance_provider": "SecureLife",
    "visit_type": "ICU", "gender": "M", "city": "Mumbai",
}

CLAIM_PAID = {
    "billed_amount": 12000.0, "approved_amount": 11800.0,
    "payment_days": 8.0, "length_of_stay_hours": 4.0,
    "visit_frequency": 2, "provider_rejection_rate": 0.07,
    "age": 30, "chronic_flag": 0, "days_since_registration": 90,
    "visit_month": 7, "visit_quarter": 3, "risk_score_encoded": 0,
    "department": "General", "insurance_provider": "HealthPlus",
    "visit_type": "OPD", "gender": "F", "city": "Bangalore",
}

RISK_BAD_QUARTER = {**RISK_OK, "visit_month": 3, "visit_quarter": 2}   # Q1 expected

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  PHASE 5 — API SMOKE TESTS")
    print("=" * 60)

    # Start server
    env  = os.environ.copy()
    env["PYTHONPATH"] = str(BASE_DIR)
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", APP_MOD, "--host", "127.0.0.1",
         "--port", str(PORT), "--log-level", "warning"],
        env=env, cwd=str(BASE_DIR),
    )

    print(f"\n  Starting server on port {PORT} …", end=" ", flush=True)
    if not wait_ready():
        print("TIMEOUT")
        proc.terminate()
        sys.exit(1)
    print("READY\n")

    try:
        # ── /health ──────────────────────────────────────────────────────────
        h = get("/health")
        check("/health returns ok",          h.get("status") == "ok")
        check("/health models_loaded=true",  h.get("models_loaded") is True)
        check("/health has model_version",   "model_version" in h)

        # ── /predict/risk ────────────────────────────────────────────────────
        r1, code1 = post("/predict/risk", RISK_OK)
        check("/predict/risk  HTTP 200",          code1 == 200,        str(r1))
        check("/predict/risk  has prediction",    "prediction" in r1,  str(r1))
        check("/predict/risk  prediction valid",
              r1.get("prediction") in {"Low","Medium","High"}, str(r1))
        check("/predict/risk  has probabilities", "probabilities" in r1)
        check("/predict/risk  prob keys correct",
              set(r1["probabilities"]) == {"Low","Medium","High"})
        check("/predict/risk  prob sums to ~1",
              abs(sum(r1["probabilities"].values()) - 1.0) < 0.01)
        check("/predict/risk  has input_hash",    "input_hash" in r1)
        check("/predict/risk  has latency_ms",    "latency_ms" in r1)
        check("/predict/risk  has request_id",    "request_id" in r1)

        # Low-risk patient
        r2, code2 = post("/predict/risk", RISK_LOW)
        check("/predict/risk low patient HTTP 200", code2 == 200)

        # Validation error — bad quarter/month
        r3, code3 = post("/predict/risk", RISK_BAD_QUARTER)
        check("/predict/risk  bad quarter → 422", code3 == 422, str(r3))

        # ── /predict/claim ───────────────────────────────────────────────────
        c1, ccode1 = post("/predict/claim", CLAIM_OK)
        check("/predict/claim  HTTP 200",            ccode1 == 200, str(c1))
        check("/predict/claim  has prediction",       "prediction" in c1)
        check("/predict/claim  prediction valid",
              c1.get("prediction") in {"Paid","Pending","Rejected"})
        check("/predict/claim  has revenue_alert",    "revenue_alert" in c1)
        check("/predict/claim  revenue_alert is bool",
              isinstance(c1.get("revenue_alert"), bool))
        check("/predict/claim  prob keys correct",
              set(c1.get("probabilities", {})) == {"Paid","Pending","Rejected"})

        c2, ccode2 = post("/predict/claim", CLAIM_PAID)
        check("/predict/claim likely-paid HTTP 200", ccode2 == 200)

        # ── /audit/recent ─────────────────────────────────────────────────────
        a = get("/audit/recent?n=5")
        check("/audit/recent  has records key",  "records" in a)
        check("/audit/recent  records is list",  isinstance(a["records"], list))
        check("/audit/recent  records non-empty", len(a["records"]) > 0)

    finally:
        proc.terminate()
        proc.wait()

    print(f"\n{'='*60}")
    print(f"  Results: {PASSED} passed, {FAILED} failed")
    print(f"{'='*60}\n")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
