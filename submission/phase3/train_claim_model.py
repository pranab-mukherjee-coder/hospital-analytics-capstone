"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 3 : MODEL B — CLAIM OUTCOME CLASSIFICATION
=============================================================================
Target   : claim_status  (Paid / Pending / Rejected)
Features : financial + operational (billing + visit features)
Split    : time-based on billing_date — earliest 80% train | latest 20% test
Imbalance: class_weight='balanced'  +  SMOTE on training set
Models   : (1) Logistic Regression  [baseline]
           (2) Random Forest         [advanced]
           (3) GridSearchCV on RF    [tuned]
Artifacts: models/claim_model.pkl
           models/feature_schema.json  (combined A+B schema)
=============================================================================
"""

import os, sys, io, json, logging, warnings
import numpy  as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline           import Pipeline
from sklearn.compose            import ColumnTransformer
from sklearn.preprocessing      import StandardScaler, OrdinalEncoder
from sklearn.linear_model       import LogisticRegression
from sklearn.ensemble           import RandomForestClassifier
from sklearn.model_selection    import GridSearchCV
from sklearn.metrics            import (classification_report, confusion_matrix,
                                        ConfusionMatrixDisplay, f1_score)
from imblearn.over_sampling     import SMOTE
from imblearn.pipeline          import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CSV  = os.path.join(BASE_DIR, "phase2", "model_table.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR   = os.path.join(BASE_DIR, "outputs", "model_plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,   exist_ok=True)

# ── Feature configuration ────────────────────────────────────────────────────
TARGET = "claim_status"

NUMERIC_FEATURES = [
    "billed_amount",
    "approved_amount",
    "payment_days",
    "log_billed_amount",
    "log_approved_amount",
    "billed_to_approved_ratio",
    "length_of_stay_hours",
    "visit_frequency",
    "provider_rejection_rate",
    "age",
    "chronic_flag",
    "days_since_registration",
    "visit_month",
    "visit_quarter",
    "risk_score_encoded",
]

CATEGORICAL_FEATURES = [
    "department",
    "insurance_provider",
    "visit_type",
    "gender",
    "city",
]

ALL_FEATURES  = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CLASS_ORDER   = ["Paid", "Pending", "Rejected"]


# =============================================================================
# DATA LOADING & TIME-BASED SPLIT
# =============================================================================
def load_and_split(csv_path: str):
    log.info("Loading model_table.csv …")
    df = pd.read_csv(csv_path, parse_dates=["billing_date", "visit_date"])

    # Drop rows without a billing record or target
    df = df.dropna(subset=[TARGET, "billing_date"])

    # Time-based split by billing_date
    df = df.sort_values("billing_date").reset_index(drop=True)
    split_idx = int(len(df) * 0.80)
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()

    log.info("Train size : %d  (%s → %s)",
             len(train), str(train["billing_date"].min().date()),
             str(train["billing_date"].max().date()))
    log.info("Test  size : %d  (%s → %s)",
             len(test),  str(test["billing_date"].min().date()),
             str(test["billing_date"].max().date()))

    # Class distribution
    print("\nClass distribution — train:")
    print(train[TARGET].value_counts().to_string())
    imb = train[TARGET].value_counts()
    print(f"  Imbalance ratio (majority/minority): "
          f"{imb.max() / imb.min():.2f}x")
    print("\nClass distribution — test:")
    print(test[TARGET].value_counts().to_string())

    X_train = train[ALL_FEATURES]
    X_test  = test[ALL_FEATURES]
    y_train = train[TARGET]
    y_test  = test[TARGET]

    return X_train, X_test, y_train, y_test, train, test


# =============================================================================
# PREPROCESSING PIPELINE
# =============================================================================
def build_preprocessor():
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe     = Pipeline([
        ("enc", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe,  NUMERIC_FEATURES),
        ("cat", cat_pipe,      CATEGORICAL_FEATURES),
    ], remainder="drop")


# =============================================================================
# MODEL 1 — LOGISTIC REGRESSION BASELINE
# =============================================================================
def train_logistic(X_train, y_train, preprocessor):
    log.info("Training Logistic Regression baseline …")
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(
            max_iter     = 1000,
            class_weight = "balanced",
            solver       = "lbfgs",
            random_state = 42,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# =============================================================================
# MODEL 2 — RANDOM FOREST WITH SMOTE
# =============================================================================
def train_random_forest_smote(X_train, y_train, preprocessor):
    """
    SMOTE is applied INSIDE the imbalanced-learn Pipeline so it only operates
    on the training fold — never on validation or test data.
    """
    log.info("Training Random Forest + SMOTE …")
    pipe = ImbPipeline([
        ("pre",   preprocessor),
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf",   RandomForestClassifier(
            n_estimators     = 300,
            max_depth        = 15,
            min_samples_leaf = 5,
            class_weight     = "balanced",
            random_state     = 42,
            n_jobs           = -1,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# =============================================================================
# MODEL 3 — GRIDSEARCHCV TUNED RANDOM FOREST (no SMOTE for speed)
# =============================================================================
def train_tuned_rf(X_train, y_train, preprocessor):
    log.info("Running GridSearchCV on Random Forest …")
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            class_weight = "balanced",
            random_state = 42,
            n_jobs       = -1,
        )),
    ])
    param_grid = {
        "clf__n_estimators"   : [200, 300],
        "clf__max_depth"      : [10, 15, 20],
        "clf__min_samples_leaf": [3, 5],
    }
    grid = GridSearchCV(
        pipe, param_grid,
        cv=3, scoring="f1_macro",
        n_jobs=-1, verbose=0,
    )
    grid.fit(X_train, y_train)
    log.info("Best params : %s", grid.best_params_)
    log.info("Best CV F1  : %.4f", grid.best_score_)
    return grid.best_estimator_, grid.best_params_


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate(model, X_test, y_test, label: str):
    y_pred = model.predict(X_test)

    print(f"\n{'='*60}")
    print(f"  EVALUATION — {label}")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred,
                                 target_names=CLASS_ORDER,
                                 zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm,
                           display_labels=CLASS_ORDER).plot(ax=ax, cmap="Oranges")
    ax.set_title(f"Confusion Matrix — {label}", fontweight="bold")
    plt.tight_layout()
    fname = label.lower().replace(" ", "_").replace("(","").replace(")","").replace("+","")
    fpath = os.path.join(PLOT_DIR, f"claim_cm_{fname}.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()

    macro_f1    = f1_score(y_test, y_pred, average="macro",    zero_division=0)
    rejected_f1 = f1_score(y_test, y_pred, labels=["Rejected"],
                           average="macro", zero_division=0)
    log.info("%s  |  macro F1=%.4f  |  Rejected recall F1=%.4f",
             label, macro_f1, rejected_f1)
    return macro_f1, rejected_f1


# =============================================================================
# FEATURE IMPORTANCE PLOT
# =============================================================================
def plot_feature_importance(model_pipe, label: str):
    # Handle both sklearn Pipeline and imblearn Pipeline
    clf = model_pipe.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return
    fi_df = pd.DataFrame({
        "feature"   : ALL_FEATURES,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(fi_df["feature"], fi_df["importance"],
            color=sns.color_palette("muted", len(fi_df)))
    ax.set_title(f"Feature Importances — {label}", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fname = label.lower().replace(" ", "_").replace("(","").replace(")","").replace("+","")
    fpath = os.path.join(PLOT_DIR, f"claim_fi_{fname}.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Feature importance saved: %s", fpath)


# =============================================================================
# SAVE ARTIFACTS
# =============================================================================
def save_artifacts(best_model, best_params: dict, f1_scores: dict):
    # Save claim model
    claim_path = os.path.join(MODELS_DIR, "claim_model.pkl")
    joblib.dump(best_model, claim_path)
    log.info("Saved claim_model.pkl → %s", claim_path)

    # Save combined feature_schema.json (A + B) for Phase 5 API
    risk_schema_path = os.path.join(MODELS_DIR, "risk_feature_schema.json")
    risk_schema = {}
    if os.path.exists(risk_schema_path):
        with open(risk_schema_path) as f:
            risk_schema = json.load(f)

    schema = {
        "schema_version"   : "1.0",
        "created_at"       : pd.Timestamp.now().isoformat(),
        "model_A_risk": {
            "model_name"           : "risk_model",
            "artifact"             : "models/risk_model.pkl",
            "target"               : "risk_score",
            "classes"              : ["Low", "Medium", "High"],
            "numeric_features"     : risk_schema.get("numeric_features", []),
            "categorical_features" : risk_schema.get("categorical_features", []),
            "all_features"         : risk_schema.get("all_features", []),
            "split_strategy"       : "time-based on visit_date (80/20)",
            "leakage_note"         : "No billing columns used",
            "eval_f1_macro"        : risk_schema.get("eval_f1_macro", {}),
        },
        "model_B_claim": {
            "model_name"           : "claim_model",
            "artifact"             : "models/claim_model.pkl",
            "target"               : "claim_status",
            "classes"              : CLASS_ORDER,
            "numeric_features"     : NUMERIC_FEATURES,
            "categorical_features" : CATEGORICAL_FEATURES,
            "all_features"         : ALL_FEATURES,
            "split_strategy"       : "time-based on billing_date (80/20)",
            "imbalance_strategy"   : "class_weight=balanced + SMOTE",
            "best_params"          : best_params,
            "eval_f1_macro"        : {k: round(v[0], 4) for k, v in f1_scores.items()},
            "eval_rejected_f1"     : {k: round(v[1], 4) for k, v in f1_scores.items()},
        },
    }

    schema_path = os.path.join(MODELS_DIR, "feature_schema.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    log.info("Saved feature_schema.json → %s", schema_path)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "=" * 68)
    print("  PHASE 3 — MODEL B: CLAIM OUTCOME CLASSIFICATION")
    print("=" * 68)

    # 1. Load & split
    X_train, X_test, y_train, y_test, train_df, test_df = load_and_split(MODEL_CSV)

    # 2. Build preprocessors (separate instances for each model)
    pre1 = build_preprocessor()
    pre2 = build_preprocessor()
    pre3 = build_preprocessor()

    # 3. Train
    lr_model  = train_logistic(X_train, y_train, pre1)
    rf_smote  = train_random_forest_smote(X_train, y_train, pre2)
    tuned_rf, best_params = train_tuned_rf(X_train, y_train, pre3)

    # 4. Evaluate — store (macro_f1, rejected_f1)
    f1_scores = {}
    f1_scores["logistic_regression"]       = evaluate(lr_model, X_test, y_test,
                                                       "Logistic Regression")
    f1_scores["random_forest_smote"]       = evaluate(rf_smote, X_test, y_test,
                                                       "Random Forest + SMOTE")
    f1_scores["random_forest_tuned"]       = evaluate(tuned_rf, X_test, y_test,
                                                       "Random Forest (Tuned)")

    # 5. Feature importance
    plot_feature_importance(rf_smote, "Random Forest + SMOTE")
    plot_feature_importance(tuned_rf, "Random Forest Tuned")

    # 6. Pick best by macro F1
    best_name  = max(f1_scores, key=lambda k: f1_scores[k][0])
    best_model = {"logistic_regression"   : lr_model,
                  "random_forest_smote"   : rf_smote,
                  "random_forest_tuned"   : tuned_rf}[best_name]

    print(f"\n  >> Best model : {best_name}")
    print(f"     Macro F1        = {f1_scores[best_name][0]:.4f}")
    print(f"     Rejected class F1 = {f1_scores[best_name][1]:.4f}")

    # 7. Save artifacts
    save_artifacts(best_model, best_params, f1_scores)

    print("\n" + "=" * 68)
    print("  Model B training complete.")
    print(f"  Artifact : models/claim_model.pkl")
    print(f"  Schema   : models/feature_schema.json")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
