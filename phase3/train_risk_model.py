"""
=============================================================================
HOSPITAL ANALYTICS CAPSTONE — PHASE 3 : MODEL A — VISIT RISK CLASSIFICATION
=============================================================================
Target   : risk_score  (Low / Medium / High)
Features : patient demographics + visit features  — NO billing data (leakage)
Split    : time-based on visit_date  —  earliest 80% train | latest 20% test
Models   : (1) Logistic Regression  [baseline]
           (2) Random Forest         [advanced]
           (3) GridSearchCV on RF    [tuned]
Artifacts: models/risk_model.pkl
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
from sklearn.preprocessing      import StandardScaler, OrdinalEncoder, LabelEncoder
from sklearn.linear_model       import LogisticRegression
from sklearn.ensemble           import RandomForestClassifier
from sklearn.model_selection    import GridSearchCV, cross_val_score
from sklearn.metrics            import (classification_report, confusion_matrix,
                                        ConfusionMatrixDisplay, f1_score)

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
TARGET = "risk_score"

# Strictly NO billing columns — leakage prevention
NUMERIC_FEATURES = [
    "age",
    "chronic_flag",
    "length_of_stay_hours",
    "visit_frequency",
    "avg_los_per_patient",
    "days_since_registration",
    "visit_month",
    "visit_quarter",
]

CATEGORICAL_FEATURES = [
    "gender",
    "city",
    "insurance_provider",
    "department",
    "visit_type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Target class order (for consistent label encoding)
CLASS_ORDER = ["Low", "Medium", "High"]


# =============================================================================
# DATA LOADING & TIME-BASED SPLIT
# =============================================================================
def load_and_split(csv_path: str):
    log.info("Loading model_table.csv …")
    df = pd.read_csv(csv_path, parse_dates=["visit_date"])

    # Drop rows where target is missing
    df = df.dropna(subset=[TARGET])

    # Time-based split: sort ascending by visit_date
    df = df.sort_values("visit_date").reset_index(drop=True)
    split_idx = int(len(df) * 0.80)
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()

    log.info("Train size : %d  (%s → %s)",
             len(train), train["visit_date"].min().date(),
             train["visit_date"].max().date())
    log.info("Test  size : %d  (%s → %s)",
             len(test),  test["visit_date"].min().date(),
             test["visit_date"].max().date())

    # Class distribution check
    print("\nClass distribution — train:")
    print(train[TARGET].value_counts().to_string())
    print("\nClass distribution — test:")
    print(test[TARGET].value_counts().to_string())

    X_train = train[ALL_FEATURES]
    X_test  = test[ALL_FEATURES]
    y_train = train[TARGET]
    y_test  = test[TARGET]

    return X_train, X_test, y_train, y_test


# =============================================================================
# PREPROCESSING PIPELINE
# =============================================================================
def build_preprocessor():
    """
    ColumnTransformer:
      - Numeric  : StandardScaler
      - Categoric: OrdinalEncoder  (handles unseen with 'use_encoded_value')
    """
    numeric_pipe = Pipeline([
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("enc", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipe,  NUMERIC_FEATURES),
        ("cat", cat_pipe,      CATEGORICAL_FEATURES),
    ], remainder="drop")
    return preprocessor


# =============================================================================
# MODEL 1 — LOGISTIC REGRESSION BASELINE
# =============================================================================
def train_logistic(X_train, y_train, preprocessor):
    log.info("Training Logistic Regression baseline …")
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(
            max_iter     = 1000,
            class_weight = "balanced",   # handles class imbalance
            solver       = "lbfgs",
            random_state = 42,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# =============================================================================
# MODEL 2 — RANDOM FOREST (ADVANCED)
# =============================================================================
def train_random_forest(X_train, y_train, preprocessor):
    log.info("Training Random Forest …")
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators  = 300,
            max_depth     = 15,
            min_samples_leaf = 5,
            class_weight  = "balanced",
            random_state  = 42,
            n_jobs        = -1,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# =============================================================================
# MODEL 3 — GRIDSEARCHCV TUNED RANDOM FOREST
# =============================================================================
def train_tuned_rf(X_train, y_train, preprocessor):
    log.info("Running GridSearchCV on Random Forest (this may take ~60 s) …")
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            class_weight = "balanced",
            random_state = 42,
            n_jobs       = -1,
        )),
    ])
    param_grid = {
        "clf__n_estimators" : [200, 300],
        "clf__max_depth"    : [10, 15, 20],
        "clf__min_samples_leaf": [3, 5],
    }
    grid = GridSearchCV(
        pipe, param_grid,
        cv      = 3,
        scoring = "f1_macro",
        n_jobs  = -1,
        verbose = 0,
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
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=CLASS_ORDER)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {label}", fontweight="bold")
    plt.tight_layout()
    fname = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
    fpath = os.path.join(PLOT_DIR, f"risk_cm_{fname}.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Confusion matrix saved: %s", fpath)

    return f1_score(y_test, y_pred, average="macro", zero_division=0)


# =============================================================================
# FEATURE IMPORTANCE PLOT
# =============================================================================
def plot_feature_importance(model_pipe, label: str):
    clf = model_pipe.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return

    feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    importances   = clf.feature_importances_
    fi_df = pd.DataFrame({
        "feature"   : feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(fi_df["feature"], fi_df["importance"],
                   color=sns.color_palette("muted", len(fi_df)))
    ax.set_title(f"Feature Importances — {label}", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fname = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
    fpath = os.path.join(PLOT_DIR, f"risk_fi_{fname}.png")
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Feature importance plot saved: %s", fpath)


# =============================================================================
# SAVE ARTIFACTS
# =============================================================================
def save_artifacts(best_model, best_params: dict, f1_scores: dict):
    # Save model
    model_path = os.path.join(MODELS_DIR, "risk_model.pkl")
    joblib.dump(best_model, model_path)
    log.info("Saved risk_model.pkl → %s", model_path)

    # Save feature schema (used by Phase 5 API + Phase 6 drift detection)
    schema = {
        "model_name"    : "risk_model",
        "target"        : TARGET,
        "classes"       : CLASS_ORDER,
        "numeric_features"     : NUMERIC_FEATURES,
        "categorical_features" : CATEGORICAL_FEATURES,
        "all_features"         : ALL_FEATURES,
        "split_strategy": "time-based on visit_date (80% train / 20% test)",
        "class_weight"  : "balanced",
        "best_params"   : best_params,
        "eval_f1_macro" : f1_scores,
        "leakage_note"  : "No billing columns used — leakage prevented",
    }
    schema_path = os.path.join(MODELS_DIR, "risk_feature_schema.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    log.info("Saved risk_feature_schema.json → %s", schema_path)

    return model_path


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "=" * 68)
    print("  PHASE 3 — MODEL A: VISIT RISK CLASSIFICATION")
    print("=" * 68)

    # 1. Load & split
    X_train, X_test, y_train, y_test = load_and_split(MODEL_CSV)

    # 2. Build preprocessor (fresh instance per model to avoid refitting issues)
    pre1 = build_preprocessor()
    pre2 = build_preprocessor()
    pre3 = build_preprocessor()

    # 3. Train all three models
    lr_model  = train_logistic(X_train, y_train, pre1)
    rf_model  = train_random_forest(X_train, y_train, pre2)
    tuned_rf, best_params = train_tuned_rf(X_train, y_train, pre3)

    # 4. Evaluate
    f1_scores = {}
    f1_scores["logistic_regression"]   = evaluate(lr_model,  X_test, y_test, "Logistic Regression")
    f1_scores["random_forest"]         = evaluate(rf_model,  X_test, y_test, "Random Forest")
    f1_scores["random_forest_tuned"]   = evaluate(tuned_rf,  X_test, y_test, "Random Forest (Tuned)")

    # 5. Feature importance (RF)
    plot_feature_importance(rf_model,  "Random Forest")
    plot_feature_importance(tuned_rf,  "Random Forest Tuned")

    # 6. Pick best model (highest macro F1 on test)
    best_name  = max(f1_scores, key=f1_scores.get)
    best_model = {"logistic_regression": lr_model,
                  "random_forest"      : rf_model,
                  "random_forest_tuned": tuned_rf}[best_name]

    print(f"\n  >> Best model : {best_name}  (macro F1 = {f1_scores[best_name]:.4f})")

    # 7. Save artifacts
    save_artifacts(best_model, best_params, f1_scores)

    print("\n" + "=" * 68)
    print("  Model A training complete.")
    print(f"  Artifact : models/risk_model.pkl")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
