"""Reproducible pre-pitch purchase modeling for the IST 687 portfolio rebuild.

Reads the adjacent ourdata.csv and writes aggregate metrics only. No customer-level
rows are exported. This is a new analysis artifact; original coursework is untouched.
"""

# 1. Configuration
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ourdata.csv"
RESULTS_PATH = BASE_DIR.parent / "results" / "Vacation_Package_Portfolio_Rebuild_Results.json"
TARGET = "ProdTaken_X"
ID_COLUMN = "CustomerID"
RANDOM_SEED = 687
TEST_SIZE = 0.20
CV_FOLDS = 5

# 2. Data loading
def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Expected source dataset beside this script: {path}")
    return pd.read_csv(path)


# 3. Data validation
def validate_data(df: pd.DataFrame) -> None:
    required = {
        TARGET, ID_COLUMN, "CityTier_X", "NumberOfTrips_X", "OwnCar_X",
        "PreferredPropertyStar_X", "Age_X", "MonthlyIncome_X",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")
    if df.empty:
        raise ValueError("Dataset contains no rows.")
    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values; no rows are silently dropped.")
    target_values = set(pd.to_numeric(df[TARGET], errors="raise").unique().tolist())
    if target_values != {0, 1}:
        raise ValueError(f"Expected binary target values {{0, 1}}, got {target_values}.")
    if df[ID_COLUMN].isna().any() or df[ID_COLUMN].duplicated().any():
        raise ValueError("CustomerID must be present and unique for customer-level splitting.")
    for col in ["CityTier_X", "NumberOfTrips_X", "OwnCar_X", "PreferredPropertyStar_X", "Age_X", "MonthlyIncome_X"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Expected numeric/coded-numeric source column: {col}")


# 4. Exploratory checks
def exploratory_checks(df: pd.DataFrame) -> dict:
    target_counts = df[TARGET].astype(int).value_counts().sort_index()
    missing_by_feature = {str(k): int(v) for k, v in df.isna().sum().items() if v}
    duplicate_rows = int(df.duplicated().sum())
    designation_product_equalities = []
    pairs = [
        ("DesignationExecutive_X", "ProductPitchedBasic_X"),
        ("DesignationVP_X", "ProductPitchedKing_X"),
        ("DesignationManager_X", "ProductPitchedDeluxe_X"),
        ("DesignationAVP_X", "ProductPitchedSuperDeluxe_X"),
    ]
    for left, right in pairs:
        if left in df.columns and right in df.columns:
            designation_product_equalities.append({
                "columns": [left, right],
                "exactly_equal_for_all_rows": bool(df[left].equals(df[right])),
            })
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_proportions": {str(k): float(v / len(df)) for k, v in target_counts.items()},
        "missing_counts_nonzero_only": missing_by_feature,
        "duplicate_full_rows": duplicate_rows,
        "unique_customer_ids": int(df[ID_COLUMN].nunique()),
        "designation_product_exact_equalities_checked": designation_product_equalities,
    }


# 5. Feature-set definitions
MODEL_FEATURES = {
    "Model A — Conservative Pre-Pitch": [
        "CityTier_X", "NumberOfTrips_X", "OwnCar_X", "PreferredPropertyStar_X",
    ],
    "Model B — Expanded Pre-Pitch": [
        "CityTier_X", "NumberOfTrips_X", "OwnCar_X", "PreferredPropertyStar_X",
        "Age_X", "MonthlyIncome_X",
    ],
}
CATEGORICAL_FEATURES = ["CityTier_X", "OwnCar_X", "PreferredPropertyStar_X"]
EXCLUDED_FEATURE_RATIONALE = {
    "CustomerID": "Identifier, not a customer attribute suitable for prediction; held only for split-disjointness checks.",
    "ProductPitched_*": "Product pitch is selected/known at or during the sales interaction and is outside the assumed pre-first-pitch information boundary.",
    "DurationOfPitch_X": "Interaction-duration information arises during/after a pitch.",
    "NumberOfFollowups_X": "Follow-up count is observed after initial contact/pitch activity.",
    "PitchSatisfactionScore_X": "Satisfaction with a pitch is observed during/after the pitch.",
    "Designation_*": "Excluded as requested; includes exact row-wise duplicates of several ProductPitched indicators, and designation timing is not established as pre-pitch.",
    "Passport_X": "Potentially sensitive/proxy-like, and its availability at the pre-pitch prediction point is unverified.",
    "TypeofContact_*": "Contact type may only be known once contact begins; its timing is not established as pre-pitch.",
    "NumberOfPersonVisiting_X": "May be collected during qualification/booking; pre-pitch availability is not established.",
    "NumberOfChildrenVisiting_X": "May be collected during qualification/booking; pre-pitch availability is not established.",
}

# 6. Train/test split
def make_split(df: pd.DataFrame):
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=df[TARGET].astype(int),
    )
    train_ids = set(df.iloc[train_idx][ID_COLUMN].tolist())
    test_ids = set(df.iloc[test_idx][ID_COLUMN].tolist())
    if train_ids & test_ids:
        raise RuntimeError("Customer-level split overlap detected.")
    return train_idx, test_idx


# 7. Preprocessing pipelines
def make_pipeline(model, features: list[str], scale_numeric: bool) -> Pipeline:
    numeric_features = [c for c in features if c not in CATEGORICAL_FEATURES]
    categorical_features = [c for c in features if c in CATEGORICAL_FEATURES]
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ], remainder="drop")
    return Pipeline([("preprocess", preprocess), ("model", model)])


# 8. Cross-validation/tuning
# Search uses training rows only; preprocessing is inside each CV pipeline fold.
def model_specs():
    return {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=RANDOM_SEED),
            {"model__C": [0.1, 1.0, 10.0]}, True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
            {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [10, 30]}, False,
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample", n_estimators=150,
                                   random_state=RANDOM_SEED, n_jobs=1),
            {"model__max_features": ["sqrt"], "model__min_samples_leaf": [2, 5, 10]}, False,
        ),
        "RBF SVM": (
            SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=RANDOM_SEED),
            {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.1]}, True,
        ),
    }


# 9. Model training
def fit_searches(df: pd.DataFrame, train_idx: np.ndarray):
    y_train = df.iloc[train_idx][TARGET].astype(int)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fitted = {}
    for feature_set_name, features in MODEL_FEATURES.items():
        X_train = df.iloc[train_idx][features]
        fitted[feature_set_name] = {}
        for model_name, (estimator, param_grid, scale_numeric) in model_specs().items():
            pipeline = make_pipeline(estimator, features, scale_numeric)
            search = GridSearchCV(
                pipeline, param_grid=param_grid, scoring="balanced_accuracy",
                cv=cv, refit=True, n_jobs=1, return_train_score=False,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            fitted[feature_set_name][model_name] = search
            print(f"Fitted {feature_set_name} / {model_name}; CV balanced accuracy={search.best_score_:.4f}")
    return fitted


# 10. Holdout evaluation
def evaluate_one(search, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    estimator = search.best_estimator_
    pred = estimator.predict(X_test)
    classification_cutoff = 0.5 if hasattr(estimator, "predict_proba") else 0.0
    classification_cutoff_type = "positive-class probability" if hasattr(estimator, "predict_proba") else "decision-function score"
    if hasattr(estimator, "predict_proba"):
        roc_scores = estimator.predict_proba(X_test)[:, 1]
        roc_score_method = "positive-class probability"
    else:
        roc_scores = estimator.decision_function(X_test)
        roc_score_method = "decision function"
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "recall_sensitivity": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "precision": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, roc_scores)),
        "roc_auc_score_method": roc_score_method,
        "confusion_matrix_labels_0_1": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "classification_cutoff": classification_cutoff,
        "classification_cutoff_type": classification_cutoff_type,
        "cv_best_balanced_accuracy_training_only": float(search.best_score_),
        "selected_parameters_training_cv_only": search.best_params_,
    }


# 11. Model comparison
# The test set is reported once for every prespecified model. It is not used to
# select features, tune parameters, or choose a production/operational winner.

# 12. Confusion matrices / ROC information
# Confusion matrices and ROC AUC are calculated from the same untouched holdout.

# 13. Feature interpretation
def train_fit_interpretation(search, model_name: str) -> dict:
    pipe = search.best_estimator_
    model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    if hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_)[0])
        label = "absolute logistic-regression coefficient; train-fitted representation"
    elif hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
        label = "tree impurity importance; train-fitted model, descriptive only"
    else:
        return {"method": "No simple coefficient/feature-importance interpretation for the RBF SVM.", "top_features": []}
    top_idx = np.argsort(values)[::-1][:10]
    return {
        "method": label,
        "top_features": [{"transformed_feature": names[i], "value": float(values[i])} for i in top_idx],
        "caveat": "Associational model summaries, not causal effects or operational targeting recommendations.",
    }


# 14. Limitations
LIMITATIONS = [
    "Prediction immediately before the first sales pitch is an analytical assumption; the supplied data has no timestamps or data-dictionary documentation to prove feature timing.",
    "The local CSV source lineage is not independently verified against cited external datasets.",
    "Age and MonthlyIncome are included only in the expanded sensitivity feature set; both may be sensitive or proxy variables. Do not use Model B to make operational targeting recommendations.",
    "Fairness is not established by these aggregate predictive metrics. No protected-group definitions, fairness evaluation, or deployment context are provided; descriptive subgroup review would be needed before any consequential use.",
    "A single stratified holdout and cross-validation do not establish causality, business ROI, deployment performance, or future generalization.",
    "Model B imputes Age_X and MonthlyIncome_X within the training-fold pipeline using the median; the held-out rows are transformed using imputation values learned without those rows.",
    "Model class weights and model-specific default classification cutoffs are fixed analysis choices; no operational threshold optimization is performed.",
]


# 15. Exported results
def main():
    df = load_data(DATA_PATH)
    validate_data(df)
    exploratory = exploratory_checks(df)
    train_idx, test_idx = make_split(df)
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)
    fitted = fit_searches(df, train_idx)

    rows = []
    feature_interpretations = {}
    for feature_set_name, model_searches in fitted.items():
        feature_interpretations[feature_set_name] = {}
        for model_name, search in model_searches.items():
            metrics = evaluate_one(search, test_df[MODEL_FEATURES[feature_set_name]], y_test)
            rows.append({"feature_set": feature_set_name, "model": model_name, **metrics})
            feature_interpretations[feature_set_name][model_name] = train_fit_interpretation(search, model_name)

    # Majority-class baseline is derived from TEST labels only.
    majority_class = int(y_test.value_counts().idxmax())
    baseline_pred = np.full(len(y_test), majority_class, dtype=int)
    baseline_cm = confusion_matrix(y_test, baseline_pred, labels=[0, 1])
    baseline_tn, baseline_fp, baseline_fn, baseline_tp = (int(v) for v in baseline_cm.ravel())
    majority_baseline = {
        "source": "test set labels only",
        "majority_class": majority_class,
        "test_rows": int(len(y_test)),
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "accuracy": float(accuracy_score(y_test, baseline_pred)),
        "confusion_matrix_labels_0_1": {"TN": baseline_tn, "FP": baseline_fp, "FN": baseline_fn, "TP": baseline_tp},
    }

    sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    payload = {
        "analysis_title": "Vacation Package Purchase Analysis — portfolio rebuild",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "filename": DATA_PATH.name,
            "sha256": sha256,
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "target": TARGET,
            "target_counts_all_rows": exploratory["target_counts"],
            "raw_customer_level_data_exported": False,
        },
        "configuration": {
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "cv": f"{CV_FOLDS}-fold StratifiedKFold(shuffle=True, random_state={RANDOM_SEED})",
            "cv_scoring": "balanced_accuracy",
            "classification_rules": "Probability cutoff 0.5 for Logistic Regression, Decision Tree, and Random Forest; RBF SVM predicts using decision-function score 0.",
            "split": "one customer-level stratified split reused across both feature sets and all models",
        },
        "split": {
            "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
            "train_test_customer_id_overlap": 0,
        },
        "exploratory_checks": exploratory,
        "feature_sets": MODEL_FEATURES,
        "model_b_missingness_and_preprocessing": {
            "Age_X_missing_rows": int(df["Age_X"].isna().sum()),
            "MonthlyIncome_X_missing_rows": int(df["MonthlyIncome_X"].isna().sum()),
            "method": "Median imputation for both numeric fields inside the training-fold preprocessing pipeline; final holdout transformed using values learned from training rows only.",
        },
        "excluded_variables_and_reasons": EXCLUDED_FEATURE_RATIONALE,
        "model_results": rows,
        "majority_class_baseline": majority_baseline,
        "train_fitted_feature_interpretation": feature_interpretations,
        "limitations": LIMITATIONS,
        "execution_environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== DATA AND SPLIT ===")
    print(f"Dataset: {DATA_PATH}")
    print(f"Rows/columns: {len(df)}/{df.shape[1]}; train/test: {len(train_idx)}/{len(test_idx)}")
    print(f"Full target counts: {exploratory['target_counts']}; test counts: {majority_baseline['test_class_counts']}")
    print(f"Test majority baseline: class {majority_class}, accuracy={majority_baseline['accuracy']:.4f}, confusion={majority_baseline['confusion_matrix_labels_0_1']}")
    print("\n=== HOLDOUT MODEL RESULTS ===")
    print(pd.DataFrame(rows)[[
        "feature_set", "model", "accuracy", "recall_sensitivity", "specificity",
        "precision", "f1", "balanced_accuracy", "roc_auc", "confusion_matrix_labels_0_1",
    ]].to_string(index=False))
    print(f"\nAggregate results written to: {RESULTS_PATH}")
    print("No customer-level records were exported. Test metrics are reported for all prespecified models; no winner selected.")


if __name__ == "__main__":
    main()















