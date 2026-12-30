"""Data preparation and model training for the Microcredit Repayment project.

The dashboard uses a deterministic stratified sample for quick interactive training.
Missing-value imputers are fitted inside each model pipeline, after the holdout split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DEFAULT_DATA_FILE = "Micro-credit-Data-file.csv"
DEFAULT_SAMPLE_SIZE = 25_000
RANDOM_STATE = 42


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create behavioural features without fitting statistics from the data."""
    data = frame.copy()
    if "pdate" in data.columns:
        data["pdate"] = pd.to_datetime(data["pdate"], errors="coerce")

    data["loan_recharge_ratio_30"] = data["amnt_loans30"] / (data["sumamnt_ma_rech30"] + 1)
    data["loan_recharge_ratio_90"] = data["amnt_loans90"] / (data["sumamnt_ma_rech90"] + 1)
    data["avg_recharge_30"] = data["sumamnt_ma_rech30"] / (data["cnt_ma_rech30"] + 1)
    data["avg_recharge_90"] = data["sumamnt_ma_rech90"] / (data["cnt_ma_rech90"] + 1)
    data["avg_loan_30"] = data["amnt_loans30"] / (data["cnt_loans30"] + 1)
    data["avg_loan_90"] = data["amnt_loans90"] / (data["cnt_loans90"] + 1)

    data["recharge_activity_ratio"] = data["cnt_ma_rech30"] / (data["cnt_ma_rech90"] + 1)
    data["loan_activity_ratio"] = data["cnt_loans30"] / (data["cnt_loans90"] + 1)

    # The 90-day window already includes the most recent 30 days.
    # Use the 90-day count directly instead of adding overlapping windows.
    data["total_recharge_frequency"] = data["cnt_ma_rech90"]
    data["total_loan_frequency"] = data["cnt_loans90"]

    data["avg_payback"] = (data["payback30"] + data["payback90"]) / 2
    data["payback_difference"] = data["payback90"] - data["payback30"]
    data["daily_decr_difference"] = data["daily_decr90"] - data["daily_decr30"]
    data["rental_difference"] = data["rental90"] - data["rental30"]

    if "pdate" in data.columns:
        data["transaction_month"] = data["pdate"].dt.month
        data["transaction_day"] = data["pdate"].dt.day
        data["transaction_weekday"] = data["pdate"].dt.dayofweek
        data["is_weekend"] = (data["transaction_weekday"] >= 5).astype(float)
    else:
        for col in ["transaction_month", "transaction_day", "transaction_weekday", "is_weekend"]:
            if col not in data:
                data[col] = np.nan

    data["aon_category"] = pd.cut(
        data["aon"], bins=[-np.inf, 180, 365, 730, np.inf],
        labels=["New", "Developing", "Established", "Long-term"],
    ).astype("object")
    data["recharge_activity_category"] = pd.cut(
        data["cnt_ma_rech30"], bins=[-1, 0, 2, 5, np.inf],
        labels=["None", "Low", "Moderate", "High"],
    ).astype("object")
    data["loan_activity_category"] = pd.cut(
        data["cnt_loans30"], bins=[-1, 0, 2, 5, np.inf],
        labels=["None", "Low", "Moderate", "High"],
    ).astype("object")
    return data


def _make_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    """Public preprocessing factory used by the notebook and dashboard."""
    return _make_preprocessor(X, scale_numeric=scale_numeric)


def load_and_clean_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the raw CSV and perform structural cleaning only."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path.name}. Place it beside app.py.")

    raw = pd.read_csv(path, low_memory=False)
    initial_shape = raw.shape
    missing_before = raw.isna().sum().sort_values(ascending=False)
    duplicates_in_source = int(raw.duplicated().sum())

    if "label" not in raw.columns:
        raise ValueError("The source CSV must contain the target column 'label'.")
    if "Unnamed: 0" in raw.columns:
        raw = raw.drop(columns=["Unnamed: 0"])
    if "pcircle" in raw.columns and raw["pcircle"].nunique(dropna=True) <= 1:
        raw = raw.drop(columns=["pcircle"])

    raw["pdate"] = pd.to_datetime(raw["pdate"], errors="coerce")
    raw["label"] = pd.to_numeric(raw["label"], errors="coerce")
    raw = raw.dropna(subset=["label"]).copy()
    raw["label"] = raw["label"].astype(int)
    raw = raw[raw["label"].isin([0, 1])].copy()
    duplicates_after_structural_cleanup = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().reset_index(drop=True)

    if raw.empty:
        raise ValueError("No valid labelled records remain after cleaning.")
    if raw["label"].nunique() != 2:
        raise ValueError("The target column 'label' must contain both 0 and 1.")

    info = {
        "initial_rows": int(initial_shape[0]),
        "initial_columns": int(initial_shape[1]),
        "clean_rows": int(len(raw)),
        "clean_columns": int(raw.shape[1]),
        "duplicates_in_source": duplicates_in_source,
        "duplicates_after_structural_cleanup": duplicates_after_structural_cleanup,
        "duplicates_after": int(raw.duplicated().sum()),
        "missing_before": missing_before[missing_before > 0].to_dict(),
        "missing_after": int(raw.isna().sum().sum()),
        "target_counts": raw["label"].value_counts().sort_index().to_dict(),
        "date_min": raw["pdate"].min(),
        "date_max": raw["pdate"].max(),
    }
    return raw, info


def calculate_threshold_metrics(
    y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_repaid": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "recall_repaid": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "f1_repaid": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "precision_default": float(precision_score(y_true, predictions, pos_label=0, zero_division=0)),
        "recall_default": float(recall_score(y_true, predictions, pos_label=0, zero_division=0)),
        "f1_default": float(f1_score(y_true, predictions, pos_label=0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predictions": predictions,
    }


def _probability_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "Log Loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "ROC-AUC": float(roc_auc_score(y_true, probabilities)),
        "PR-AUC": float(average_precision_score(y_true, probabilities)),
    }


def train_project(csv_path: str | Path, sample_size: int = DEFAULT_SAMPLE_SIZE) -> dict[str, Any]:
    """Train and evaluate classifiers on a deterministic, stratified sample."""
    raw, data_info = load_and_clean_data(csv_path)
    engineered = engineer_features(raw)

    target_distribution = (
        raw["label"].value_counts().rename(index={0: "Not repaid within 5 days", 1: "Repaid within 5 days"})
        .rename_axis("Repayment outcome").reset_index(name="Customers")
    )
    repayment_by_recharge = (
        engineered.groupby("recharge_activity_category", observed=True)["label"]
        .agg(repayment_rate="mean", customers="size").reset_index()
    )
    repayment_by_tenure = (
        engineered.groupby("aon_category", observed=True)["label"]
        .agg(repayment_rate="mean", customers="size").reset_index()
    )
    repayment_by_loan_activity = (
        engineered.groupby("loan_activity_category", observed=True)["label"]
        .agg(repayment_rate="mean", customers="size").reset_index()
    )
    month_summary = (
        engineered.groupby("transaction_month", dropna=True)["label"]
        .agg(repayment_rate="mean", customers="size").reset_index()
    )
    class_averages = (
        engineered.groupby("label")[[
            "aon", "daily_decr30", "daily_decr90", "rental30", "rental90",
            "cnt_ma_rech30", "cnt_ma_rech90", "cnt_loans30", "cnt_loans90",
            "payback30", "payback90",
        ]].mean().reset_index()
    )

    excluded = ["label", "msisdn", "pdate", "pcircle", "Unnamed: 0"]
    feature_columns = [col for col in engineered.columns if col not in excluded]
    model_frame = engineered[feature_columns + ["label"]].copy()
    X_all = model_frame[feature_columns]
    y_all = model_frame["label"].astype(int)

    sample_size = int(min(max(sample_size, 5_000), len(model_frame)))
    if sample_size < 5_000:
        raise ValueError("At least 5,000 labelled rows are required for this model comparison.")
    X_sample, _, y_sample, _ = train_test_split(
        X_all, y_all, train_size=sample_size, stratify=y_all, random_state=RANDOM_STATE,
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_sample, y_sample, test_size=0.20, stratify=y_sample, random_state=RANDOM_STATE,
    )

    candidates: dict[str, tuple[Any, bool]] = {
        "Logistic Regression": (LogisticRegression(max_iter=300, class_weight="balanced", random_state=RANDOM_STATE), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestClassifier(n_estimators=30, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), False),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=30, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), False),
        "Hist Gradient Boosting": (HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=31, random_state=RANDOM_STATE), False),
    }

    comparison_rows = []
    fitted_comparators: dict[str, Pipeline] = {}
    for name, (estimator, scale_numeric) in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", _make_preprocessor(X_train, scale_numeric=scale_numeric)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        p_metrics = _probability_metrics(y_valid, probabilities)
        comparison_rows.append({
            "Model": name,
            **p_metrics,
            "Precision (repaid)": float(precision_score(y_valid, predictions, pos_label=1, zero_division=0)),
            "Recall (repaid)": float(recall_score(y_valid, predictions, pos_label=1, zero_division=0)),
            "Recall (default)": float(recall_score(y_valid, predictions, pos_label=0, zero_division=0)),
            "F1 (repaid)": float(f1_score(y_valid, predictions, pos_label=1, zero_division=0)),
            "Balanced Accuracy": float(balanced_accuracy_score(y_valid, predictions)),
        })
        fitted_comparators[name] = pipeline

    comparison = pd.DataFrame(comparison_rows).sort_values("Log Loss").reset_index(drop=True)

    parameter_sets = [
        {"max_iter": 60, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 0.0},
        {"max_iter": 80, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0},
        {"max_iter": 80, "learning_rate": 0.10, "max_leaf_nodes": 15, "l2_regularization": 0.0},
        {"max_iter": 80, "learning_rate": 0.10, "max_leaf_nodes": 31, "l2_regularization": 0.0},
        {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0},
        {"max_iter": 100, "learning_rate": 0.10, "max_leaf_nodes": 31, "l2_regularization": 1.0},
    ]
    tuning_rows = []
    best_params = None
    best_loss = np.inf
    best_validation_probabilities = None
    for params in parameter_sets:
        pipeline = Pipeline([
            ("preprocessor", _make_preprocessor(X_train)),
            ("model", HistGradientBoostingClassifier(**params, random_state=RANDOM_STATE)),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        threshold_metrics = calculate_threshold_metrics(y_valid, probabilities, 0.5)
        p_metrics = _probability_metrics(y_valid, probabilities)
        tuning_rows.append({
            **params,
            **p_metrics,
            "Precision (repaid)": threshold_metrics["precision_repaid"],
            "Recall (repaid)": threshold_metrics["recall_repaid"],
            "Recall (default)": threshold_metrics["recall_default"],
            "F1 (repaid)": threshold_metrics["f1_repaid"],
            "Balanced Accuracy": threshold_metrics["balanced_accuracy"],
        })
        if p_metrics["Log Loss"] < best_loss:
            best_loss = p_metrics["Log Loss"]
            best_params = dict(params)
            best_validation_probabilities = probabilities

    tuning = pd.DataFrame(tuning_rows).sort_values("Log Loss").reset_index(drop=True)
    assert best_params is not None and best_validation_probabilities is not None

    final_model = Pipeline([
        ("preprocessor", _make_preprocessor(X_sample)),
        ("model", HistGradientBoostingClassifier(**best_params, random_state=RANDOM_STATE)),
    ])
    final_model.fit(X_sample, y_sample)

    # This importance table belongs to the Extra Trees comparator, not Hist Gradient Boosting.
    extra_trees = fitted_comparators["Extra Trees"]
    importance_names = extra_trees.named_steps["preprocessor"].get_feature_names_out()
    importance_values = extra_trees.named_steps["model"].feature_importances_
    feature_importance = pd.DataFrame({"Feature": importance_names, "Importance": importance_values})
    feature_importance = feature_importance.sort_values("Importance", ascending=False).reset_index(drop=True)

    valid_metrics = calculate_threshold_metrics(y_valid, best_validation_probabilities, 0.5)
    validation = pd.DataFrame({
        "Actual label": y_valid.to_numpy(),
        "Probability repaid": best_validation_probabilities,
    })
    validation["Outcome"] = validation["Actual label"].map({0: "Not repaid within 5 days", 1: "Repaid within 5 days"})

    eda_cols = [
        col for col in [
            "label", "aon", "daily_decr30", "daily_decr90", "rental30", "rental90",
            "cnt_ma_rech30", "cnt_ma_rech90", "cnt_loans30", "cnt_loans90",
            "payback30", "payback90", "pdate", "aon_category",
            "recharge_activity_category", "loan_activity_category",
        ] if col in engineered
    ]
    eda_sample = engineered[eda_cols].sample(n=min(12_000, len(engineered)), random_state=RANDOM_STATE).copy()

    raw_predictors = [col for col in raw.columns if col not in ["label", "msisdn", "pcircle", "Unnamed: 0"]]
    defaults = {}
    for col in raw_predictors:
        if pd.api.types.is_numeric_dtype(raw[col]):
            defaults[col] = raw[col].median()
        elif col == "pdate":
            defaults[col] = raw[col].median()
        else:
            mode = raw[col].mode(dropna=True)
            defaults[col] = mode.iloc[0] if not mode.empty else np.nan
    default_raw_row = pd.DataFrame([defaults])

    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y_valid, best_validation_probabilities)
    pr_precision, pr_recall, _ = precision_recall_curve(y_valid, best_validation_probabilities)

    full_target_counts = raw["label"].value_counts().to_dict()
    clean_missing_counts = raw.isna().sum().sort_values(ascending=False)
    return {
        "data_info": data_info,
        "target_counts": target_distribution,
        "repayment_by_recharge": repayment_by_recharge,
        "repayment_by_tenure": repayment_by_tenure,
        "repayment_by_loan_activity": repayment_by_loan_activity,
        "month_summary": month_summary,
        "class_averages": class_averages,
        "eda_sample": eda_sample,
        "missing_counts": clean_missing_counts[clean_missing_counts > 0],
        "full_target_counts": full_target_counts,
        "sample_size": int(len(X_sample)),
        "train_size": int(len(X_train)),
        "validation_size": int(len(X_valid)),
        "feature_count": int(X_sample.shape[1]),
        "comparison": comparison,
        "tuning": tuning,
        "best_params": best_params,
        "best_model": final_model,
        "extra_trees_importance": feature_importance,
        "validation": validation,
        "validation_metrics": valid_metrics,
        "validation_log_loss": float(log_loss(y_valid, best_validation_probabilities, labels=[0, 1])),
        "validation_roc_auc": float(roc_auc_score(y_valid, best_validation_probabilities)),
        "validation_pr_auc": float(average_precision_score(y_valid, best_validation_probabilities)),
        "roc_curve": pd.DataFrame({"False Positive Rate": fpr, "True Positive Rate": tpr}),
        "pr_curve": pd.DataFrame({"Recall": pr_recall, "Precision": pr_precision}),
        "default_raw_row": default_raw_row,
        "model_feature_columns": feature_columns,
        "feature_rows": len(feature_columns),
        "date_min": raw["pdate"].min(),
        "date_max": raw["pdate"].max(),
    }


def make_customer_row(
    default_raw_row: pd.DataFrame, overrides: dict[str, Any], model_feature_columns: list[str]
) -> pd.DataFrame:
    """Build an engineered customer row from user inputs and typical default values."""
    row = default_raw_row.copy()
    for col, value in overrides.items():
        if col in row.columns:
            row.loc[row.index[0], col] = value
    row = engineer_features(row)
    for col in ["label", "msisdn", "pdate", "pcircle", "Unnamed: 0"]:
        if col in row:
            row = row.drop(columns=col)
    return row.reindex(columns=model_feature_columns)
