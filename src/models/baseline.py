"""
src/models/baseline.py

Scikit-learn pipelines for tabular classification of Kepler KOI data:
  - Random Forest Classifier
  - XGBoost Classifier
  - Unified evaluation helper (F1, ROC-AUC, confusion matrix)
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def build_rf_pipeline(
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 2,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """
    Build a scikit-learn Pipeline for Random Forest classification.

    Pipeline steps:
        1. SimpleImputer (median strategy) — handles any residual NaN
        2. StandardScaler — zero-mean unit-variance normalisation
        3. RandomForestClassifier

    Parameters
    ----------
    n_estimators : int  Number of trees (default 300).
    max_depth : int, optional  Maximum tree depth. None = unlimited.
    min_samples_leaf : int  Min samples per leaf node.
    class_weight : str  'balanced' to handle class imbalance automatically.
    random_state : int  Reproducibility seed.
    n_jobs : int  Parallel jobs (-1 = all cores).

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )),
    ])
    logger.info(f"Built RF pipeline: n_estimators={n_estimators}, max_depth={max_depth}")
    return pipeline


def build_xgb_pipeline(
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    scale_pos_weight: Optional[float] = None,
    random_state: int = 42,
    n_jobs: int = -1,
    use_gpu: bool = False,
) -> Pipeline:
    """
    Build a scikit-learn Pipeline for XGBoost classification.

    Pipeline steps:
        1. SimpleImputer (median)
        2. StandardScaler
        3. XGBClassifier

    Parameters
    ----------
    n_estimators : int  Boosting rounds.
    max_depth : int  Tree depth.
    learning_rate : float  Step size shrinkage.
    subsample : float  Row sampling ratio.
    colsample_bytree : float  Column sampling ratio per tree.
    scale_pos_weight : float, optional  Set to (neg_count / pos_count) for
        imbalanced datasets. None auto-computes if None.
    random_state : int  Seed.
    n_jobs : int  Threads.
    use_gpu : bool  Use GPU tree method if available.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    tree_method = "gpu_hist" if use_gpu else "hist"

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            scale_pos_weight=scale_pos_weight,
            tree_method=tree_method,
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="logloss",
            use_label_encoder=False,
        )),
    ])
    logger.info(
        f"Built XGB pipeline: n_estimators={n_estimators}, "
        f"max_depth={max_depth}, lr={learning_rate}"
    )
    return pipeline


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluate a fitted sklearn pipeline / model on a test set.

    Computes:
      - Accuracy
      - F1 Score (macro and weighted)
      - ROC-AUC
      - Confusion Matrix
      - Full classification report

    Parameters
    ----------
    model : fitted sklearn Pipeline or estimator
    X_test : np.ndarray  Test features.
    y_test : np.ndarray  True binary labels.
    model_name : str  Display name for logging.
    threshold : float  Decision threshold for binary classification.

    Returns
    -------
    dict with keys: accuracy, f1_macro, f1_weighted, roc_auc,
                    confusion_matrix, classification_report, y_pred, y_prob
    """
    # Get probabilities (for ROC-AUC) and predictions
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_prob = y_pred.astype(float)

    acc = float((y_pred == y_test).mean())
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_test, y_prob))
    except ValueError:
        roc_auc = float("nan")

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["False Positive", "Candidate"])

    logger.info(
        f"\n{'─'*50}\n{model_name} Evaluation\n{'─'*50}\n"
        f"Accuracy   : {acc:.4f}\n"
        f"F1 (macro) : {f1_macro:.4f}\n"
        f"F1 (wtd)   : {f1_weighted:.4f}\n"
        f"ROC-AUC    : {roc_auc:.4f}\n"
        f"Confusion Matrix:\n{cm}\n"
        f"Classification Report:\n{report}"
    )

    return {
        "model_name": model_name,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def get_feature_importances(
    model: Pipeline,
    feature_names: list,
) -> pd.DataFrame:
    """
    Extract and rank feature importances from an RF or XGB pipeline.

    Parameters
    ----------
    model : fitted sklearn Pipeline containing 'clf' step.
    feature_names : list  Names of input features.

    Returns
    -------
    pd.DataFrame  Sorted by importance (descending).
    """
    clf = model.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        raise ValueError("Pipeline doesn't have a 'clf' step with feature_importances_.")

    importances = clf.feature_importances_
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def save_model(model: Any, path: str) -> None:
    """Save any sklearn-compatible model to disk using joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def load_model(path: str) -> Any:
    """Load a joblib-saved model from disk."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = joblib.load(path)
    logger.info(f"Model loaded from {path}")
    return model
