"""
Model evaluation: metrics, ROC curve, calibration, and SHAP analysis.
"""

import shap
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    brier_score_loss,
    classification_report,
    RocCurveDisplay,
)

from config import OUTPUTS_DIR


def print_metrics(y_true, y_pred_proba, threshold: float = 0.5) -> None:
    y_pred = (y_pred_proba >= threshold).astype(int)
    print("\n=== Evaluation Metrics ===")
    print(f"  AUC-ROC      : {roc_auc_score(y_true, y_pred_proba):.4f}")
    print(f"  Log Loss     : {log_loss(y_true, y_pred_proba):.4f}")
    print(f"  Brier Score  : {brier_score_loss(y_true, y_pred_proba):.4f}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['Miss', 'Make'])}")


def plot_roc_curve(model, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("ROC Curve — Shot Quality Model")
    fig.tight_layout()
    _save(fig, "roc_curve.png")


def plot_calibration(model, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    CalibrationDisplay.from_estimator(
        model, X_test, y_test, n_bins=10, ax=ax, name="XGBoost"
    )
    ax.set_title("Calibration Curve — Shot Quality Model")
    fig.tight_layout()
    _save(fig, "calibration.png")


def shap_analysis(model, X_test: pd.DataFrame, sample_size: int = 2000) -> None:
    """SHAP summary plot using a random sample for speed."""
    X_sample = X_test.sample(min(sample_size, len(X_test)), random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # XGBClassifier binary: may return list [neg_class, pos_class]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap.summary_plot(shap_values, X_sample, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP Feature Impact — Shot Quality Model", y=1.01, fontsize=12)
    _save(fig, "shap_summary.png")


def _save(fig, filename: str) -> None:
    path = OUTPUTS_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
