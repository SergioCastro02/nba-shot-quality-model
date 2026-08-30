"""
XGBoost model with Optuna hyperparameter search.

Workflow:
  1. tune_and_train() runs n_trials of Optuna, each evaluated with 5-fold CV.
  2. Best params are used to train a final model on the full training set.
  3. save_model() / load_model() persist the trained model via joblib.
"""

import joblib
import optuna
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import MODELS_DIR, RANDOM_STATE

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(trial, X, y) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        # scale_pos_weight compensates for the slight make/miss imbalance (~46/54)
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.7, 1.5),
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def tune_and_train(X, y, n_trials: int = 50):
    """Run Optuna search, then train final model on full training data."""
    print(f"Running Optuna ({n_trials} trials, 5-fold CV)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(trial, X, y),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    print(f"\nBest AUC-ROC (CV): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    model = xgb.XGBClassifier(
        **study.best_params,
        tree_method="hist",
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    model.fit(X, y)
    return model, study


def save_model(model, name: str = "shot_quality_xgb") -> None:
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(name: str = "shot_quality_xgb"):
    return joblib.load(MODELS_DIR / f"{name}.joblib")
