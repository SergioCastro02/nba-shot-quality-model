"""
Shot Quality Model — entry point.

Run from the project root:
    python main.py

Workflow:
  1. Load / fetch shot data from nba_api (cached as Parquet)
  2. Feature engineering
  3. Train/test split
  4. Hyperparameter tuning with Optuna + final XGBoost training
  5. Evaluation (AUC-ROC, log loss, Brier, calibration, SHAP)
  6. Visualizations (shot chart, predicted FG% heatmap, feature importance)
"""

from sklearn.model_selection import train_test_split

from config import SEASONS, SEASON_TYPE, TEST_SIZE, RANDOM_STATE
from src.data_collection import load_multiple_seasons
from src.feature_engineering import prepare_dataset
from src.model import tune_and_train, save_model
from src.evaluate import print_metrics, plot_roc_curve, plot_calibration, shap_analysis
from src.visualize import shot_chart, shot_probability_heatmap, feature_importance_plot


def main():
    print("=" * 50)
    print("   NBA Shot Quality Model")
    print("=" * 50)

    # 1. Data
    print("\n[1/5] Loading data...")
    raw_df = load_multiple_seasons(SEASONS, SEASON_TYPE)

    # 2. Feature engineering
    print("\n[2/5] Engineering features...")
    X, y, feature_names = prepare_dataset(raw_df)
    print(f"  Features ({len(feature_names)}): {feature_names}")
    print(f"  Shots: {len(X):,} | League FG%: {y.mean():.1%}")

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 4. Model
    print("\n[3/5] Tuning and training...")
    model, _ = tune_and_train(X_train, y_train, n_trials=50)
    save_model(model)

    # 5. Evaluate
    print("\n[4/5] Evaluating...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    print_metrics(y_test, y_pred_proba)
    plot_roc_curve(model, X_test, y_test)
    plot_calibration(model, X_test, y_test)
    shap_analysis(model, X_test)

    # 6. Visualize
    print("\n[5/5] Generating visualizations...")
    seasons_label = f"{SEASONS[-1][:4]}–{SEASONS[0][5:]}"
    shot_chart(raw_df, title=f"NBA Shot Chart ({seasons_label})")
    shot_probability_heatmap(X_test[["LOC_X", "LOC_Y"]], y_pred_proba)
    feature_importance_plot(model, feature_names)

    print("\nDone. All outputs saved to outputs/plots/")


if __name__ == "__main__":
    main()
