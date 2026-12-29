# NBA Shot Quality Model

> 🇧🇷 [Ler em português](README.md) · This is the English version.

A gradient boosting model that predicts the probability of an NBA field goal attempt being made, using spatial and game-context features extracted from the NBA Stats API.

## Overview

Shot quality models go beyond raw FG% by estimating the *expected* probability of each individual attempt based on where and how it was taken. This model trains on three seasons of shot-by-shot data (~600k attempts) and outputs a calibrated FG% probability per shot.

**Target variable:** `SHOT_MADE_FLAG` (1 = made, 0 = missed)

## Features Used

| Feature | Source | Description |
|---|---|---|
| `SHOT_DISTANCE` | NBA API | Distance from the basket (feet) |
| `SHOT_ANGLE` | Computed | Angle from straight-on via `atan2(LOC_X, LOC_Y)` |
| `LOC_X`, `LOC_Y` | NBA API | Court coordinates (tenths of feet) |
| `PERIOD` | NBA API | Game period (1–4, OT = 5+) |
| `SECONDS_ELAPSED` | Computed | Seconds into the current period |
| `IS_CLUTCH` | Computed | Last 2 min of 4th quarter / OT |
| `IS_3PT` | Computed | Three-point attempt flag |
| `ACTION_TYPE` | NBA API | Shot type (Jump Shot, Layup, etc.) |
| `SHOT_TYPE` | NBA API | 2PT vs 3PT |
| `SHOT_ZONE_*` | NBA API | Basic zone, area, and range |

## Tech Stack

| Library | Role |
|---|---|
| `nba_api` | Shot-by-shot data retrieval |
| `pandas` / `numpy` | Data manipulation and feature computation |
| `xgboost` | Gradient boosting classifier |
| `optuna` | Hyperparameter tuning (50 trials, 5-fold CV) |
| `scikit-learn` | Pipelines, metrics, calibration |
| `shap` | Model explainability (SHAP values) |
| `matplotlib` / `seaborn` | Static visualizations |
| `plotly` | Interactive charts |
| `imbalanced-learn` | Class imbalance utilities |
| `joblib` | Model persistence |

## Project Structure

```
ShotQualityModel/
├── main.py                      # Entry point — runs the full pipeline
├── config.py                    # Seasons, paths, feature lists
├── requirements.txt
├── data/
│   ├── raw/                     # Parquet cache per season (auto-created)
│   └── processed/
├── models/
│   └── shot_quality_xgb.joblib  # Trained model
├── outputs/plots/               # All generated charts
└── src/
    ├── data_collection.py       # nba_api fetcher with Parquet caching
    ├── feature_engineering.py   # Angle, time context, categorical encoding
    ├── model.py                 # XGBoost + Optuna tuning
    ├── evaluate.py              # Metrics, ROC, calibration, SHAP
    └── visualize.py             # Shot charts and heatmaps
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The first run fetches shot data from the NBA API (~30 API calls per season) and caches results as Parquet files. Subsequent runs load from cache instantly.

**Configuring seasons** — edit `config.py`:

```python
SEASONS = ["2023-24", "2022-23", "2021-22"]
```

## Outputs

After a full run, the following files are saved to `outputs/plots/`:

| File | Description |
|---|---|
| `shot_chart.png` | Half-court scatter (green = make, red = miss) |
| `shot_quality_heatmap.png` | Hexbin map of predicted FG% by court zone |
| `feature_importance.png` | XGBoost gain-based feature rankings |
| `roc_curve.png` | ROC curve on the held-out test set |
| `calibration.png` | Predicted probability vs actual FG% |
| `shap_summary.png` | SHAP values — per-feature impact on predictions |

## Model Performance

Evaluated on a stratified 20% hold-out set (121,677 shots from 608,382 total across 3 seasons):

| Metric | Value |
|---|---|
| AUC-ROC | 0.6655 |
| Log Loss | 0.6344 |
| Brier Score | 0.2231 |
| Accuracy | 0.63 |

> AUC-ROC of ~0.67 is consistent with the shot-quality literature — most of a shot's outcome is explained by shooter skill and randomness, not context alone. The model correctly identifies high-probability zones (paint, corner 3) vs. low-probability ones (long mid-range) with well-calibrated probabilities.

## Data Source

Shot data is retrieved from the [NBA Stats API](https://www.nba.com/stats) via the `nba_api` Python library. No API key is required. Data covers regular season games from the configured seasons.

> **Note:** Closest-defender distance and live shot-clock data require the tracking endpoint (`PlayerDashPtShots`), which returns aggregate stats per player/zone rather than per shot. These features can be joined into the pipeline once a per-shot tracking source is available.
