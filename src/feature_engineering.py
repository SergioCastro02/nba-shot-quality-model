"""
Feature engineering pipeline.

All transformations produce a dataset ready for XGBoost:
  - Numeric features: shot distance, angle, coordinates, time context
  - Categorical features: encoded as integer codes (consistent within a full-data pass)
  - Computed binary features: IS_CLUTCH, IS_3PT

Note: closest-defender distance and shot-clock data require the tracking
endpoint (PlayerDashPtShots / LeagueDashPtShots), which returns aggregate
stats per player/zone rather than per shot. Those features can be joined
here once available.
"""

import numpy as np
import pandas as pd

from config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL


def _shot_angle(loc_x: pd.Series, loc_y: pd.Series) -> pd.Series:
    """
    Angle in degrees relative to straight-on from the basket.
    Basket is at (0, 0) in NBA API coordinates.
      0°  = directly in front of the basket
     ±90° = corner / wing
    ±180° = behind the backboard
    """
    return np.degrees(np.arctan2(loc_x, loc_y.replace(0, 0.001)))


def _seconds_elapsed(df: pd.DataFrame) -> pd.Series:
    """Seconds elapsed since the start of the current period."""
    period_length = np.where(df["PERIOD"] <= 4, 720, 300)  # OT periods are 5 min
    time_remaining = df["MINUTES_REMAINING"] * 60 + df["SECONDS_REMAINING"]
    return pd.Series(period_length - time_remaining, index=df.index).clip(lower=0)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["SHOT_ANGLE"] = _shot_angle(df["LOC_X"], df["LOC_Y"])
    df["SECONDS_ELAPSED"] = _seconds_elapsed(df)

    # Last 2 minutes of 4th quarter or overtime (time pressure)
    df["IS_CLUTCH"] = (
        (df["PERIOD"] >= 4) & (df["MINUTES_REMAINING"] < 2)
    ).astype(int)

    df["IS_3PT"] = (df["SHOT_TYPE"] == "3PT Field Goal").astype(int)

    # Encode categoricals as integer codes; unknown categories get -1
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category").cat.codes

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the ordered list of model features present in df."""
    candidates = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return [c for c in candidates if c in df.columns]


def prepare_dataset(df: pd.DataFrame):
    """
    Apply feature engineering and return (X, y, feature_names).
    Preserves the original DataFrame index for downstream alignment.
    """
    engineered = engineer_features(df)
    features = get_feature_columns(engineered)
    X = engineered[features]
    y = engineered[TARGET_COL]
    return X, y, features
