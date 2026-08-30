from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs" / "plots"

for _dir in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# Seasons to fetch — add or remove as needed
SEASONS = ["2023-24", "2022-23", "2021-22"]
SEASON_TYPE = "Regular Season"

TARGET_COL = "SHOT_MADE_FLAG"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Seconds between API calls to avoid rate-limiting
API_DELAY = 0.7

CATEGORICAL_FEATURES = [
    "ACTION_TYPE",
    "SHOT_TYPE",
    "SHOT_ZONE_BASIC",
    "SHOT_ZONE_AREA",
    "SHOT_ZONE_RANGE",
]

NUMERIC_FEATURES = [
    "SHOT_DISTANCE",
    "SHOT_ANGLE",
    "LOC_X",
    "LOC_Y",
    "PERIOD",
    "SECONDS_ELAPSED",
    "IS_CLUTCH",
    "IS_3PT",
]
