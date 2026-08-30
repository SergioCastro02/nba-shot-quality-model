"""
Fetches shot-by-shot data from nba_api and caches results as Parquet files.

Fetching strategy: one request per team per season, then deduplicate by
GAME_ID + GAME_EVENT_ID to remove shots that appear on both teams' records.
"""

import time
import pandas as pd
from nba_api.stats.endpoints import ShotChartDetail
from nba_api.stats.static import teams as nba_teams

from config import RAW_DIR, API_DELAY


def _fetch_team_shots(team_id: int, team_name: str, season: str, season_type: str) -> pd.DataFrame:
    endpoint = ShotChartDetail(
        team_id=team_id,
        player_id=0,          # 0 = all players on the team
        season_nullable=season,
        season_type_all_star=season_type,
        context_measure_simple="FGA",
    )
    return endpoint.get_data_frames()[0]


def fetch_season_shots(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Fetch all shot attempts for every team in a season."""
    all_teams = nba_teams.get_teams()
    frames = []

    for i, team in enumerate(all_teams):
        print(f"  [{i+1:02d}/{len(all_teams)}] {team['full_name']}...", end=" ", flush=True)
        try:
            df = _fetch_team_shots(team["id"], team["full_name"], season, season_type)
            frames.append(df)
            print(f"{len(df):,} shots")
        except Exception as exc:
            print(f"ERROR — {exc}")
            time.sleep(2)
        finally:
            time.sleep(API_DELAY)

    if not frames:
        raise RuntimeError(f"No shot data retrieved for {season}.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GAME_ID", "GAME_EVENT_ID"])
    return combined


def load_or_fetch(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Return cached Parquet for the season, or fetch and save if missing."""
    slug = season.replace("-", "_")
    cache = RAW_DIR / f"shots_{slug}.parquet"

    if cache.exists():
        print(f"  Loading cache: {cache.name}")
        return pd.read_parquet(cache)

    print(f"Fetching {season} ({season_type})...")
    df = fetch_season_shots(season, season_type)
    df.to_parquet(cache, index=False)
    print(f"  Saved {len(df):,} shots → {cache.name}")
    return df


def load_multiple_seasons(seasons: list, season_type: str = "Regular Season") -> pd.DataFrame:
    """Load and concatenate multiple seasons, deduplicating across them."""
    frames = [load_or_fetch(s, season_type) for s in seasons]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GAME_ID", "GAME_EVENT_ID"])
    print(f"\nTotal shots: {len(combined):,}")
    return combined
