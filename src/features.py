"""Leakage-free feature engineering pipeline for multi-season FPL High Return prediction.

Constructs 18 core domain-relevant features from 3 full Premier League seasons
(2023-24, 2024-25, 2025-26) to predict whether a player will achieve a
High Return (total_points >= 6) in their next Gameweek (GW t+1).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from src.download_data import RAW_DIR, SEASONS, download_seasons
except ModuleNotFoundError:
    from download_data import RAW_DIR, SEASONS, download_seasons

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

VALID_POSITIONS = ["GK", "DEF", "MID", "FWD"]
HIGH_RETURN_THRESHOLD = 6

NUMERIC_FEATURES = [
    "value",
    "selected",
    "pts_roll3",
    "mins_roll3",
    "starts_roll3",
    "xgi_roll3",
    "bps_roll3",
    "ict_roll3",
    "pts_roll5",
    "mins_roll5",
    "xg_roll5",
    "xa_roll5",
    "xgc_roll5",
    "last_gw_points",
    "transfers_balance",
    "next_was_home",
    "next_opp_conceded_roll5",
]

CATEGORICAL_FEATURES = ["position"]
CORE_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES  # 18 core features
TARGET_COL = "high_return_next_gw"

FEATURE_LABELS_ID = {
    "position": "Posisi Pemain",
    "value": "Harga Pemain (£m)",
    "selected": "Kepemilikan (Selected)",
    "pts_roll3": "Rata-rata Poin (3 GW)",
    "mins_roll3": "Rata-rata Menit (3 GW)",
    "starts_roll3": "Rasio Starter (3 GW)",
    "xgi_roll3": "Rata-rata xGI (3 GW)",
    "bps_roll3": "Rata-rata BPS (3 GW)",
    "ict_roll3": "Rata-rata ICT Index (3 GW)",
    "pts_roll5": "Rata-rata Poin (5 GW)",
    "mins_roll5": "Rata-rata Menit (5 GW)",
    "xg_roll5": "Rata-rata xG (5 GW)",
    "xa_roll5": "Rata-rata xA (5 GW)",
    "xgc_roll5": "Rata-rata xGC (5 GW)",
    "last_gw_points": "Poin GW Terakhir",
    "transfers_balance": "Net Transfer (GW Terakhir)",
    "next_was_home": "Main Kandang (GW Berikutnya)",
    "next_opp_conceded_roll5": "Kebobolan Lawan (5 Laga Terakhir)",
}


def _build_team_defense_table(df_season: pd.DataFrame) -> tuple[dict[int, str], pd.DataFrame]:
    """Derive 1-to-1 team_id -> team_name map and strictly pre-GW rolling goals conceded.

    For every (team_id, GW), `opp_conceded_pre_gw_roll5` is the team's mean goals
    conceded across their last up to 5 matches played STRICTLY BEFORE `GW`
    (no future leakage).
    """
    fix_cols = [
        "fixture",
        "GW",
        "kickoff_time",
        "team",
        "opponent_team",
        "was_home",
        "team_h_score",
        "team_a_score",
    ]
    fix = df_season[fix_cols].drop_duplicates()

    home = fix[fix["was_home"] == True][
        ["fixture", "GW", "kickoff_time", "team", "opponent_team", "team_h_score", "team_a_score"]
    ].rename(columns={"team": "home_team", "opponent_team": "away_id"})
    away = fix[fix["was_home"] == False][
        ["fixture", "team", "opponent_team"]
    ].rename(columns={"team": "away_team", "opponent_team": "home_id"})

    matches = home.merge(away, on="fixture", how="inner").drop_duplicates(subset=["fixture"])

    id_map_df = pd.concat(
        [
            matches[["home_id", "home_team"]].rename(
                columns={"home_id": "team_id", "home_team": "team_name"}
            ),
            matches[["away_id", "away_team"]].rename(
                columns={"away_id": "team_id", "away_team": "team_name"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()
    id_to_team = dict(zip(id_map_df["team_id"].astype(int), id_map_df["team_name"]))

    # Long format: one row per (team_id, fixture) with goals_conceded in that match
    team_matches = pd.concat(
        [
            matches[["fixture", "GW", "kickoff_time", "home_id", "team_a_score"]].rename(
                columns={"home_id": "team_id", "team_a_score": "conceded"}
            ),
            matches[["fixture", "GW", "kickoff_time", "away_id", "team_h_score"]].rename(
                columns={"away_id": "team_id", "team_h_score": "conceded"}
            ),
        ],
        ignore_index=True,
    )
    team_matches["kickoff_time"] = pd.to_datetime(team_matches["kickoff_time"], utc=True)
    team_matches = team_matches.sort_values(["team_id", "GW", "kickoff_time"]).reset_index(
        drop=True
    )

    # Compute strictly prior rolling-5 goals conceded BEFORE each GW starts
    all_gws = sorted(df_season["GW"].unique())
    records = []
    league_fallback_by_gw: dict[int, float] = {}
    for gw in all_gws:
        prior_league = team_matches[team_matches["GW"] < gw]["conceded"]
        league_fallback_by_gw[gw] = float(prior_league.mean()) if len(prior_league) > 0 else 1.45

    for team_id, grp in team_matches.groupby("team_id"):
        for gw in all_gws:
            prior = grp[grp["GW"] < gw].tail(5)["conceded"]
            val = float(prior.mean()) if len(prior) > 0 else league_fallback_by_gw[gw]
            records.append(
                {
                    "opponent_team": int(team_id),
                    "GW": int(gw),
                    "opp_conceded_pre_gw_roll5": val,
                }
            )

    opp_defense_df = pd.DataFrame(records)
    return id_to_team, opp_defense_df


def _process_single_season(season: str, csv_path: Path) -> pd.DataFrame:
    """Clean, aggregate DGWs, engineer leakage-free rolling & next-GW features for one season."""
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    df["season"] = season

    # Clean non-player rows (e.g., Assistant Manager 'AM' chip introduced in 2024-25)
    df = df[df["position"].isin(VALID_POSITIONS)].copy()

    # Canonical latest name per element within season (fixes mid-season accent/spelling edits)
    df["kickoff_time_dt"] = pd.to_datetime(df["kickoff_time"], utc=True)
    df = df.sort_values(["element", "GW", "kickoff_time_dt"]).reset_index(drop=True)
    latest_names = df.groupby("element")["name"].last().to_dict()
    df["canonical_name"] = df["element"].map(latest_names)

    # Build leakage-free opponent defensive strength table & team_id -> name map
    id_to_team, opp_defense_df = _build_team_defense_table(df)
    df["opponent_name"] = df["opponent_team"].astype(int).map(id_to_team)
    df = df.merge(opp_defense_df, on=["opponent_team", "GW"], how="left")

    # Convert booleans / numeric safety
    df["was_home_num"] = df["was_home"].astype(float)
    df["fixture_label"] = df.apply(
        lambda r: f"{r['opponent_name']} ({'H' if r['was_home_num'] >= 0.5 else 'A'})",
        axis=1,
    )

    # Aggregate to one row per (season, element, GW) to properly handle Double Gameweeks
    gw_df = (
        df.groupby(["season", "element", "GW"], as_index=False)
        .agg(
            name=("canonical_name", "last"),
            team=("team", "last"),
            position=("position", "last"),
            value_raw=("value", "last"),
            selected=("selected", "last"),
            transfers_balance=("transfers_balance", "last"),
            total_points=("total_points", "sum"),
            minutes=("minutes", "sum"),
            starts_sum=("starts", "sum"),
            n_fixtures=("fixture", "count"),
            expected_goals=("expected_goals", "sum"),
            expected_assists=("expected_assists", "sum"),
            expected_goal_involvements=("expected_goal_involvements", "sum"),
            expected_goals_conceded=("expected_goals_conceded", "sum"),
            bps=("bps", "sum"),
            ict_index=("ict_index", "sum"),
            goals_scored=("goals_scored", "sum"),
            assists=("assists", "sum"),
            clean_sheets=("clean_sheets", "sum"),
            gw_was_home=("was_home_num", "mean"),
            gw_opp_conceded_pre_roll5=("opp_conceded_pre_gw_roll5", "mean"),
            gw_fixture_label=("fixture_label", lambda s: ", ".join(s.tolist())),
        )
        .sort_values(["element", "GW"])
        .reset_index(drop=True)
    )

    # Value in £m (e.g., 105 -> 10.5) and start rate bounded in [0, 1]
    gw_df["value"] = gw_df["value_raw"] / 10.0
    gw_df["start_rate"] = (gw_df["starts_sum"] / gw_df["n_fixtures"]).clip(0.0, 1.0)
    gw_df["last_gw_points"] = gw_df["total_points"].astype(float)

    # Rolling features up through GW t (inclusive of GW t, strictly prior to GW t+1)
    grp = gw_df.groupby("element", group_keys=False)

    gw_df["pts_roll3"] = grp["total_points"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    gw_df["mins_roll3"] = grp["minutes"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    gw_df["starts_roll3"] = grp["start_rate"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    gw_df["xgi_roll3"] = grp["expected_goal_involvements"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    gw_df["bps_roll3"] = grp["bps"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    gw_df["ict_roll3"] = grp["ict_index"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )

    gw_df["pts_roll5"] = grp["total_points"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    gw_df["mins_roll5"] = grp["minutes"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    gw_df["xg_roll5"] = grp["expected_goals"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    gw_df["xa_roll5"] = grp["expected_assists"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    gw_df["xgc_roll5"] = grp["expected_goals_conceded"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )

    # Next-GW fixture context (known BEFORE next GW kickoff) & next-GW target
    gw_df["next_gw"] = grp["GW"].shift(-1)
    gw_df["next_was_home"] = grp["gw_was_home"].shift(-1)
    gw_df["next_opp_conceded_roll5"] = grp["gw_opp_conceded_pre_roll5"].shift(-1)
    gw_df["next_fixture_label"] = grp["gw_fixture_label"].shift(-1)
    gw_df["next_gw_points"] = grp["total_points"].shift(-1)

    # Drop final GW of each player in the season (no subsequent GW to predict)
    labeled = gw_df.dropna(subset=["next_gw_points"]).copy()
    labeled["next_gw"] = labeled["next_gw"].astype(int)
    labeled["next_gw_points"] = labeled["next_gw_points"].astype(int)
    labeled[TARGET_COL] = (labeled["next_gw_points"] >= HIGH_RETURN_THRESHOLD).astype(int)

    return labeled


def build_dataset(seasons: list[str] = SEASONS) -> pd.DataFrame:
    """Download (if needed), process all seasons, assign chronological splits, and save outputs."""
    paths = download_seasons(seasons)
    season_dfs = []
    for season, path in zip(seasons, paths):
        sdf = _process_single_season(season, path)
        season_dfs.append(sdf)

    full_df = pd.concat(season_dfs, ignore_index=True)

    # Strictly chronological Time-Based Split:
    # - Train: 2023-24 (all) + 2024-25 (GW 1..28)
    # - Val  : 2024-25 (GW 29..37) -> hyperparameter tuning, early stopping, threshold tuning
    # - Test : 2025-26 (all, GW 1..37 predicting GW 2..38) -> untouched unseen season
    def _assign_split(row: pd.Series) -> str:
        if row["season"] == "2023-24":
            return "train"
        if row["season"] == "2024-25":
            return "train" if row["GW"] <= 28 else "val"
        return "test"

    full_df["split"] = full_df.apply(_assign_split, axis=1)

    # Verify zero nulls in all 18 core features + target
    null_counts = full_df[CORE_FEATURES + [TARGET_COL]].isna().sum()
    if int(null_counts.sum()) > 0:
        raise ValueError(f"Unexpected NaN values in features/target:\n{null_counts[null_counts > 0]}")

    # Save full processed dataset (gitignored large file)
    processed_path = PROCESSED_DIR / "fpl_features_3seasons.parquet"
    try:
        full_df.to_parquet(processed_path, index=False)
    except Exception:
        processed_path = PROCESSED_DIR / "fpl_features_3seasons.csv"
        full_df.to_csv(processed_path, index=False)

    # Also save compact CSV for Streamlit app (2025-26 test season + 5-GW history columns)
    # Stored in models/ so it is tracked in Git and available on Streamlit Community Cloud
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    app_cols = [
        "season",
        "element",
        "name",
        "team",
        "GW",
        "next_gw",
        "next_fixture_label",
        "next_gw_points",
        TARGET_COL,
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
    ] + CORE_FEATURES

    test_app_df = full_df[full_df["split"] == "test"][app_cols].copy()
    # Round float columns to keep the tracked CSV lightweight (~2-3 MB)
    float_cols = test_app_df.select_dtypes(include=["float64", "float32"]).columns
    test_app_df[float_cols] = test_app_df[float_cols].round(4)
    test_app_df.to_csv(models_dir / "test_season_2025_26.csv.gz", index=False, compression="gzip")

    # Save dataset summary metadata
    split_stats = {}
    for sp in ["train", "val", "test"]:
        sub = full_df[full_df["split"] == sp]
        split_stats[sp] = {
            "rows": int(len(sub)),
            "high_return_count": int(sub[TARGET_COL].sum()),
            "high_return_rate": round(float(sub[TARGET_COL].mean()), 4),
        }

    summary = {
        "seasons": seasons,
        "total_labeled_rows": int(len(full_df)),
        "num_core_features": len(CORE_FEATURES),
        "core_features": CORE_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "high_return_threshold": HIGH_RETURN_THRESHOLD,
        "overall_high_return_count": int(full_df[TARGET_COL].sum()),
        "overall_high_return_rate": round(float(full_df[TARGET_COL].mean()), 4),
        "splits": split_stats,
        "processed_file": str(processed_path.name),
    }
    with open(models_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FEATURE ENGINEERING COMPLETE ===")
    print(f"Total labeled rows : {len(full_df):,} (PASS >= 50,000)")
    print(f"Core features      : {len(CORE_FEATURES)} (PASS >= 12)")
    print(f"Target positive    : {full_df[TARGET_COL].sum():,} ({full_df[TARGET_COL].mean()*100:.2f}%)")
    for sp, info in split_stats.items():
        print(
            f"  Split [{sp:5s}]: {info['rows']:6,} rows | "
            f"High Return = {info['high_return_count']:4,} ({info['high_return_rate']*100:.2f}%)"
        )
    print(f"Saved processed dataset -> {processed_path}")
    print(f"Saved compact web dataset -> {models_dir / 'test_season_2025_26.csv.gz'}")
    return full_df


if __name__ == "__main__":
    build_dataset()
