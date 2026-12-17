"""Download and audit multi-season FPL merged_gw.csv datasets from vaastav/Fantasy-Premier-League."""

from pathlib import Path
import urllib.request
import pandas as pd

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
BASE_URL = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_seasons(seasons: list[str] = SEASONS) -> list[Path]:
    """Download merged_gw.csv for each season if not already cached locally."""
    downloaded_paths: list[Path] = []
    for season in seasons:
        url = f"{BASE_URL}/{season}/gws/merged_gw.csv"
        dest = RAW_DIR / f"merged_gw_{season}.csv"
        if not dest.exists():
            print(f"Downloading {season} from {url} ...")
            urllib.request.urlretrieve(url, dest)
        else:
            print(f"Using cached {dest.name}")
        downloaded_paths.append(dest)
    return downloaded_paths


def audit_datasets(paths: list[Path]) -> None:
    """Load all downloaded seasons and audit compliance with UAP tabular criteria."""
    dfs = []
    col_sets = []

    print("\n=== PER-SEASON AUDIT ===")
    for path in paths:
        season = path.stem.replace("merged_gw_", "")
        df = pd.read_csv(path, encoding="utf-8", low_memory=False)
        df["season"] = season
        dfs.append(df)
        col_sets.append(set(df.columns))
        print(
            f"Season {season}: {len(df):,} rows | {df.shape[1]} columns | "
            f"GWs: {df['GW'].min()}..{df['GW'].max()} | "
            f"Unique players: {df['name'].nunique():,}"
        )

    common_cols = sorted(set.intersection(*col_sets))
    print(f"\nCommon columns across all {len(paths)} seasons: {len(common_cols)}")
    print("Columns:", common_cols)

    combined = pd.concat([d[common_cols] for d in dfs], ignore_index=True)
    print("\n=== COMBINED DATASET SUMMARY ===")
    print(f"Total rows (raw combined): {len(combined):,}")
    print(f"Total common columns     : {combined.shape[1]}")

    # Check next-GW target creation (no cross-season leakage)
    combined = combined.sort_values(["season", "name", "GW", "kickoff_time"]).reset_index(
        drop=True
    )
    # Aggregate per (season, name, GW) in case of Double Gameweeks (DGW)
    gw_level = (
        combined.groupby(["season", "name", "GW"], as_index=False)
        .agg(
            total_points=("total_points", "sum"),
            minutes=("minutes", "sum"),
        )
        .sort_values(["season", "name", "GW"])
    )
    gw_level["next_gw_points"] = gw_level.groupby(["season", "name"])[
        "total_points"
    ].shift(-1)
    valid_labeled = gw_level.dropna(subset=["next_gw_points"]).copy()
    valid_labeled["high_return_next_gw"] = (valid_labeled["next_gw_points"] >= 6).astype(
        int
    )

    pos_rate = valid_labeled["high_return_next_gw"].mean() * 100
    print("\n=== NEXT-GW TARGET AUDIT (AFTER DGW AGGREGATION & SHIFT) ===")
    print(f"Usable labeled rows (player-GW): {len(valid_labeled):,}")
    print(
        f"High Return (>= 6 pts) count   : "
        f"{valid_labeled['high_return_next_gw'].sum():,} ({pos_rate:.2f}%)"
    )
    print(
        f"Non-High Return (< 6 pts) count: "
        f"{(valid_labeled['high_return_next_gw'] == 0).sum():,} ({100 - pos_rate:.2f}%)"
    )

    # Compliance verdict
    meets_rows = len(valid_labeled) >= 50_000
    meets_cols = len(common_cols) >= 12
    print("\n=== UAP TABULAR COMPLIANCE CHECK ===")
    print(f"Rows >= 50,000 : {'PASS' if meets_rows else 'FAIL'} ({len(valid_labeled):,})")
    print(f"Cols >= 12     : {'PASS' if meets_cols else 'FAIL'} ({len(common_cols)})")


if __name__ == "__main__":
    paths = download_seasons()
    audit_datasets(paths)
