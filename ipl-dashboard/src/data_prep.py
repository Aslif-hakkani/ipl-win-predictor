"""Data loading and cleaning for the IPL Cricket Analytics dashboard.

Raw data is read from the existing project-level ``data/raw`` folder (read-only).
All cleaned outputs are written inside ``ipl-dashboard/data/processed``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths (derived from this file, so they work regardless of the current CWD)
# ---------------------------------------------------------------------------
DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_ROOT.parent

RAW_MATCHES_PATH = PROJECT_ROOT / "data" / "raw" / "matches.csv"
RAW_DELIVERIES_PATH = PROJECT_ROOT / "data" / "raw" / "deliveries.csv"

PROCESSED_DIR = DASHBOARD_ROOT / "data" / "processed"
PROCESSED_MATCHES_PATH = PROCESSED_DIR / "matches_clean.csv"
PROCESSED_DELIVERIES_PATH = PROCESSED_DIR / "deliveries_clean.csv"
PROCESSED_MATCH_SUMMARY_PATH = PROCESSED_DIR / "match_summary.csv"

# ---------------------------------------------------------------------------
# Cleaning rules
# ---------------------------------------------------------------------------
# Requested team renames. Deccan Chargers is deliberately NOT mapped to
# Sunrisers Hyderabad.
TEAM_RENAMES: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}

SEASON_RENAMES: dict[str, int] = {
    "2007/08": 2008,
    "2009/10": 2010,
    "2020/21": 2020,
}

# All 15 venue groups approved by the user, including the five historical /
# same-ground names (Feroz Shah Kotla, Punjab Cricket Association Stadium,
# Subrata Roy Sahara Stadium, Sardar Patel Stadium, Zayed Cricket Stadium).
VENUE_ALIASES: dict[str, str] = {
    # Punctuation / city-suffix variants
    "Eden Gardens, Kolkata": "Eden Gardens",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "M Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Maharashtra Cricket Association Stadium": "Maharashtra Cricket Association Stadium, Pune",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "Himachal Pradesh Cricket Association Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    # Historical / same-ground names
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium, Pune",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",
    "Zayed Cricket Stadium, Abu Dhabi": "Sheikh Zayed Stadium",
}

CURRENT_TEAMS: tuple[str, ...] = (
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
)

TEAM_SHORT_NAMES: dict[str, str] = {
    "Chennai Super Kings": "CSK",
    "Delhi Capitals": "DC",
    "Gujarat Titans": "GT",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR",
    "Royal Challengers Bengaluru": "RCB",
    "Sunrisers Hyderabad": "SRH",
    "Deccan Chargers": "DCH",
    "Gujarat Lions": "GL",
    "Kochi Tuskers Kerala": "KTK",
    "Pune Warriors": "PWI",
    "Rising Pune Supergiant": "RPS",
}


# ---------------------------------------------------------------------------
# Cached raw loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the untouched project-level raw datasets (read-only)."""
    raw_matches = pd.read_csv(RAW_MATCHES_PATH)
    raw_deliveries = pd.read_csv(RAW_DELIVERIES_PATH)
    return raw_matches, raw_deliveries


# ---------------------------------------------------------------------------
# Pure cleaning functions
# ---------------------------------------------------------------------------
def _map_season(value: Any) -> int:
    text = str(value)
    if text in SEASON_RENAMES:
        return SEASON_RENAMES[text]
    return int(float(text))


def clean_matches(raw_matches: pd.DataFrame) -> pd.DataFrame:
    """Apply team, season, venue and date cleaning to the matches table."""
    matches = raw_matches.copy()

    matches = matches.rename(columns={"season": "season_raw", "venue": "venue_raw"})

    # Team renames across every team-bearing column.
    for column in ("team1", "team2", "toss_winner", "winner"):
        matches[column] = matches[column].replace(TEAM_RENAMES)

    # Season names such as 2007/08 become the calendar year 2008.
    matches["season"] = matches["season_raw"].map(_map_season).astype("int64")

    # Venue canonicalisation (spelling/city-suffix + same-ground renames).
    matches["venue"] = matches["venue_raw"].replace(VENUE_ALIASES)

    # Dates are ISO strings in the raw file; verify they agree with seasons.
    matches["date"] = pd.to_datetime(matches["date"], errors="raise")
    mismatched = matches["date"].dt.year.ne(matches["season"])
    if mismatched.any():
        examples = matches.loc[mismatched, ["id", "season_raw", "season", "date"]]
        raise ValueError(
            f"{int(mismatched.sum())} match date(s) do not agree with the cleaned season:\n"
            f"{examples.head().to_string(index=False)}"
        )

    ordered_columns = [
        "id",
        "date",
        "season",
        "season_raw",
        "city",
        "match_type",
        "player_of_match",
        "venue",
        "venue_raw",
        "team1",
        "team2",
        "toss_winner",
        "toss_decision",
        "winner",
        "result",
        "result_margin",
        "target_runs",
        "target_overs",
        "super_over",
        "method",
        "umpire1",
        "umpire2",
    ]
    matches = matches.loc[:, ordered_columns]
    return matches.sort_values(["date", "id"]).reset_index(drop=True)


def clean_deliveries(
    raw_deliveries: pd.DataFrame,
    matches_clean: pd.DataFrame,
) -> pd.DataFrame:
    """Apply team renames, attach season and add delivery helper flags."""
    deliveries = raw_deliveries.copy()

    for column in ("batting_team", "bowling_team"):
        deliveries[column] = deliveries[column].replace(TEAM_RENAMES)

    season_by_match = matches_clean.set_index("id")["season"]
    deliveries["season"] = deliveries["match_id"].map(season_by_match)
    if deliveries["season"].isna().any():
        missing = sorted(deliveries.loc[deliveries["season"].isna(), "match_id"].unique())
        raise ValueError(f"Deliveries reference unknown match ids: {missing[:5]}")
    deliveries["season"] = deliveries["season"].astype("int64")

    # Innings 3+ are super overs and are excluded from all batting/bowling
    # totals. In this dataset the highest innings number is 6.
    deliveries["is_super_over"] = deliveries["inning"].gt(2)

    # Ball / runs helpers used by player and team metrics.
    deliveries["is_wide"] = deliveries["extras_type"].eq("wides")
    deliveries["is_legal_ball"] = ~deliveries["extras_type"].isin(["wides", "noballs"])

    # Byes, leg-byes and penalty runs are not charged to the bowler.
    non_bowler_extras = deliveries["extras_type"].isin(["byes", "legbyes", "penalty"])
    deliveries["bowler_runs_conceded"] = np.where(
        non_bowler_extras,
        deliveries["total_runs"] - deliveries["extra_runs"],
        deliveries["total_runs"],
    ).astype("int64")

    ordered_columns = [
        "match_id",
        "season",
        "inning",
        "batting_team",
        "bowling_team",
        "over",
        "ball",
        "batter",
        "bowler",
        "non_striker",
        "batsman_runs",
        "extra_runs",
        "total_runs",
        "extras_type",
        "is_wicket",
        "player_dismissed",
        "dismissal_kind",
        "fielder",
        "is_super_over",
        "is_wide",
        "is_legal_ball",
        "bowler_runs_conceded",
    ]
    deliveries = deliveries.loc[:, ordered_columns]
    return deliveries.sort_values(
        ["match_id", "inning", "over", "ball"], kind="stable"
    ).reset_index(drop=True)


def build_match_summary(
    matches_clean: pd.DataFrame,
    deliveries_clean: pd.DataFrame,
) -> pd.DataFrame:
    """One row per match with regulation-innings totals and batting-order flags.

    Super overs are excluded from innings totals. ``total_match_runs`` is only
    populated when both regulation innings exist. ``chasing_win`` and
    ``batting_first_win`` are populated only for matches with a winner AND
    without a tied regulation score; the 14 super-over ties are therefore
    excluded from chasing / batting-first win percentages, while their winners
    remain in ``winner`` and still count in matches-won totals.
    """
    regulation = deliveries_clean.loc[~deliveries_clean["is_super_over"]]

    innings = (
        regulation.groupby(["match_id", "inning"], as_index=False)
        .agg(batting_team=("batting_team", "first"), runs=("total_runs", "sum"))
    )
    first = innings.loc[innings["inning"].eq(1), ["match_id", "batting_team", "runs"]].rename(
        columns={"batting_team": "first_batting_team", "runs": "first_innings_runs"}
    )
    second = innings.loc[innings["inning"].eq(2), ["match_id", "batting_team", "runs"]].rename(
        columns={"batting_team": "second_batting_team", "runs": "second_innings_runs"}
    )

    base_columns = [
        "id",
        "date",
        "season",
        "venue",
        "city",
        "match_type",
        "team1",
        "team2",
        "toss_winner",
        "toss_decision",
        "winner",
        "result",
        "super_over",
        "method",
        "target_overs",
        "player_of_match",
    ]
    summary = matches_clean.loc[:, base_columns].rename(columns={"id": "match_id"})

    summary = summary.merge(first, on="match_id", how="left", validate="one_to_one")
    if summary["first_innings_runs"].isna().any():
        raise ValueError("At least one match has no regulation first innings.")

    summary = summary.merge(second, on="match_id", how="left", validate="one_to_one")

    summary["has_second_innings"] = summary["second_innings_runs"].notna()
    summary["total_match_runs"] = (
        summary["first_innings_runs"] + summary["second_innings_runs"]
    ).where(summary["has_second_innings"])

    summary["is_tie"] = summary["result"].eq("tie")
    summary["is_batting_order_decisive"] = summary["winner"].notna() & ~summary["is_tie"]

    mask = summary["is_batting_order_decisive"]
    winner = summary["winner"]

    summary["chasing_win"] = np.nan
    summary["batting_first_win"] = np.nan
    summary.loc[mask, "chasing_win"] = (
        winner.loc[mask].eq(summary.loc[mask, "second_batting_team"]).astype(float)
    )
    summary.loc[mask, "batting_first_win"] = (
        winner.loc[mask].eq(summary.loc[mask, "first_batting_team"]).astype(float)
    )

    # Data-quality guard: every counted winner must be the first or second team.
    unresolved = summary.loc[mask, ["chasing_win", "batting_first_win"]].sum(axis=1).ne(1)
    if unresolved.any():
        bad = summary.loc[mask].loc[unresolved, ["match_id", "team1", "team2", "winner"]]
        raise ValueError(f"Winner is neither batting side in:\n{bad.head().to_string(index=False)}")

    summary = summary.sort_values(["date", "match_id"]).reset_index(drop=True)
    return summary


def build_cleaned_data(
    raw_matches: pd.DataFrame | None = None,
    raw_deliveries: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(matches_clean, deliveries_clean, match_summary)`` in memory."""
    if raw_matches is None or raw_deliveries is None:
        raw_matches, raw_deliveries = load_raw_data()

    matches_clean = clean_matches(raw_matches)
    deliveries_clean = clean_deliveries(raw_deliveries, matches_clean)
    match_summary = build_match_summary(matches_clean, deliveries_clean)
    return matches_clean, deliveries_clean, match_summary


def prepare_and_save() -> dict[str, Any]:
    """Build all cleaned tables and write them inside ``data/processed``."""
    matches_clean, deliveries_clean, match_summary = build_cleaned_data()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matches_clean.to_csv(PROCESSED_MATCHES_PATH, index=False, date_format="%Y-%m-%d")
    deliveries_clean.to_csv(PROCESSED_DELIVERIES_PATH, index=False)
    match_summary.to_csv(PROCESSED_MATCH_SUMMARY_PATH, index=False, date_format="%Y-%m-%d")

    # New files exist on disk; make sure cached readers pick them up next time.
    load_dashboard_data.clear()

    return {
        "matches": len(matches_clean),
        "deliveries": len(deliveries_clean),
        "match_summary": len(match_summary),
        "seasons": int(matches_clean["season"].nunique()),
        "teams": int(pd.unique(matches_clean[["team1", "team2"]].values.ravel()).size),
        "venues": int(matches_clean["venue"].nunique()),
        "processed_dir": str(PROCESSED_DIR),
    }


# ---------------------------------------------------------------------------
# Cached processed loaders used by the Streamlit app
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_match_summary() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_MATCH_SUMMARY_PATH, parse_dates=["date"])


@st.cache_data(show_spinner=False)
def load_deliveries_clean() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DELIVERIES_PATH)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cached ``(match_summary, deliveries_clean)`` for the dashboard."""
    return load_match_summary(), load_deliveries_clean()


if __name__ == "__main__":
    info = prepare_and_save()
    print("Processed data written:")
    for key, value in info.items():
        print(f"  {key}: {value}")
