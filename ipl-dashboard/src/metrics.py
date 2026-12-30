"""All dashboard calculations for IPL Cricket Analytics.

Filter semantics (approved by the user):

* Global ``team`` filter = matches involving that team for match-level views
  (match counts, season chart, venue card, wins-by-batting-order donut,
  champions table, head-to-head/toss context).
* For batting metrics (runs, fours, sixes, top run scorers, highest totals),
  a team filter keeps only that team's batting.
* For bowling metrics (wickets, top wicket takers), a team filter keeps only
  that team's bowling.
* Chasing / batting-first win percentages and the batting-order donut exclude
  both no-result matches and the 14 tied matches decided by super over.
  Matches won (including super-over winners) still include those 14 matches.
* The champions table applies Season and Team filters only, never Venue.
* Super overs (innings > 2) are excluded from every batting/bowling total.
* Lowest team totals only count completed innings (all out or full 20
  overs) from full-length, non-DLS matches.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .data_prep import (
    CURRENT_TEAMS,
    TEAM_SHORT_NAMES,
)

# Total wickets: all dismissals except retired hurt / retired not out.
TOTAL_WICKET_EXCLUSIONS: tuple[str, ...] = ("retired hurt", "retired not out")

# Bowler wickets: exclude these dismissal kinds.
BOWLER_WICKET_EXCLUSIONS: tuple[str, ...] = (
    "run out",
    "retired hurt",
    "retired not out",
    "retired out",
    "obstructing the field",
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _pct(numerator: float, denominator: float) -> float | None:
    if denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator) * 100.0


def filter_options(matches: pd.DataFrame) -> dict[str, list[Any]]:
    """Dropdown options derived from the cleaned match table."""
    teams = sorted(set(matches["team1"].dropna()) | set(matches["team2"].dropna()))
    return {
        "seasons": sorted(int(s) for s in matches["season"].dropna().unique()),
        "teams": teams,
        "venues": sorted(matches["venue"].dropna().unique().tolist()),
    }


def filter_matches(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Filter matches by season, team involvement and venue."""
    filtered = matches
    if season is not None:
        filtered = filtered.loc[filtered["season"].eq(int(season))]
    if venue is not None:
        filtered = filtered.loc[filtered["venue"].eq(venue)]
    if team is not None:
        filtered = filtered.loc[
            filtered["team1"].eq(team) | filtered["team2"].eq(team)
        ]
    return filtered.copy()


def _regulation_rows(deliveries: pd.DataFrame, match_ids: Iterable[Any]) -> pd.DataFrame:
    """Regulation-innings deliveries (super overs removed) for match ids."""
    ids = pd.Index(match_ids)
    if len(ids) == 0:
        return deliveries.iloc[0:0].copy()
    mask = ~deliveries["is_super_over"] & deliveries["match_id"].isin(ids)
    return deliveries.loc[mask].copy()


def _batting_rows(
    deliveries: pd.DataFrame,
    match_ids: Iterable[Any],
    team: str | None = None,
) -> pd.DataFrame:
    """Batting rows; with a team filter, only that team's batting."""
    rows = _regulation_rows(deliveries, match_ids)
    if team is not None:
        rows = rows.loc[rows["batting_team"].eq(team)].copy()
    return rows


def _bowling_rows(
    deliveries: pd.DataFrame,
    match_ids: Iterable[Any],
    team: str | None = None,
) -> pd.DataFrame:
    """Bowling rows; with a team filter, only that team's bowling."""
    rows = _regulation_rows(deliveries, match_ids)
    if team is not None:
        rows = rows.loc[rows["bowling_team"].eq(team)].copy()
    return rows


def _boundary_mask(rows: pd.DataFrame, runs: int) -> pd.Series:
    """Batter's own 4s or 6s, excluding any 'non boundary' flagged ball."""
    mask = rows["batsman_runs"].eq(runs)
    if "extras_type" in rows.columns:
        mask = mask & ~rows["extras_type"].fillna("").eq("non boundary")
    if "non_boundary" in rows.columns:
        mask = mask & ~rows["non_boundary"].fillna(False).astype(bool)
    return mask


def _total_wicket_mask(rows: pd.DataFrame) -> pd.Series:
    return rows["is_wicket"].eq(1) & ~rows["dismissal_kind"].isin(TOTAL_WICKET_EXCLUSIONS)


def _bowler_wicket_mask(rows: pd.DataFrame) -> pd.Series:
    return rows["is_wicket"].eq(1) & ~rows["dismissal_kind"].isin(BOWLER_WICKET_EXCLUSIONS)


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
def compute_kpis(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> dict[str, int]:
    """Six overview KPIs for the current filters.

    With no matching matches every KPI is 0.
    """
    filtered_matches = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered_matches.empty:
        return {
            "total_matches": 0,
            "total_runs": 0,
            "fours": 0,
            "sixes": 0,
            "wickets": 0,
            "seasons": 0,
        }

    match_ids = filtered_matches["match_id"]
    batting = _batting_rows(deliveries, match_ids, team=team)
    bowling = _bowling_rows(deliveries, match_ids, team=team)

    return {
        "total_matches": int(len(filtered_matches)),
        "total_runs": int(batting["total_runs"].sum()),
        "fours": int(_boundary_mask(batting, 4).sum()),
        "sixes": int(_boundary_mask(batting, 6).sum()),
        "wickets": int(_total_wicket_mask(bowling).sum()),
        "seasons": int(filtered_matches["season"].nunique()),
    }


# ---------------------------------------------------------------------------
# Teams and seasons
# ---------------------------------------------------------------------------
TEAM_TABLE_COLUMNS = ["team", "played", "wins", "win_pct"]


def team_wins_table(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """All teams appearing in the filtered matches, with wins in those matches.

    Wins include super-over winners because ``winner`` already reflects them.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(TEAM_TABLE_COLUMNS)

    appearances = pd.concat(
        [filtered["team1"], filtered["team2"]], ignore_index=True
    ).value_counts()
    wins = filtered["winner"].dropna().value_counts()

    teams = sorted(set(appearances.index) | set(wins.index))
    table = pd.DataFrame(
        {
            "team": teams,
            "played": [int(appearances.get(t, 0)) for t in teams],
            "wins": [int(wins.get(t, 0)) for t in teams],
        }
    )
    table["win_pct"] = np.where(
        table["played"].gt(0), table["wins"] / table["played"] * 100.0, np.nan
    )
    return table.sort_values(
        ["wins", "win_pct", "team"], ascending=[False, False, True]
    ).reset_index(drop=True)


def top_teams_by_wins(
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Top ``n`` teams by wins. With a team filter, only that team is ranked."""
    table = team_wins_table(matches, season=season, team=team, venue=venue)
    if table.empty:
        return table
    if team is not None:
        table = table.loc[table["team"].eq(team)]
    return table.head(n).reset_index(drop=True)


SEASON_SUMMARY_COLUMNS = [
    "season",
    "matches",
    "matches_with_both_innings",
    "avg_total_runs",
    "avg_first_innings",
    "avg_second_innings",
    "batting_order_decisive",
    "chasing_win_pct",
    "batting_first_win_pct",
]


def season_summary(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Per-season match counts, avg total runs and chasing/batting-first win %.

    ``team`` is match involvement. ``avg_total_runs`` uses matches where both
    regulation innings exist. Chasing/batting-first win % excludes no-results
    and the 14 tied super-over matches.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(SEASON_SUMMARY_COLUMNS)

    records: list[dict[str, Any]] = []
    for season_value, group in filtered.groupby("season", sort=True):
        batting_order = group.loc[group["is_batting_order_decisive"]]
        decisive_count = int(len(batting_order))
        total_with_both = group["total_match_runs"].notna().sum()

        records.append(
            {
                "season": int(season_value),
                "matches": int(len(group)),
                "matches_with_both_innings": int(total_with_both),
                "avg_total_runs": (
                    float(group["total_match_runs"].mean()) if total_with_both else np.nan
                ),
                "avg_first_innings": float(group["first_innings_runs"].mean()),
                "avg_second_innings": (
                    float(group["second_innings_runs"].mean())
                    if group["second_innings_runs"].notna().any()
                    else np.nan
                ),
                "batting_order_decisive": decisive_count,
                "chasing_win_pct": (
                    float(batting_order["chasing_win"].mean() * 100.0)
                    if decisive_count
                    else np.nan
                ),
                "batting_first_win_pct": (
                    float(batting_order["batting_first_win"].mean() * 100.0)
                    if decisive_count
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(records, columns=SEASON_SUMMARY_COLUMNS).reset_index(drop=True)


CHAMPIONS_COLUMNS = ["team", "titles", "seasons", "seasons_label"]


def champions_table(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
) -> pd.DataFrame:
    """IPL titles by team from Final winners.

    Applies Season and Team filters only. Venue is deliberately not a
    parameter. With ``team`` set, only that team's titles are returned.
    """
    finals = matches.loc[matches["match_type"].eq("Final")].copy()
    if season is not None:
        finals = finals.loc[finals["season"].eq(int(season))]
    if team is not None:
        finals = finals.loc[finals["winner"].eq(team)]
    finals = finals.dropna(subset=["winner"])

    if finals.empty:
        return _empty_frame(CHAMPIONS_COLUMNS)

    rows = []
    for winner, group in finals.groupby("winner"):
        years = sorted(int(y) for y in group["season"].tolist())
        rows.append(
            {
                "team": winner,
                "titles": int(len(years)),
                "seasons": years,
                "seasons_label": ", ".join(str(y) for y in years),
            }
        )
    table = pd.DataFrame(rows, columns=CHAMPIONS_COLUMNS)
    return table.sort_values(
        ["titles", "team"], ascending=[False, True]
    ).reset_index(drop=True)


def wins_by_batting_order(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Wins split by batting first vs chasing for the donut chart.

    Excludes no-result matches and the 14 tied matches decided by super over.
    With a team filter, considers matches involving that team and counts all
    match wins by batting order in those matches.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    counted = filtered.loc[filtered["is_batting_order_decisive"]]
    batting_first_wins = int(counted["batting_first_win"].sum())
    chasing_wins = int(counted["chasing_win"].sum())
    total_wins = batting_first_wins + chasing_wins

    return {
        "batting_first_wins": batting_first_wins,
        "chasing_wins": chasing_wins,
        "total_wins": total_wins,
        "batting_first_pct": _pct(batting_first_wins, total_wins),
        "chasing_pct": _pct(chasing_wins, total_wins),
    }


# ---------------------------------------------------------------------------
# Player leaderboards (overview)
# ---------------------------------------------------------------------------
BATTING_LEADERBOARD_COLUMNS = [
    "batter",
    "runs",
    "innings",
    "balls_faced",
    "strike_rate",
    "fours",
    "sixes",
]

BOWLING_LEADERBOARD_COLUMNS = [
    "bowler",
    "wickets",
    "innings",
    "balls_bowled",
    "overs",
    "runs_conceded",
    "economy",
]


def top_run_scorers(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Top run scorers. With a team filter, only that team's batters count."""
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    batting = _batting_rows(deliveries, filtered["match_id"], team=team)
    if batting.empty:
        return _empty_frame(BATTING_LEADERBOARD_COLUMNS)

    batting = batting.assign(
        is_four=_boundary_mask(batting, 4),
        is_six=_boundary_mask(batting, 6),
        is_ball_faced=~batting["is_wide"].astype(bool),
    )
    table = (
        batting.groupby("batter", as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            innings=("match_id", "nunique"),
            balls_faced=("is_ball_faced", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )
        .astype(
            {
                "runs": "int64",
                "innings": "int64",
                "balls_faced": "int64",
                "fours": "int64",
                "sixes": "int64",
            }
        )
    )
    table["strike_rate"] = np.where(
        table["balls_faced"].gt(0),
        table["runs"] / table["balls_faced"] * 100.0,
        np.nan,
    )
    table = table.sort_values(
        ["runs", "innings", "batter"], ascending=[False, True, True]
    )
    return table.loc[:, BATTING_LEADERBOARD_COLUMNS].head(n).reset_index(drop=True)


def top_wicket_takers(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Top wicket takers (bowler wickets). With a team filter, only that team's bowlers count."""
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    bowling = _bowling_rows(deliveries, filtered["match_id"], team=team)
    if bowling.empty:
        return _empty_frame(BOWLING_LEADERBOARD_COLUMNS)

    bowling = bowling.assign(is_bowler_wicket=_bowler_wicket_mask(bowling))
    table = (
        bowling.groupby("bowler", as_index=False)
        .agg(
            wickets=("is_bowler_wicket", "sum"),
            innings=("match_id", "nunique"),
            balls_bowled=("is_legal_ball", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
        )
        .astype(
            {
                "wickets": "int64",
                "innings": "int64",
                "balls_bowled": "int64",
                "runs_conceded": "int64",
            }
        )
    )
    table["overs"] = table["balls_bowled"] / 6.0
    table["economy"] = np.where(
        table["balls_bowled"].gt(0),
        table["runs_conceded"] / (table["balls_bowled"] / 6.0),
        np.nan,
    )
    table = table.sort_values(
        ["wickets", "economy", "bowler"],
        ascending=[False, True, True],
        na_position="last",
    )
    return table.loc[:, BOWLING_LEADERBOARD_COLUMNS].head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Venue metrics
# ---------------------------------------------------------------------------
def venue_card(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> dict[str, Any] | None:
    """Venue summary card.

    If ``venue`` is given, that venue is shown (or ``None`` when it has no
    matching matches). If ``venue`` is ``None`` (All), the most-used venue in
    the current Season/Team-filtered match set is used. ``None`` means no
    matching venue data.
    """
    base = filter_matches(matches, season=season, team=team)
    if venue is not None:
        selected = base.loc[base["venue"].eq(venue)].copy()
        is_fallback = False
    else:
        if base.empty:
            return None
        counts = (
            base.groupby("venue").size().rename("matches").reset_index()
            .sort_values(["matches", "venue"], ascending=[False, True])
        )
        venue_name = counts.iloc[0]["venue"]
        selected = base.loc[base["venue"].eq(venue_name)].copy()
        is_fallback = True

    if selected.empty:
        return None

    venue_name = selected.iloc[0]["venue"]
    batting_order = selected.loc[selected["is_batting_order_decisive"]]
    decisive_count = int(len(batting_order))
    chasing_wins = int(batting_order["chasing_win"].sum())
    first_wins = int(batting_order["batting_first_win"].sum())

    return {
        "venue": venue_name,
        "matches": int(len(selected)),
        "avg_first_innings": float(selected["first_innings_runs"].mean()),
        "avg_second_innings": (
            float(selected["second_innings_runs"].mean())
            if selected["second_innings_runs"].notna().any()
            else None
        ),
        "avg_total_runs": (
            float(selected["total_match_runs"].mean())
            if selected["total_match_runs"].notna().any()
            else None
        ),
        "batting_order_decisive": decisive_count,
        "chasing_wins": chasing_wins,
        "batting_first_wins": first_wins,
        "chasing_win_pct": _pct(chasing_wins, decisive_count),
        "batting_first_win_pct": _pct(first_wins, decisive_count),
        "is_fallback": is_fallback,
    }


VENUE_TOTALS_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "batting_team",
    "opponent",
    "innings",
    "runs",
]


def venue_highest_totals(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Highest regulation innings totals for Venue Insights.

    With a team filter, only that team's batting totals are included.
    Super-over totals are never included.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    regulation = _regulation_rows(deliveries, filtered["match_id"])
    if regulation.empty or filtered.empty:
        return _empty_frame(VENUE_TOTALS_COLUMNS)

    innings = (
        regulation.groupby(["match_id", "inning"], as_index=False)
        .agg(
            batting_team=("batting_team", "first"),
            runs=("total_runs", "sum"),
        )
    )
    if team is not None:
        innings = innings.loc[innings["batting_team"].eq(team)].copy()
    if innings.empty:
        return _empty_frame(VENUE_TOTALS_COLUMNS)

    meta = filtered.loc[:, ["match_id", "season", "date", "venue", "team1", "team2"]]
    combined = innings.merge(meta, on="match_id", how="left", validate="many_to_one")
    combined = combined.rename(columns={"inning": "innings"})
    combined["opponent"] = np.where(
        combined["batting_team"].eq(combined["team1"]),
        combined["team2"],
        combined["team1"],
    )
    combined = combined.sort_values(
        ["runs", "season", "match_id", "innings"],
        ascending=[False, False, True, True],
    )
    return combined.loc[:, VENUE_TOTALS_COLUMNS].head(n).reset_index(drop=True)


VENUE_DIRECTORY_COLUMNS = [
    "venue",
    "city",
    "matches",
    "first_season",
    "last_season",
]


def venue_directory(matches: pd.DataFrame) -> pd.DataFrame:
    """Venue list with match counts, city and season span (most-used first).

    ``city`` is the most common non-null city recorded for the venue (blank
    when the raw data has no city, e.g. some neutral venues).
    """
    records: list[dict[str, Any]] = []
    if not matches.empty:
        for venue, group in matches.groupby("venue", sort=True):
            if not isinstance(venue, str) or not venue:
                continue
            seasons = sorted(int(s) for s in group["season"].dropna().unique())
            if not seasons:
                continue
            cities = group["city"].dropna()
            records.append(
                {
                    "venue": venue,
                    "city": str(cities.mode().iloc[0]) if not cities.empty else "",
                    "matches": int(len(group)),
                    "first_season": seasons[0],
                    "last_season": seasons[-1],
                }
            )
    table = pd.DataFrame(records, columns=VENUE_DIRECTORY_COLUMNS)
    if table.empty:
        return table
    return table.sort_values(
        ["matches", "venue"], ascending=[False, True]
    ).reset_index(drop=True)


def venue_options(matches: pd.DataFrame) -> list[str]:
    """Venue dropdown options: most-used venue first, then venue name."""
    return venue_directory(matches)["venue"].tolist()


VENUE_SCORING_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "batting_team",
    "opponent",
    "innings",
    "runs",
    "balls",
    "wickets",
    "all_out",
]


def venue_scoring_totals(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Highest and lowest regulation innings totals for Venue Insights.

    Both tables only use regulation innings from decided matches (``winner``
    known); super overs are excluded. ``highest`` ranks every such innings by
    runs. ``lowest`` only ranks completed innings from full-length, non-DLS
    matches: the batting side was all out (10 total wickets) or faced all 120
    legal balls, with no D/L method and a 20-over target. With a team filter,
    only that team's batting innings are included.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    decided = filtered.loc[filtered["winner"].notna()]
    empty = _empty_frame(VENUE_SCORING_COLUMNS)
    if decided.empty:
        return {"highest": empty.copy(), "lowest": empty.copy()}

    rows = _regulation_rows(deliveries, decided["match_id"]).copy()
    if rows.empty:
        return {"highest": empty.copy(), "lowest": empty.copy()}
    rows["_total_wicket"] = _total_wicket_mask(rows)

    innings = (
        rows.groupby(["match_id", "inning"], as_index=False)
        .agg(
            batting_team=("batting_team", "first"),
            opponent=("bowling_team", "first"),
            runs=("total_runs", "sum"),
            balls=("is_legal_ball", "sum"),
            wickets=("_total_wicket", "sum"),
        )
        .rename(columns={"inning": "innings"})
    )
    if team is not None:
        innings = innings.loc[innings["batting_team"].eq(team)].copy()
        if innings.empty:
            return {"highest": empty.copy(), "lowest": empty.copy()}

    meta = decided.loc[
        :, ["match_id", "season", "date", "venue", "method", "target_overs"]
    ]
    combined = innings.merge(meta, on="match_id", how="left", validate="many_to_one")
    for column in ("runs", "balls", "wickets"):
        combined[column] = combined[column].astype("int64")
    combined["all_out"] = combined["wickets"].ge(10)

    highest = (
        combined.sort_values(
            ["runs", "season", "match_id", "innings"],
            ascending=[False, False, True, True],
        )
        .loc[:, VENUE_SCORING_COLUMNS]
        .head(n)
        .reset_index(drop=True)
    )

    completed = combined.loc[
        combined["method"].isna()
        & combined["target_overs"].eq(20.0)
        & (combined["wickets"].ge(10) | combined["balls"].ge(120))
    ]
    lowest = (
        completed.sort_values(
            ["runs", "season", "match_id", "innings"],
            ascending=[True, False, True, True],
        )
        .loc[:, VENUE_SCORING_COLUMNS]
        .head(n)
        .reset_index(drop=True)
    )
    return {"highest": highest, "lowest": lowest}


VENUE_TEAM_RECORD_COLUMNS = [
    "team",
    "played",
    "wins",
    "losses",
    "no_result",
    "win_pct",
]


def venue_team_records(
    matches: pd.DataFrame,
    season: int | None = None,
    venue: str | None = None,
    team: str | None = None,
) -> pd.DataFrame:
    """Win/loss record of every team at a venue (optionally by season).

    Win % = wins / matches played; no-result matches count as played but as
    neither wins nor losses. Sorted by wins, then win %, then matches played,
    then team name. With a team filter only that team's row is returned.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(VENUE_TEAM_RECORD_COLUMNS)

    home = filtered.loc[:, ["team1", "team2", "winner"]].rename(
        columns={"team1": "team", "team2": "opponent"}
    )
    away = filtered.loc[:, ["team2", "team1", "winner"]].rename(
        columns={"team2": "team", "team1": "opponent"}
    )
    appearances = pd.concat([home, away], ignore_index=True)
    if team is not None:
        appearances = appearances.loc[appearances["team"].eq(team)]
    if appearances.empty:
        return _empty_frame(VENUE_TEAM_RECORD_COLUMNS)

    result = appearances["winner"]
    appearances["_win"] = result.notna() & result.eq(appearances["team"])
    appearances["_loss"] = result.notna() & ~result.eq(appearances["team"])
    appearances["_no_result"] = result.isna()
    table = (
        appearances.groupby("team", as_index=False)
        .agg(
            played=("team", "size"),
            wins=("_win", "sum"),
            losses=("_loss", "sum"),
            no_result=("_no_result", "sum"),
        )
        .astype(
            {
                "played": "int64",
                "wins": "int64",
                "losses": "int64",
                "no_result": "int64",
            }
        )
    )
    table["win_pct"] = [
        _pct(int(wins), int(played))
        for wins, played in zip(table["wins"], table["played"])
    ]
    table = table.sort_values(
        ["wins", "win_pct", "played", "team"],
        ascending=[False, False, False, True],
        na_position="last",
    )
    return table.loc[:, VENUE_TEAM_RECORD_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# All-time records and season cap winners (Venue Insights & Records)
# ---------------------------------------------------------------------------
RECORD_HIGHEST_SCORE_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "batter",
    "batting_team",
    "opponent",
    "innings",
    "runs",
    "balls",
    "strike_rate",
    "dismissed",
    "not_out",
]


def record_highest_scores(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Highest individual batting innings in regulation play.

    Super overs are excluded. ``not_out`` is True when the batter was not
    dismissed (retired hurt / retired not out count as not out). Ranked by
    runs, then fewer balls faced, then most recent match. With a team filter,
    only that team's batters are included.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    rows = _regulation_rows(deliveries, filtered["match_id"]).copy()
    if rows.empty:
        return _empty_frame(RECORD_HIGHEST_SCORE_COLUMNS)
    if team is not None:
        rows = rows.loc[rows["batting_team"].eq(team)].copy()
        if rows.empty:
            return _empty_frame(RECORD_HIGHEST_SCORE_COLUMNS)

    rows["_ball_faced"] = ~rows["is_wide"].astype(bool)
    rows["_dismissed"] = (
        rows["player_dismissed"].eq(rows["batter"])
        & rows["is_wicket"].eq(1)
        & ~rows["dismissal_kind"].isin(TOTAL_WICKET_EXCLUSIONS)
    )
    innings = (
        rows.groupby(["match_id", "inning", "batter"], as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("_ball_faced", "sum"),
            batting_team=("batting_team", "first"),
            opponent=("bowling_team", "first"),
            dismissed=("_dismissed", "max"),
        )
        .astype({"runs": "int64", "balls": "int64"})
        .rename(columns={"inning": "innings"})
    )
    meta = filtered.loc[:, ["match_id", "season", "date", "venue"]]
    combined = innings.merge(meta, on="match_id", how="left", validate="many_to_one")
    combined["strike_rate"] = np.where(
        combined["balls"].gt(0),
        combined["runs"] / combined["balls"] * 100.0,
        np.nan,
    )
    combined["dismissed"] = combined["dismissed"].astype(bool)
    combined["not_out"] = ~combined["dismissed"]
    combined = combined.sort_values(
        ["runs", "balls", "date", "match_id", "innings", "batter"],
        ascending=[False, True, False, True, True, True],
    )
    return combined.loc[:, RECORD_HIGHEST_SCORE_COLUMNS].head(n).reset_index(drop=True)


RECORD_BEST_BOWLING_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "bowler",
    "bowling_team",
    "opponent",
    "innings",
    "wickets",
    "runs_conceded",
    "balls",
    "economy",
]


def record_best_bowling(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Best individual bowling figures in one regulation innings.

    Wickets follow the bowler-wicket rule (run outs, retired and obstructing
    the field excluded); super overs are excluded. Ranked by wickets, then
    fewest runs conceded, then fewest balls bowled, then most recent match.
    With a team filter, only that team's bowlers are included.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    rows = _regulation_rows(deliveries, filtered["match_id"]).copy()
    if rows.empty:
        return _empty_frame(RECORD_BEST_BOWLING_COLUMNS)
    if team is not None:
        rows = rows.loc[rows["bowling_team"].eq(team)].copy()
        if rows.empty:
            return _empty_frame(RECORD_BEST_BOWLING_COLUMNS)

    rows["_bowler_wicket"] = _bowler_wicket_mask(rows)
    innings = (
        rows.groupby(["match_id", "inning", "bowler"], as_index=False)
        .agg(
            wickets=("_bowler_wicket", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
            balls=("is_legal_ball", "sum"),
            bowling_team=("bowling_team", "first"),
            opponent=("batting_team", "first"),
        )
        .astype({"wickets": "int64", "runs_conceded": "int64", "balls": "int64"})
        .rename(columns={"inning": "innings"})
    )
    meta = filtered.loc[:, ["match_id", "season", "date", "venue"]]
    combined = innings.merge(meta, on="match_id", how="left", validate="many_to_one")
    combined["economy"] = np.where(
        combined["balls"].gt(0),
        combined["runs_conceded"] / (combined["balls"] / 6.0),
        np.nan,
    )
    combined = combined.sort_values(
        ["wickets", "runs_conceded", "balls", "date", "match_id", "innings", "bowler"],
        ascending=[False, True, True, False, True, True, True],
    )
    return (
        combined.loc[:, RECORD_BEST_BOWLING_COLUMNS].head(n).reset_index(drop=True)
    )


RECORD_BIG_RUN_WIN_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "winner",
    "opponent",
    "margin_runs",
    "first_innings_runs",
    "second_innings_runs",
]


def record_biggest_run_wins(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Largest all-time winning margins by runs.

    Full-length, non-DLS matches only: the winner batted first, the second
    innings was completed (120 legal balls or all out), there is no D/L
    method and the target was 20 overs. Margin = first-innings runs minus
    second-innings runs.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    candidates = filtered.loc[
        filtered["result"].eq("runs")
        & filtered["winner"].notna()
        & filtered["winner"].eq(filtered["first_batting_team"])
        & filtered["second_innings_runs"].notna()
        & filtered["method"].isna()
        & filtered["target_overs"].eq(20.0)
    ].copy()
    if team is not None:
        candidates = candidates.loc[candidates["winner"].eq(team)].copy()
    if candidates.empty:
        return _empty_frame(RECORD_BIG_RUN_WIN_COLUMNS)

    rows = _regulation_rows(deliveries, candidates["match_id"])
    second = rows.loc[rows["inning"].eq(2)].copy()
    if second.empty:
        return _empty_frame(RECORD_BIG_RUN_WIN_COLUMNS)
    second["_wicket"] = _total_wicket_mask(second)
    stats = second.groupby("match_id").agg(
        balls=("is_legal_ball", "sum"),
        wickets=("_wicket", "sum"),
    )
    candidates = candidates.join(stats, on="match_id")
    complete = (
        candidates["balls"].fillna(0).ge(120)
        | candidates["wickets"].fillna(0).ge(10)
    )
    candidates = candidates.loc[complete].copy()
    if candidates.empty:
        return _empty_frame(RECORD_BIG_RUN_WIN_COLUMNS)

    candidates["margin_runs"] = (
        candidates["first_innings_runs"] - candidates["second_innings_runs"]
    ).astype(int)
    candidates["opponent"] = np.where(
        candidates["team1"].eq(candidates["winner"]),
        candidates["team2"],
        candidates["team1"],
    )
    candidates = candidates.sort_values(
        ["margin_runs", "date", "match_id"],
        ascending=[False, False, True],
    )
    return (
        candidates.loc[:, RECORD_BIG_RUN_WIN_COLUMNS].head(n).reset_index(drop=True)
    )


RECORD_BIG_WKT_WIN_COLUMNS = [
    "match_id",
    "season",
    "date",
    "venue",
    "winner",
    "opponent",
    "wickets_left",
    "balls_left",
    "balls_faced",
    "wickets_lost",
]


def record_biggest_wicket_wins(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    n: int = 5,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Largest all-time winning margins by wickets.

    Full-length, non-DLS chases only (no D/L method and a 20-over target);
    the winner batted second. Ranked by wickets left, then balls left, then
    most recent match.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    candidates = filtered.loc[
        filtered["result"].eq("wickets")
        & filtered["winner"].notna()
        & filtered["method"].isna()
        & filtered["target_overs"].eq(20.0)
    ].copy()
    if team is not None:
        candidates = candidates.loc[candidates["winner"].eq(team)].copy()
    if candidates.empty:
        return _empty_frame(RECORD_BIG_WKT_WIN_COLUMNS)

    winner_by_match = candidates.set_index("match_id")["winner"]
    rows = _regulation_rows(deliveries, candidates["match_id"]).copy()
    rows["_winner"] = rows["match_id"].map(winner_by_match)
    chase = rows.loc[rows["batting_team"].eq(rows["_winner"])].copy()
    if chase.empty:
        return _empty_frame(RECORD_BIG_WKT_WIN_COLUMNS)
    chase["_wicket"] = _total_wicket_mask(chase)
    stats = chase.groupby("match_id").agg(
        balls_faced=("is_legal_ball", "sum"),
        wickets_lost=("_wicket", "sum"),
    )
    candidates = candidates.join(stats, on="match_id")
    candidates = candidates.loc[candidates["balls_faced"].notna()].copy()
    if candidates.empty:
        return _empty_frame(RECORD_BIG_WKT_WIN_COLUMNS)

    candidates["balls_faced"] = candidates["balls_faced"].astype("int64")
    candidates["wickets_lost"] = candidates["wickets_lost"].astype("int64")
    candidates["wickets_left"] = 10 - candidates["wickets_lost"]
    candidates["balls_left"] = (120 - candidates["balls_faced"]).clip(lower=0).astype("int64")
    candidates["opponent"] = np.where(
        candidates["team1"].eq(candidates["winner"]),
        candidates["team2"],
        candidates["team1"],
    )
    candidates = candidates.sort_values(
        ["wickets_left", "balls_left", "date", "match_id"],
        ascending=[False, False, False, True],
    )
    return (
        candidates.loc[:, RECORD_BIG_WKT_WIN_COLUMNS]
        .head(n)
        .reset_index(drop=True)
    )


ORANGE_CAP_COLUMNS = [
    "season",
    "player",
    "team",
    "runs",
    "innings",
    "balls_faced",
    "strike_rate",
]
PURPLE_CAP_COLUMNS = [
    "season",
    "player",
    "team",
    "wickets",
    "innings",
    "balls_bowled",
    "runs_conceded",
    "economy",
]
CAP_WINNERS_COLUMNS = [
    "season",
    "orange_player",
    "orange_team",
    "orange_runs",
    "orange_strike_rate",
    "purple_player",
    "purple_team",
    "purple_wickets",
    "purple_economy",
]


def orange_cap_by_season(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    season: int | None = None,
) -> pd.DataFrame:
    """Orange Cap winner (leading run scorer) for every season in scope.

    Runs are regulation batting runs (super overs excluded, wides do not count
    as balls faced for strike rate). Ties break on fewer innings, then player
    name. Team is the side the player scored most runs for that season.
    """
    filtered = filter_matches(matches, season=season)
    rows = _regulation_rows(deliveries, filtered["match_id"])
    if rows.empty:
        return _empty_frame(ORANGE_CAP_COLUMNS)

    rows = rows.assign(_ball_faced=~rows["is_wide"].astype(bool))
    totals = (
        rows.groupby(["season", "batter"], as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            innings=("match_id", "nunique"),
            balls_faced=("_ball_faced", "sum"),
        )
        .astype(
            {
                "season": "int64",
                "runs": "int64",
                "innings": "int64",
                "balls_faced": "int64",
            }
        )
    )
    totals["strike_rate"] = np.where(
        totals["balls_faced"].gt(0),
        totals["runs"] / totals["balls_faced"] * 100.0,
        np.nan,
    )
    team_runs = (
        rows.groupby(["season", "batter", "batting_team"], as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            balls_faced=("_ball_faced", "sum"),
        )
        .sort_values(
            ["season", "batter", "runs", "balls_faced", "batting_team"],
            ascending=[True, True, False, True, True],
        )
    )
    team_choice = (
        team_runs.drop_duplicates(["season", "batter"])
        .loc[:, ["season", "batter", "batting_team"]]
        .rename(columns={"batting_team": "team"})
    )
    totals = totals.merge(
        team_choice, on=["season", "batter"], how="left", validate="one_to_one"
    )
    winners = (
        totals.sort_values(
            ["season", "runs", "innings", "batter"],
            ascending=[True, False, True, True],
        )
        .drop_duplicates("season")
        .rename(columns={"batter": "player"})
    )
    return winners.loc[:, ORANGE_CAP_COLUMNS].reset_index(drop=True)


def purple_cap_by_season(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    season: int | None = None,
) -> pd.DataFrame:
    """Purple Cap winner (leading wicket taker) for every season in scope.

    Wickets follow the bowler-wicket rule and super overs are excluded. Ties
    break on lower economy, then player name. Team is the side the player took
    most wickets for that season.
    """
    filtered = filter_matches(matches, season=season)
    rows = _regulation_rows(deliveries, filtered["match_id"])
    if rows.empty:
        return _empty_frame(PURPLE_CAP_COLUMNS)

    rows = rows.assign(_bowler_wicket=_bowler_wicket_mask(rows))
    totals = (
        rows.groupby(["season", "bowler"], as_index=False)
        .agg(
            wickets=("_bowler_wicket", "sum"),
            innings=("match_id", "nunique"),
            balls_bowled=("is_legal_ball", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
        )
        .astype(
            {
                "season": "int64",
                "wickets": "int64",
                "innings": "int64",
                "balls_bowled": "int64",
                "runs_conceded": "int64",
            }
        )
    )
    totals["economy"] = np.where(
        totals["balls_bowled"].gt(0),
        totals["runs_conceded"] / (totals["balls_bowled"] / 6.0),
        np.nan,
    )
    team_stats = rows.groupby(
        ["season", "bowler", "bowling_team"], as_index=False
    ).agg(
        wickets=("_bowler_wicket", "sum"),
        balls=("is_legal_ball", "sum"),
        runs=("bowler_runs_conceded", "sum"),
    )
    team_stats["economy"] = np.where(
        team_stats["balls"].gt(0),
        team_stats["runs"] / (team_stats["balls"] / 6.0),
        np.nan,
    )
    team_stats = team_stats.sort_values(
        ["season", "bowler", "wickets", "economy", "balls", "bowling_team"],
        ascending=[True, True, False, True, True, True],
        na_position="last",
    )
    team_choice = (
        team_stats.drop_duplicates(["season", "bowler"])
        .loc[:, ["season", "bowler", "bowling_team"]]
        .rename(columns={"bowling_team": "team"})
    )
    totals = totals.merge(
        team_choice, on=["season", "bowler"], how="left", validate="one_to_one"
    )
    winners = (
        totals.sort_values(
            ["season", "wickets", "economy", "bowler"],
            ascending=[True, False, True, True],
            na_position="last",
        )
        .drop_duplicates("season")
        .rename(columns={"bowler": "player"})
    )
    return winners.loc[:, PURPLE_CAP_COLUMNS].reset_index(drop=True)


def cap_winners_by_season(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    season: int | None = None,
) -> pd.DataFrame:
    """Orange Cap and Purple Cap winners merged side by side by season."""
    orange = orange_cap_by_season(deliveries, matches, season=season)
    purple = purple_cap_by_season(deliveries, matches, season=season)
    if orange.empty and purple.empty:
        return _empty_frame(CAP_WINNERS_COLUMNS)
    left = orange.loc[
        :, ["season", "player", "team", "runs", "strike_rate"]
    ].rename(
        columns={
            "player": "orange_player",
            "team": "orange_team",
            "runs": "orange_runs",
            "strike_rate": "orange_strike_rate",
        }
    )
    right = purple.loc[:, ["season", "player", "team", "wickets", "economy"]].rename(
        columns={
            "player": "purple_player",
            "team": "purple_team",
            "wickets": "purple_wickets",
            "economy": "purple_economy",
        }
    )
    merged = left.merge(right, on="season", how="outer", validate="one_to_one")
    return (
        merged.loc[:, CAP_WINNERS_COLUMNS]
        .sort_values("season")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Team Analysis metrics
# ---------------------------------------------------------------------------
TEAM_SEASON_COLUMNS = ["season", "played", "wins", "losses", "no_result", "win_pct"]


def team_season_summary(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Wins and win % by season for one team (wins / matches played).

    Wins include super-over winners. No-result matches count as played but not
    as wins or losses.
    """
    filtered = filter_matches(matches, season=season, venue=venue)
    filtered = filtered.loc[
        filtered["team1"].eq(team) | filtered["team2"].eq(team)
    ]
    if filtered.empty:
        return _empty_frame(TEAM_SEASON_COLUMNS)

    records: list[dict[str, Any]] = []
    for season_value, group in filtered.groupby("season", sort=True):
        played = int(len(group))
        wins = int(group["winner"].eq(team).sum())
        no_result = int(group["winner"].isna().sum())
        losses = played - wins - no_result
        records.append(
            {
                "season": int(season_value),
                "played": played,
                "wins": wins,
                "losses": int(losses),
                "no_result": no_result,
                "win_pct": float(wins / played * 100.0) if played else np.nan,
            }
        )
    return pd.DataFrame(records, columns=TEAM_SEASON_COLUMNS)


def team_seasons(matches: pd.DataFrame, team: str) -> list[int]:
    """Sorted seasons in which one team played at least one match."""
    filtered = filter_matches(matches, team=team)
    if filtered.empty:
        return []
    return sorted(int(s) for s in filtered["season"].dropna().unique())


def head_to_head(
    matches: pd.DataFrame,
    team_a: str,
    team_b: str,
    season: int | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Head-to-head record between two teams (wins / total meetings)."""
    if team_a == team_b:
        raise ValueError("Head-to-head requires two different teams.")

    filtered = filter_matches(matches, season=season, venue=venue)
    pair = filtered.loc[
        (filtered["team1"].eq(team_a) & filtered["team2"].eq(team_b))
        | (filtered["team1"].eq(team_b) & filtered["team2"].eq(team_a))
    ]
    total = int(len(pair))
    wins_a = int(pair["winner"].eq(team_a).sum())
    wins_b = int(pair["winner"].eq(team_b).sum())
    no_result = total - wins_a - wins_b

    return {
        "team_a": team_a,
        "team_b": team_b,
        "total_matches": total,
        "team_a_wins": wins_a,
        "team_b_wins": wins_b,
        "no_result": int(no_result),
        "team_a_win_pct": _pct(wins_a, total),
        "team_b_win_pct": _pct(wins_b, total),
    }


TOSS_BY_DECISION_COLUMNS = [
    "toss_decision",
    "decided_matches",
    "toss_winner_won",
    "toss_winner_win_pct",
]


def toss_impact(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Descriptive toss impact on match winners.

    Percentages use matches with a winner (no-result matches excluded; winners
    from super overs are included because ``winner`` includes them).
    With ``team`` set, percentages are for matches involving that team, and
    team-specific toss fields are added.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    decided = filtered.loc[filtered["winner"].notna()].copy()

    total_matches = int(len(filtered))
    decided_matches = int(len(decided))
    toss_winner_won = int(decided["toss_winner"].eq(decided["winner"]).sum())

    records: list[dict[str, Any]] = []
    for decision in ("bat", "field"):
        subset = decided.loc[decided["toss_decision"].eq(decision)]
        won = int(subset["toss_winner"].eq(subset["winner"]).sum())
        records.append(
            {
                "toss_decision": decision,
                "decided_matches": int(len(subset)),
                "toss_winner_won": won,
                "toss_winner_win_pct": _pct(won, len(subset)),
            }
        )
    by_decision = pd.DataFrame(records, columns=TOSS_BY_DECISION_COLUMNS)

    result: dict[str, Any] = {
        "total_matches": total_matches,
        "decided_matches": decided_matches,
        "no_result_matches": total_matches - decided_matches,
        "toss_winner_won": toss_winner_won,
        "toss_winner_win_pct": _pct(toss_winner_won, decided_matches),
        "toss_loser_won": decided_matches - toss_winner_won,
        "toss_loser_win_pct": _pct(decided_matches - toss_winner_won, decided_matches),
        "by_decision": by_decision,
        "team": team,
        "team_toss_won": None,
        "team_won_toss_and_match": None,
        "team_toss_conversion_pct": None,
        "team_won_after_losing_toss": None,
        "team_win_pct_after_losing_toss": None,
    }

    if team is not None:
        team_toss_won = int(filtered["toss_winner"].eq(team).sum())
        team_decided_won_toss = decided.loc[decided["toss_winner"].eq(team)]
        team_won_toss_and_match = int(team_decided_won_toss["winner"].eq(team).sum())
        team_lost_toss = decided.loc[~decided["toss_winner"].eq(team)]
        team_won_after_losing_toss = int(team_lost_toss["winner"].eq(team).sum())

        result.update(
            {
                "team_toss_won": team_toss_won,
                "team_won_toss_and_match": team_won_toss_and_match,
                "team_toss_conversion_pct": _pct(
                    team_won_toss_and_match, len(team_decided_won_toss)
                ),
                "team_won_after_losing_toss": team_won_after_losing_toss,
                "team_win_pct_after_losing_toss": _pct(
                    team_won_after_losing_toss, len(team_lost_toss)
                ),
            }
        )

    return result


TEAM_VENUE_COLUMNS = ["venue", "played", "wins", "losses", "no_result", "win_pct"]
TEAM_H2H_COLUMNS = ["opponent", "played", "wins", "losses", "no_result", "win_pct"]
TEAM_PHASE_COLUMNS = [
    "phase_key",
    "phase",
    "overs_label",
    "runs_for",
    "balls_faced",
    "run_rate",
    "wickets_lost",
    "runs_against",
    "balls_bowled",
    "economy",
    "wickets_taken",
]
# Cricsheet ``over`` is 0-based (0 = first over), so overs 1-6 = 0-5, etc.
TEAM_PHASES: tuple[tuple[str, str, str, int, int], ...] = (
    ("powerplay", "Powerplay", "1–6", 0, 5),
    ("middle", "Middle", "7–15", 6, 14),
    ("death", "Death", "16–20", 15, 19),
)
TEAM_BIG_RUN_COLUMNS = [
    "match_id", "date", "season", "opponent", "venue", "margin_runs",
]
TEAM_BIG_WKT_COLUMNS = [
    "match_id", "date", "season", "opponent", "venue", "wickets_left", "balls_left",
]
TEAM_RECENT_COLUMNS = [
    "match_id", "date", "season", "opponent", "venue", "outcome", "summary",
]


def team_overview(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Headline record for one team under the selected filters.

    * ``matches`` includes no-result games; ``losses`` excludes them.
    * ``win_pct`` = wins / matches played (super-over winners count as wins).
    * ``finals`` = Final appearances, ``titles`` = Finals won.
    * ``highest_total`` is the team's highest regulation innings total from
      matches that produced a winner, so abandoned no-result innings (e.g. a
      2-run rain-affected innings) are ignored.
    * ``lowest_total`` only counts completed innings from full-length,
      non-DLS matches: the team was all out (10 wickets) or faced its full
      20 overs (120 legal balls). Shortened / DLS matches and unfinished
      chases are excluded.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return {
            "team": team,
            "matches": 0,
            "wins": 0,
            "losses": 0,
            "no_result": 0,
            "win_pct": None,
            "titles": 0,
            "finals": 0,
            "highest_total": None,
            "lowest_total": None,
            "seasons": 0,
        }

    played = int(len(filtered))
    wins = int(filtered["winner"].eq(team).sum())
    no_result = int(filtered["winner"].isna().sum())
    losses = played - wins - no_result

    finals_matches = filtered.loc[
        filtered["match_type"].eq("Final")
        & (filtered["team1"].eq(team) | filtered["team2"].eq(team))
    ]
    finals = int(len(finals_matches))
    titles = int(finals_matches["winner"].eq(team).sum())

    decided = filtered.loc[filtered["winner"].notna()]
    rows = _regulation_rows(deliveries, decided["match_id"])
    rows = rows.loc[rows["batting_team"].eq(team)].copy()
    if rows.empty:
        highest_total = None
        lowest_total = None
    else:
        rows["is_total_wicket"] = _total_wicket_mask(rows)
        innings = (
            rows.groupby(["match_id", "inning"], as_index=False)
            .agg(
                runs=("total_runs", "sum"),
                balls=("is_legal_ball", "sum"),
                wickets=("is_total_wicket", "sum"),
            )
            .merge(
                decided.loc[:, ["match_id", "method", "target_overs"]],
                on="match_id",
                how="left",
                validate="many_to_one",
            )
        )
        highest_total = int(innings["runs"].max())
        completed = innings.loc[
            innings["method"].isna()
            & innings["target_overs"].eq(20.0)
            & (innings["wickets"].ge(10) | innings["balls"].ge(120))
        ]
        lowest_total = int(completed["runs"].min()) if not completed.empty else None

    return {
        "team": team,
        "matches": played,
        "wins": wins,
        "losses": losses,
        "no_result": no_result,
        "win_pct": _pct(wins, played),
        "titles": titles,
        "finals": finals,
        "highest_total": highest_total,
        "lowest_total": lowest_total,
        "seasons": int(filtered["season"].nunique()),
    }


def team_batting_order_record(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Team record batting first vs chasing.

    Only decisive matches count (``is_batting_order_decisive``): no-result
    matches and tied matches decided by a super over are excluded from both
    the records and win percentages. ``excluded`` reports how many filtered
    matches were left out.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    decisive = filtered.loc[filtered["is_batting_order_decisive"]]

    result: dict[str, Any] = {"excluded": int(len(filtered) - len(decisive))}
    for key, column in (
        ("batting_first", "first_batting_team"),
        ("chasing", "second_batting_team"),
    ):
        subset = decisive.loc[decisive[column].eq(team)]
        played = int(len(subset))
        wins = int(subset["winner"].eq(team).sum())
        result[key] = {
            "matches": played,
            "wins": wins,
            "losses": played - wins,
            "win_pct": _pct(wins, played),
        }
    return result


def team_toss_profile(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    """Toss impact for one team, including what it chose after winning the toss.

    Extends :func:`toss_impact` with ``team_decisions`` (bat / field counts,
    wins and win % while batting or fielding first after winning the toss) and
    the decided-match denominators used for the conversion percentages.
    """
    base = toss_impact(matches, season=season, team=team, venue=venue)
    filtered = filter_matches(matches, season=season, team=team, venue=venue)

    won_toss = filtered.loc[filtered["toss_winner"].eq(team)]
    decisions: list[dict[str, Any]] = []
    for decision in ("bat", "field"):
        subset = won_toss.loc[won_toss["toss_decision"].eq(decision)]
        decided = subset.loc[subset["winner"].notna()]
        wins = int(decided["winner"].eq(team).sum())
        decisions.append(
            {
                "toss_decision": decision,
                "times": int(len(subset)),
                "decided": int(len(decided)),
                "wins": wins,
                "win_pct": _pct(wins, len(decided)),
            }
        )
    base["team_decisions"] = decisions

    decided_matches = filtered.loc[filtered["winner"].notna()]
    base["team_decided_won_toss"] = int(
        decided_matches["toss_winner"].eq(team).sum()
    )
    base["team_decided_lost_toss"] = int(
        (~decided_matches["toss_winner"].eq(team)).sum()
    )
    return base


def team_venue_record(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Venue-by-venue record for one team (played, wins, losses, win %)."""
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(TEAM_VENUE_COLUMNS)

    records: list[dict[str, Any]] = []
    for venue_value, group in filtered.groupby("venue", sort=True):
        played = int(len(group))
        wins = int(group["winner"].eq(team).sum())
        no_result = int(group["winner"].isna().sum())
        records.append(
            {
                "venue": venue_value,
                "played": played,
                "wins": wins,
                "losses": played - wins - no_result,
                "no_result": no_result,
                "win_pct": _pct(wins, played),
            }
        )
    table = pd.DataFrame(records, columns=TEAM_VENUE_COLUMNS)
    return table.sort_values(
        ["played", "wins", "venue"], ascending=[False, False, True]
    ).reset_index(drop=True)


def team_head_to_head(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Record for one team against every opponent it has faced."""
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(TEAM_H2H_COLUMNS)

    opponent = filtered["team2"].where(
        filtered["team1"].eq(team), filtered["team1"]
    )
    with_opponent = filtered.assign(opponent=opponent)

    records: list[dict[str, Any]] = []
    for opponent_value, group in with_opponent.groupby("opponent", sort=True):
        played = int(len(group))
        wins = int(group["winner"].eq(team).sum())
        no_result = int(group["winner"].isna().sum())
        records.append(
            {
                "opponent": opponent_value,
                "played": played,
                "wins": wins,
                "losses": played - wins - no_result,
                "no_result": no_result,
                "win_pct": _pct(wins, played),
            }
        )
    table = pd.DataFrame(records, columns=TEAM_H2H_COLUMNS)
    return table.sort_values(
        ["played", "wins", "opponent"], ascending=[False, False, True]
    ).reset_index(drop=True)


def team_phase_performance(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Batting and bowling performance by phase: powerplay, middle, death.

    Overs follow the 0-based ``over`` column, so the phases cover overs 1-6
    (``over`` 0-5), 7-15 (6-14) and 16-20 (15-19). Super overs are excluded.
    ``wickets_lost`` counts the team's dismissals while batting (retired hurt
    excluded); ``wickets_taken`` counts bowler-credited wickets.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(TEAM_PHASE_COLUMNS)

    rows = _regulation_rows(deliveries, filtered["match_id"])
    batting = rows.loc[rows["batting_team"].eq(team)]
    bowling = rows.loc[rows["bowling_team"].eq(team)]

    records: list[dict[str, Any]] = []
    for key, label, overs_label, low_over, high_over in TEAM_PHASES:
        bat = batting.loc[batting["over"].between(low_over, high_over)]
        bowl = bowling.loc[bowling["over"].between(low_over, high_over)]
        runs_for = int(bat["total_runs"].sum())
        balls_faced = int(bat["is_legal_ball"].sum())
        runs_against = int(bowl["total_runs"].sum())
        balls_bowled = int(bowl["is_legal_ball"].sum())
        records.append(
            {
                "phase_key": key,
                "phase": label,
                "overs_label": overs_label,
                "runs_for": runs_for,
                "balls_faced": balls_faced,
                "run_rate": (
                    runs_for * 6.0 / balls_faced if balls_faced else None
                ),
                "wickets_lost": int(_total_wicket_mask(bat).sum()),
                "runs_against": runs_against,
                "balls_bowled": balls_bowled,
                "economy": (
                    runs_against * 6.0 / balls_bowled if balls_bowled else None
                ),
                "wickets_taken": int(_bowler_wicket_mask(bowl).sum()),
            }
        )
    return pd.DataFrame(records, columns=TEAM_PHASE_COLUMNS)


def team_biggest_run_wins(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    team: str,
    n: int = 5,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Largest winning margins by runs for one team.

    Only full-innings margins are ranked: the winning side batted first and
    the losing second innings was either all out or lasted the full 20 overs.
    Rain-shortened / DLS-affected chases (where the score difference is not
    the official margin) are left out.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    candidates = filtered.loc[
        filtered["result"].eq("runs")
        & filtered["winner"].eq(team)
        & filtered["winner"].eq(filtered["first_batting_team"])
        & filtered["second_innings_runs"].notna()
    ].copy()
    if candidates.empty:
        return _empty_frame(TEAM_BIG_RUN_COLUMNS)

    rows = _regulation_rows(deliveries, candidates["match_id"])
    second_innings = rows.loc[rows["inning"].eq(2)].copy()
    second_innings["_wicket"] = _total_wicket_mask(second_innings)
    stats = second_innings.groupby("match_id").agg(
        balls=("is_legal_ball", "sum"),
        wickets=("_wicket", "sum"),
    )
    candidates = candidates.join(stats, on="match_id")
    complete = candidates["balls"].fillna(0).ge(120) | candidates[
        "wickets"
    ].fillna(0).ge(10)
    candidates = candidates.loc[complete].copy()
    if candidates.empty:
        return _empty_frame(TEAM_BIG_RUN_COLUMNS)

    candidates["margin_runs"] = (
        candidates["first_innings_runs"] - candidates["second_innings_runs"]
    ).astype(int)
    candidates["opponent"] = np.where(
        candidates["team1"].eq(team),
        candidates["team2"],
        candidates["team1"],
    )

    return (
        candidates.loc[:, TEAM_BIG_RUN_COLUMNS]
        .sort_values(["margin_runs", "date"], ascending=[False, False])
        .head(n)
        .reset_index(drop=True)
    )


def team_biggest_wicket_wins(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    team: str,
    n: int = 5,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """Largest winning margins by wickets for one team.

    Ranked by wickets in hand, then balls to spare, then most recent match.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    candidates = filtered.loc[
        filtered["result"].eq("wickets") & filtered["winner"].eq(team)
    ].copy()
    if candidates.empty:
        return _empty_frame(TEAM_BIG_WKT_COLUMNS)

    rows = _regulation_rows(deliveries, candidates["match_id"])
    batting = rows.loc[rows["batting_team"].eq(team)].copy()
    batting["_wicket"] = _total_wicket_mask(batting)
    stats = batting.groupby("match_id").agg(
        wickets_lost=("_wicket", "sum"),
        balls=("is_legal_ball", "sum"),
    )
    candidates = candidates.join(stats, on="match_id")
    candidates["wickets_left"] = (
        10 - candidates["wickets_lost"].fillna(0).astype(int)
    )
    candidates["balls_left"] = (
        120 - candidates["balls"].fillna(0).astype(int)
    ).clip(lower=0)
    candidates["opponent"] = np.where(
        candidates["team1"].eq(team),
        candidates["team2"],
        candidates["team1"],
    )

    return (
        candidates.loc[:, TEAM_BIG_WKT_COLUMNS]
        .sort_values(
            ["wickets_left", "balls_left", "date"],
            ascending=[False, False, False],
        )
        .head(n)
        .reset_index(drop=True)
    )


def _margin_phrase(prefix: str, amount: int, unit: str) -> str:
    suffix = unit if amount == 1 else f"{unit}s"
    return f"{prefix} by {amount} {suffix}"


def team_recent_results(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    team: str,
    n: int = 10,
    season: int | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    """The team's most recent results, newest first, with a readable summary.

    Outcome is W / L / NR based on ``winner`` (super-over winners count as W).
    Run margins use the score difference when the winning side batted first;
    the six rain-shortened chases won by the side batting second on a revised
    target are labelled "via D/L method" because the raw data has no margin.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if filtered.empty:
        return _empty_frame(TEAM_RECENT_COLUMNS)

    recent = (
        filtered.sort_values(["date", "match_id"], ascending=[False, False])
        .head(n)
        .copy()
    )
    rows = _regulation_rows(deliveries, recent["match_id"]).copy()
    rows["_wicket"] = _total_wicket_mask(rows)
    wickets = (
        rows.groupby(["match_id", "batting_team"])["_wicket"].sum().to_dict()
    )

    records: list[dict[str, Any]] = []
    for _, row in recent.iterrows():
        winner = row["winner"]
        opponent = row["team2"] if row["team1"] == team else row["team1"]
        match_id = row["match_id"]
        result_kind = row["result"]

        if pd.isna(winner):
            outcome = "NR"
            summary = "No result"
        else:
            outcome = "W" if winner == team else "L"
            verb = "Won" if outcome == "W" else "Lost"
            if result_kind == "tie":
                summary = "Won super over" if outcome == "W" else "Lost super over"
            elif result_kind == "runs":
                if winner == row["first_batting_team"]:
                    margin = int(
                        round(float(row["first_innings_runs"]) - float(row["second_innings_runs"]))
                    )
                    summary = _margin_phrase(verb, margin, "run")
                else:
                    summary = f"{verb} via D/L method"
            elif result_kind == "wickets":
                wickets_lost = int(wickets.get((match_id, winner), 0))
                margin = max(0, 10 - wickets_lost)
                summary = _margin_phrase(verb, margin, "wicket")
            else:
                summary = verb

        records.append(
            {
                "match_id": match_id,
                "date": row["date"],
                "season": int(row["season"]),
                "opponent": opponent,
                "venue": row["venue"],
                "outcome": outcome,
                "summary": summary,
            }
        )
    return pd.DataFrame(records, columns=TEAM_RECENT_COLUMNS)


def team_snapshot(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    team: str,
    season: int | None = None,
) -> dict[str, Any]:
    """Compact, filter-aware team summary for the Team Snapshot card.

    Follows the Team and Season filters. ``best_season`` is the team's
    highest win-% season (ties broken by more wins, then earlier season).
    ``titles`` lists the seasons in which the team won the Final (empty when
    none). Leaderboards cover only the selected team's players.
    """
    recent = team_recent_results(
        matches, deliveries, team, n=5, season=season
    )
    season_table = team_season_summary(matches, team, season=season)
    best_season = None
    if not season_table.empty:
        rated = season_table.loc[season_table["win_pct"].notna()]
        if not rated.empty:
            row = rated.sort_values(
                ["win_pct", "wins", "season"],
                ascending=[False, False, True],
            ).iloc[0]
            best_season = {
                "season": int(row["season"]),
                "played": int(row["played"]),
                "wins": int(row["wins"]),
                "win_pct": float(row["win_pct"]),
            }

    titles_table = champions_table(matches, season=season, team=team)
    titles = (
        sorted(int(year) for year in titles_table.iloc[0]["seasons"])
        if not titles_table.empty
        else []
    )

    batters = top_run_scorers(
        deliveries, matches, n=1, season=season, team=team
    )
    bowlers = top_wicket_takers(
        deliveries, matches, n=1, season=season, team=team
    )
    top_run_scorer = (
        {
            "player": str(batters.iloc[0]["batter"]),
            "runs": int(batters.iloc[0]["runs"]),
        }
        if not batters.empty
        else None
    )
    top_wicket_taker = (
        {
            "player": str(bowlers.iloc[0]["bowler"]),
            "wickets": int(bowlers.iloc[0]["wickets"]),
        }
        if not bowlers.empty
        else None
    )

    return {
        "team": team,
        "season": season,
        "recent": recent,
        "best_season": best_season,
        "titles": titles,
        "top_run_scorer": top_run_scorer,
        "top_wicket_taker": top_wicket_taker,
    }


# ---------------------------------------------------------------------------
# Player Analysis metrics
# ---------------------------------------------------------------------------
def _player_rows(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
    opponent: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(filtered_matches, batting_rows, bowling_rows)`` for a player.

    With a team filter, only the player's batting/bowling for that team is
    retained (a player's performances against the selected team are excluded).
    With an opponent filter, only rows from matches where the player's team
    faced that opponent are retained (batting against that bowling attack and
    bowling against that batting line-up); matches where the player
    represented the opponent are excluded.
    """
    filtered = filter_matches(matches, season=season, team=team, venue=venue)
    if opponent is not None:
        filtered = filtered.loc[
            filtered["team1"].eq(opponent) | filtered["team2"].eq(opponent)
        ].copy()
    regulation = _regulation_rows(deliveries, filtered["match_id"])

    batting = regulation.loc[regulation["batter"].eq(player)].copy()
    bowling = regulation.loc[regulation["bowler"].eq(player)].copy()
    if team is not None:
        batting = batting.loc[batting["batting_team"].eq(team)].copy()
        bowling = bowling.loc[bowling["bowling_team"].eq(team)].copy()
    if opponent is not None:
        batting = batting.loc[batting["bowling_team"].eq(opponent)].copy()
        bowling = bowling.loc[bowling["batting_team"].eq(opponent)].copy()

    return filtered, batting, bowling


def available_players(
    deliveries: pd.DataFrame,
    match_ids: Iterable[Any] | None = None,
    team: str | None = None,
    query: str = "",
) -> list[str]:
    """Player names available for the search box.

    With a team filter, only batters/bowlers who represented that team in the
    relevant regulation deliveries are included.
    """
    if match_ids is None:
        rows = deliveries.loc[~deliveries["is_super_over"]]
    else:
        rows = _regulation_rows(deliveries, match_ids)

    if rows.empty:
        return []

    if team is not None:
        names = set(rows.loc[rows["batting_team"].eq(team), "batter"].dropna())
        names |= set(rows.loc[rows["bowling_team"].eq(team), "bowler"].dropna())
    else:
        names = set(rows["batter"].dropna()) | set(rows["bowler"].dropna())

    ordered = sorted(names)
    if query.strip():
        needle = query.strip().lower()
        ordered = [name for name in ordered if needle in name.lower()]
    return ordered


def player_profile(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
    opponent: str | None = None,
) -> dict[str, Any]:
    """Batting and bowling profile for one player under the current filters.

    ``has_data`` is False when the player has no batting or bowling rows in
    the filtered matches (for example, a team filter for a team they did not
    represent in those matches). Rates are ``None`` when their denominator is
    zero.
    """
    _, batting, bowling = _player_rows(
        deliveries,
        matches,
        player,
        season=season,
        team=team,
        venue=venue,
        opponent=opponent,
    )

    has_data = bool(len(batting) or len(bowling))
    if not has_data:
        return {
            "player": player,
            "has_data": False,
            "matches": 0,
            "teams": [],
            "innings_batted": 0,
            "runs": 0,
            "balls_faced": 0,
            "strike_rate": None,
            "dismissals": 0,
            "batting_average": None,
            "fours": 0,
            "sixes": 0,
            "innings_bowled": 0,
            "balls_bowled": 0,
            "overs_bowled": 0.0,
            "runs_conceded": 0,
            "wickets": 0,
            "economy": None,
        }

    batting = batting.assign(
        is_four=_boundary_mask(batting, 4),
        is_six=_boundary_mask(batting, 6),
        is_ball_faced=~batting["is_wide"].astype(bool),
    )
    bowling = bowling.assign(is_bowler_wicket=_bowler_wicket_mask(bowling))

    runs = int(batting["batsman_runs"].sum())
    balls_faced = int(batting["is_ball_faced"].sum())
    dismissals = int(
        (
            batting["player_dismissed"].eq(player) & _total_wicket_mask(batting)
        ).sum()
    )

    balls_bowled = int(bowling["is_legal_ball"].sum())
    runs_conceded = int(bowling["bowler_runs_conceded"].sum())
    wickets = int(bowling["is_bowler_wicket"].sum())

    played_matches = set(batting["match_id"].tolist()) | set(bowling["match_id"].tolist())
    teams = sorted(
        set(batting["batting_team"].dropna()) | set(bowling["bowling_team"].dropna())
    )

    return {
        "player": player,
        "has_data": True,
        "matches": int(len(played_matches)),
        "teams": teams,
        "innings_batted": int(batting["match_id"].nunique()),
        "runs": runs,
        "balls_faced": balls_faced,
        "strike_rate": float(runs / balls_faced * 100.0) if balls_faced else None,
        "dismissals": dismissals,
        "batting_average": float(runs / dismissals) if dismissals else None,
        "fours": int(batting["is_four"].sum()),
        "sixes": int(batting["is_six"].sum()),
        "innings_bowled": int(bowling["match_id"].nunique()),
        "balls_bowled": balls_bowled,
        "overs_bowled": float(balls_bowled / 6.0),
        "runs_conceded": runs_conceded,
        "wickets": wickets,
        "economy": (
            float(runs_conceded / (balls_bowled / 6.0)) if balls_bowled else None
        ),
    }


PLAYER_TREND_COLUMNS = [
    "season",
    "matches",
    "runs",
    "fours",
    "sixes",
    "wickets",
]


def player_season_trend(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Per-season runs and wickets for one player under the current filters."""
    _, batting, bowling = _player_rows(
        deliveries,
        matches,
        player,
        season=season,
        team=team,
        venue=venue,
        opponent=opponent,
    )
    if batting.empty and bowling.empty:
        return _empty_frame(PLAYER_TREND_COLUMNS)

    if batting.empty:
        bat_group = _empty_frame(["season", "runs", "fours", "sixes"]).set_index("season")
    else:
        batting = batting.assign(
            is_four=_boundary_mask(batting, 4),
            is_six=_boundary_mask(batting, 6),
        )
        bat_group = batting.groupby("season").agg(
            runs=("batsman_runs", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )

    if bowling.empty:
        bowl_group = _empty_frame(["season", "wickets"]).set_index("season")
    else:
        bowling = bowling.assign(is_bowler_wicket=_bowler_wicket_mask(bowling))
        bowl_group = bowling.groupby("season").agg(
            wickets=("is_bowler_wicket", "sum")
        )

    appearances = pd.concat(
        [
            batting.loc[:, ["season", "match_id"]],
            bowling.loc[:, ["season", "match_id"]],
        ],
        ignore_index=True,
    ).drop_duplicates()
    match_counts = appearances.groupby("season").size().rename("matches")

    trend = pd.concat([bat_group, bowl_group, match_counts], axis=1).fillna(0)
    trend = trend.reset_index()
    for column in ("season", "matches", "runs", "fours", "sixes", "wickets"):
        trend[column] = trend[column].astype("int64")
    return trend.loc[:, PLAYER_TREND_COLUMNS].sort_values("season").reset_index(drop=True)


PLAYER_SPLIT_COLUMNS = [
    "matches",
    "runs",
    "balls_faced",
    "strike_rate",
    "wickets",
    "balls_bowled",
    "economy",
]
PLAYER_PHASE_COLUMNS = [
    "phase_key",
    "phase",
    "overs_label",
    "runs",
    "balls_faced",
    "strike_rate",
    "wickets",
    "balls_bowled",
    "runs_conceded",
    "economy",
]
PLAYER_DISMISSAL_COLUMNS = ["dismissal", "label", "count", "pct"]
PLAYER_MATCHUP_BATTER_COLUMNS = [
    "bowler",
    "balls",
    "runs",
    "dismissals",
    "strike_rate",
]
PLAYER_MATCHUP_BOWLER_COLUMNS = [
    "batter",
    "balls",
    "runs_conceded",
    "wickets",
    "economy",
]
PLAYER_POTM_COLUMNS = ["match_id", "date", "season", "opponent", "venue"]

PLAYER_DISMISSAL_LABELS: dict[str, str] = {
    "caught": "Caught",
    "bowled": "Bowled",
    "lbw": "LBW",
    "run out": "Run out",
    "caught and bowled": "Caught & bowled",
    "stumped": "Stumped",
    "hit wicket": "Hit wicket",
    "retired out": "Retired out",
    "obstructing the field": "Obstructing the field",
    "retired hurt": "Retired hurt",
}


def player_batting_stats(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> dict[str, Any]:
    """Complete batting stat sheet for one player under the filters.

    * ``matches`` counts matches with a batting or bowling appearance;
      ``innings`` counts batting innings.
    * Balls faced exclude wides (no-balls count as balls faced), matching the
      player profile and leaderboards.
    * ``average`` = runs / dismissals as batter (retired hurt excluded, same
      rule as ``player_profile``); ``strike_rate`` = runs / balls faced × 100.
    * ``highest_score`` is the best innings; ``highest_not_out`` flags an
      unbeaten highest score (shown with ``*``).
    * ``fifties`` = innings of 50–99; ``hundreds`` = innings of 100+;
      ``ducks`` = dismissed for 0.
    * ``dot_pct`` = balls faced with 0 batter runs / balls faced × 100;
      ``boundary_pct`` = (4s + 6s) / balls faced × 100.
    * Rates are ``None`` when their denominator is zero.
    """
    _, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    matches_played = len(
        set(batting["match_id"].tolist()) | set(bowling["match_id"].tolist())
    )
    if batting.empty:
        return {
            "player": player,
            "has_data": False,
            "matches": int(matches_played),
            "innings": 0,
            "runs": 0,
            "balls_faced": 0,
            "average": None,
            "strike_rate": None,
            "highest_score": None,
            "highest_not_out": False,
            "fifties": 0,
            "hundreds": 0,
            "fours": 0,
            "sixes": 0,
            "ducks": 0,
            "dot_balls": 0,
            "dot_pct": None,
            "boundary_pct": None,
        }

    is_ball_faced = ~batting["is_wide"].astype(bool)
    batting = batting.assign(
        is_four=_boundary_mask(batting, 4),
        is_six=_boundary_mask(batting, 6),
        is_ball_faced=is_ball_faced,
        is_dot=is_ball_faced & batting["batsman_runs"].eq(0),
        is_dismissed=(
            batting["player_dismissed"].eq(player) & _total_wicket_mask(batting)
        ),
    )

    runs = int(batting["batsman_runs"].sum())
    balls_faced = int(batting["is_ball_faced"].sum())
    dismissals = int(batting["is_dismissed"].sum())
    fours = int(batting["is_four"].sum())
    sixes = int(batting["is_six"].sum())
    dot_balls = int(batting["is_dot"].sum())

    innings = (
        batting.groupby("match_id", as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            dismissed=("is_dismissed", "any"),
        )
    )
    highest_score: int | None = None
    highest_not_out = False
    if not innings.empty:
        best_runs = int(innings["runs"].max())
        top = innings.loc[innings["runs"].eq(best_runs)]
        # An unbeaten highest score is preferred so it displays as 113*.
        undefeated = top.loc[~top["dismissed"].astype(bool)]
        highest_not_out = not undefeated.empty
        highest_score = best_runs
    fifties = int(innings["runs"].between(50, 99).sum())
    hundreds = int(innings["runs"].ge(100).sum())
    ducks = int(
        (innings["runs"].eq(0) & innings["dismissed"].astype(bool)).sum()
    )

    return {
        "player": player,
        "has_data": True,
        "matches": int(matches_played),
        "innings": int(len(innings)),
        "runs": runs,
        "balls_faced": balls_faced,
        "average": float(runs / dismissals) if dismissals else None,
        "strike_rate": (
            float(runs / balls_faced * 100.0) if balls_faced else None
        ),
        "highest_score": highest_score,
        "highest_not_out": bool(highest_not_out),
        "fifties": fifties,
        "hundreds": hundreds,
        "fours": fours,
        "sixes": sixes,
        "ducks": ducks,
        "dot_balls": dot_balls,
        "dot_pct": (
            float(dot_balls / balls_faced * 100.0) if balls_faced else None
        ),
        "boundary_pct": (
            float((fours + sixes) / balls_faced * 100.0)
            if balls_faced
            else None
        ),
    }


def player_bowling_stats(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> dict[str, Any]:
    """Bowling stat sheet for one player under the filters.

    * ``innings`` = matches bowled; ``balls_bowled`` counts legal deliveries;
      ``overs`` is the exact decimal (balls / 6), while views may format it
      as cricket overs.
    * Wickets follow the bowler-credit rule (run outs, retired hurt/not
      out/out and obstructing the field excluded).
    * ``economy`` = runs conceded / overs; ``average`` = runs conceded /
      wickets; ``strike_rate`` = balls bowled per wicket.
    * Best figures = most wickets in an innings, then fewest runs conceded.
    * ``four_wicket_hauls`` = innings with exactly 4 wickets;
      ``five_wicket_hauls`` = innings with 5 or more wickets.
    * ``dot_pct`` = legal balls with 0 total runs / legal balls bowled × 100.
    """
    _, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if bowling.empty:
        return {
            "player": player,
            "has_data": False,
            "innings": 0,
            "balls_bowled": 0,
            "overs": 0.0,
            "runs_conceded": 0,
            "wickets": 0,
            "economy": None,
            "average": None,
            "strike_rate": None,
            "best_figures": None,
            "best_wickets": None,
            "best_runs": None,
            "four_wicket_hauls": 0,
            "five_wicket_hauls": 0,
            "dot_balls": 0,
            "dot_pct": None,
        }

    is_legal = bowling["is_legal_ball"].astype(bool)
    bowling = bowling.assign(
        is_bowler_wicket=_bowler_wicket_mask(bowling),
        is_dot=is_legal & bowling["total_runs"].eq(0),
    )
    balls_bowled = int(bowling["is_legal_ball"].sum())
    runs_conceded = int(bowling["bowler_runs_conceded"].sum())
    wickets = int(bowling["is_bowler_wicket"].sum())
    dot_balls = int(bowling["is_dot"].sum())

    innings = (
        bowling.groupby("match_id", as_index=False)
        .agg(
            wickets=("is_bowler_wicket", "sum"),
            runs=("bowler_runs_conceded", "sum"),
        )
        .sort_values(["wickets", "runs"], ascending=[False, True])
        .reset_index(drop=True)
    )
    best = innings.iloc[0]
    best_wickets = int(best["wickets"])
    best_runs = int(best["runs"])

    return {
        "player": player,
        "has_data": True,
        "innings": int(len(innings)),
        "balls_bowled": balls_bowled,
        "overs": float(balls_bowled / 6.0),
        "runs_conceded": runs_conceded,
        "wickets": wickets,
        "economy": (
            float(runs_conceded / (balls_bowled / 6.0))
            if balls_bowled
            else None
        ),
        "average": float(runs_conceded / wickets) if wickets else None,
        "strike_rate": float(balls_bowled / wickets) if wickets else None,
        "best_figures": f"{best_wickets}/{best_runs}",
        "best_wickets": best_wickets,
        "best_runs": best_runs,
        "four_wicket_hauls": int(innings["wickets"].eq(4).sum()),
        "five_wicket_hauls": int(innings["wickets"].ge(5).sum()),
        "dot_balls": dot_balls,
        "dot_pct": (
            float(dot_balls / balls_bowled * 100.0) if balls_bowled else None
        ),
    }


def _aggregate_player_split(
    batting: pd.DataFrame,
    bowling: pd.DataFrame,
    key: str,
    batting_keys: pd.Series | None,
    bowling_keys: pd.Series | None,
) -> pd.DataFrame:
    """Aggregate a player's batting and bowling by a split key (opponent/venue)."""
    appearances: list[pd.DataFrame] = []
    bat_group: pd.DataFrame | None = None
    bowl_group: pd.DataFrame | None = None

    if not batting.empty:
        bat = batting.assign(
            **{key: batting_keys.to_numpy()},
            is_ball_faced=~batting["is_wide"].astype(bool),
        )
        appearances.append(bat.loc[:, ["match_id", key]])
        bat_group = bat.groupby(key, as_index=False).agg(
            runs=("batsman_runs", "sum"),
            balls_faced=("is_ball_faced", "sum"),
        )
    if not bowling.empty:
        bowl = bowling.assign(
            **{key: bowling_keys.to_numpy()},
            is_bowler_wicket=_bowler_wicket_mask(bowling),
        )
        appearances.append(bowl.loc[:, ["match_id", key]])
        bowl_group = bowl.groupby(key, as_index=False).agg(
            wickets=("is_bowler_wicket", "sum"),
            balls_bowled=("is_legal_ball", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
        )

    if not appearances:
        return _empty_frame([key, *PLAYER_SPLIT_COLUMNS])

    apps = pd.concat(appearances, ignore_index=True).drop_duplicates(
        ["match_id", key]
    )
    table = (
        apps.groupby(key, as_index=False)
        .size()
        .rename(columns={"size": "matches"})
    )
    if bat_group is not None:
        table = table.merge(bat_group, on=key, how="left")
    else:
        table["runs"] = 0
        table["balls_faced"] = 0
    if bowl_group is not None:
        table = table.merge(bowl_group, on=key, how="left")
    else:
        table["wickets"] = 0
        table["balls_bowled"] = 0
        table["runs_conceded"] = 0

    for column in (
        "matches",
        "runs",
        "balls_faced",
        "wickets",
        "balls_bowled",
        "runs_conceded",
    ):
        table[column] = table[column].fillna(0).astype("int64")
    table["strike_rate"] = [
        float(runs * 100.0 / balls) if balls else None
        for runs, balls in zip(table["runs"], table["balls_faced"])
    ]
    table["economy"] = [
        float(runs * 6.0 / balls) if balls else None
        for runs, balls in zip(table["runs_conceded"], table["balls_bowled"])
    ]
    table = table.sort_values(
        ["matches", "runs", "wickets", key],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return table.loc[:, [key, *PLAYER_SPLIT_COLUMNS]]


def player_by_opponent(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Batting and bowling split by opponent under the filters.

    Rows are sorted by matches played, then runs and wickets. Only opponents
    the player actually batted or bowled against appear.
    """
    _, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if batting.empty and bowling.empty:
        return _empty_frame(["opponent", *PLAYER_SPLIT_COLUMNS])
    return _aggregate_player_split(
        batting,
        bowling,
        "opponent",
        batting_keys=batting["bowling_team"],
        bowling_keys=bowling["batting_team"],
    )


def player_by_venue(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Batting and bowling split by venue under the filters."""
    filtered, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if batting.empty and bowling.empty:
        return _empty_frame(["venue", *PLAYER_SPLIT_COLUMNS])
    venue_by_match = filtered.set_index("match_id")["venue"]
    return _aggregate_player_split(
        batting,
        bowling,
        "venue",
        batting_keys=batting["match_id"].map(venue_by_match),
        bowling_keys=bowling["match_id"].map(venue_by_match),
    )


def player_phase_performance(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Batting and bowling by phase: powerplay, middle and death.

    Overs follow the 0-based ``over`` column: powerplay 0-5 (overs 1-6),
    middle 6-14 (overs 7-15) and death 15-19 (overs 16-20). Super overs are
    excluded.
    """
    _, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if batting.empty and bowling.empty:
        return _empty_frame(PLAYER_PHASE_COLUMNS)

    if not batting.empty:
        batting = batting.assign(
            is_ball_faced=~batting["is_wide"].astype(bool)
        )
    if not bowling.empty:
        bowling = bowling.assign(is_bowler_wicket=_bowler_wicket_mask(bowling))

    records: list[dict[str, Any]] = []
    for key, label, overs_label, low_over, high_over in TEAM_PHASES:
        bat = (
            batting.loc[batting["over"].between(low_over, high_over)]
            if not batting.empty
            else batting
        )
        bowl = (
            bowling.loc[bowling["over"].between(low_over, high_over)]
            if not bowling.empty
            else bowling
        )
        runs = int(bat["batsman_runs"].sum())
        balls_faced = int(bat["is_ball_faced"].sum()) if not bat.empty else 0
        balls_bowled = int(bowl["is_legal_ball"].sum()) if not bowl.empty else 0
        runs_conceded = (
            int(bowl["bowler_runs_conceded"].sum()) if not bowl.empty else 0
        )
        records.append(
            {
                "phase_key": key,
                "phase": label,
                "overs_label": overs_label,
                "runs": runs,
                "balls_faced": balls_faced,
                "strike_rate": (
                    float(runs * 100.0 / balls_faced) if balls_faced else None
                ),
                "wickets": (
                    int(bowl["is_bowler_wicket"].sum()) if not bowl.empty else 0
                ),
                "balls_bowled": balls_bowled,
                "runs_conceded": runs_conceded,
                "economy": (
                    float(runs_conceded * 6.0 / balls_bowled)
                    if balls_bowled
                    else None
                ),
            }
        )
    return pd.DataFrame(records, columns=PLAYER_PHASE_COLUMNS)


def player_dismissal_types(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Batting dismissal breakdown for one player under the filters.

    Uses the same dismissal rule as ``player_profile``: the player was the
    dismissed batter on a regulation wicket ball (retired hurt/not out
    excluded). Sorted by count, then dismissal kind.
    """
    _, batting, _ = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if batting.empty:
        return _empty_frame(PLAYER_DISMISSAL_COLUMNS)
    dismissed = batting.loc[
        batting["player_dismissed"].eq(player) & _total_wicket_mask(batting)
    ]
    if dismissed.empty:
        return _empty_frame(PLAYER_DISMISSAL_COLUMNS)
    counts = dismissed["dismissal_kind"].value_counts()
    total = int(counts.sum())
    records = [
        {
            "dismissal": str(kind),
            "label": PLAYER_DISMISSAL_LABELS.get(
                str(kind), str(kind).replace("_", " ").title()
            ),
            "count": int(count),
            "pct": float(count / total * 100.0),
        }
        for kind, count in counts.items()
    ]
    table = pd.DataFrame(records, columns=PLAYER_DISMISSAL_COLUMNS)
    return table.sort_values(
        ["count", "dismissal"], ascending=[False, True]
    ).reset_index(drop=True)


def player_matchups(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
    limit: int = 6,
) -> dict[str, pd.DataFrame]:
    """Batter-vs-bowler matchups for the selected player.

    ``as_batter`` lists the bowlers the player faced most (sorted by
    dismissals, then balls faced); ``as_bowler`` lists the batters the player
    bowled to most (sorted by wickets, then balls bowled). Each table is
    capped at ``limit`` rows. Batter dismissals count only wickets credited
    to the bowler.
    """
    _, batting, bowling = _player_rows(
        deliveries, matches, player, season=season, opponent=opponent
    )
    if batting.empty:
        as_batter = _empty_frame(PLAYER_MATCHUP_BATTER_COLUMNS)
    else:
        bat = batting.assign(
            is_ball_faced=~batting["is_wide"].astype(bool),
            is_dismissal=(
                batting["player_dismissed"].eq(player)
                & _bowler_wicket_mask(batting)
            ).astype("int64"),
        )
        as_batter = bat.groupby("bowler", as_index=False).agg(
            balls=("is_ball_faced", "sum"),
            runs=("batsman_runs", "sum"),
            dismissals=("is_dismissal", "sum"),
        )
        as_batter["strike_rate"] = [
            float(runs * 100.0 / balls) if balls else None
            for runs, balls in zip(as_batter["runs"], as_batter["balls"])
        ]
        as_batter = (
            as_batter.sort_values(
                ["dismissals", "balls", "runs", "bowler"],
                ascending=[False, False, True, True],
                kind="mergesort",
            )
            .head(limit)
            .loc[:, PLAYER_MATCHUP_BATTER_COLUMNS]
            .reset_index(drop=True)
        )

    if bowling.empty:
        as_bowler = _empty_frame(PLAYER_MATCHUP_BOWLER_COLUMNS)
    else:
        bowl = bowling.assign(is_bowler_wicket=_bowler_wicket_mask(bowling))
        as_bowler = bowl.groupby("batter", as_index=False).agg(
            balls=("is_legal_ball", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
            wickets=("is_bowler_wicket", "sum"),
        )
        as_bowler["economy"] = [
            float(runs * 6.0 / balls) if balls else None
            for runs, balls in zip(
                as_bowler["runs_conceded"], as_bowler["balls"]
            )
        ]
        as_bowler = (
            as_bowler.sort_values(
                ["wickets", "balls", "runs_conceded", "batter"],
                ascending=[False, False, True, True],
                kind="mergesort",
            )
            .head(limit)
            .loc[:, PLAYER_MATCHUP_BOWLER_COLUMNS]
            .reset_index(drop=True)
        )

    return {"as_batter": as_batter, "as_bowler": as_bowler}


def player_catches(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> int:
    """Catches credited to the player under the filters.

    Caught dismissals count for the fielder and ``caught and bowled``
    dismissals count for the bowler. With an opponent filter only dismissals
    while fielding/bowling against that opponent count.
    """
    filtered = filter_matches(matches, season=season)
    if opponent is not None:
        filtered = filtered.loc[
            filtered["team1"].eq(opponent) | filtered["team2"].eq(opponent)
        ]
    if filtered.empty:
        return 0
    rows = _regulation_rows(deliveries, filtered["match_id"])
    caught = rows["fielder"].eq(player) & rows["dismissal_kind"].eq("caught")
    caught_and_bowled = (
        rows["bowler"].eq(player)
        & rows["dismissal_kind"].eq("caught and bowled")
    )
    mask = caught | caught_and_bowled
    if opponent is not None:
        mask = mask & rows["batting_team"].eq(opponent)
    return int(mask.sum())


def player_potm_awards(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None = None,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Player of the Match awards for one player under the filters.

    One row per award (match) with the opponent derived from the player's
    batting/bowling appearances in that match. With an opponent filter only
    awards won while playing against that opponent count. Newest first.
    """
    filtered = filter_matches(matches, season=season)
    if filtered.empty:
        return _empty_frame(PLAYER_POTM_COLUMNS)
    rows = _regulation_rows(deliveries, filtered["match_id"])
    batting_rows = rows.loc[
        rows["batter"].eq(player),
        ["match_id", "batting_team", "bowling_team"],
    ].rename(columns={"batting_team": "player_team", "bowling_team": "opponent"})
    bowling_rows = rows.loc[
        rows["bowler"].eq(player),
        ["match_id", "bowling_team", "batting_team"],
    ].rename(columns={"bowling_team": "player_team", "batting_team": "opponent"})
    appearances = (
        pd.concat([batting_rows, bowling_rows], ignore_index=True)
        .drop_duplicates(["match_id", "opponent"])
        .drop_duplicates("match_id", keep="first")
    )
    awards = filtered.loc[
        filtered["player_of_match"].eq(player),
        ["match_id", "date", "season", "venue"],
    ]
    awards = awards.merge(
        appearances.loc[:, ["match_id", "opponent"]],
        on="match_id",
        how="inner",
        validate="one_to_one",
    )
    if opponent is not None:
        awards = awards.loc[awards["opponent"].eq(opponent)]
    awards = awards.sort_values(
        ["date", "match_id"], ascending=[False, False]
    ).reset_index(drop=True)
    return awards.loc[:, PLAYER_POTM_COLUMNS]


# ---------------------------------------------------------------------------
# Helpers for the bottom team strip
# ---------------------------------------------------------------------------
def current_teams_strip() -> list[dict[str, str]]:
    """The 10 current teams with short names (static, not filter-dependent)."""
    return [
        {"team": team, "short": TEAM_SHORT_NAMES[team]}
        for team in CURRENT_TEAMS
    ]
