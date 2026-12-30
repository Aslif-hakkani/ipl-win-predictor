"""Tests for IPL Cricket Analytics cleaning and metrics.

Run from ``ipl-dashboard/``:
    ..\\.venv\\Scripts\\python.exe -m pytest
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make ``src`` importable even if pytest is launched from the project root.
DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src import metrics as M  # noqa: E402
from src.data_prep import (  # noqa: E402
    CURRENT_TEAMS,
    PROCESSED_DELIVERIES_PATH,
    PROCESSED_MATCHES_PATH,
    PROCESSED_MATCH_SUMMARY_PATH,
    SEASON_RENAMES,
    TEAM_RENAMES,
    build_cleaned_data,
    load_dashboard_data,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_matches = pd.read_csv(DASHBOARD_ROOT.parent / "data" / "raw" / "matches.csv")
    raw_deliveries = pd.read_csv(DASHBOARD_ROOT.parent / "data" / "raw" / "deliveries.csv")
    return raw_matches, raw_deliveries


@pytest.fixture(scope="session")
def clean_data(raw_data):
    return build_cleaned_data(*raw_data)


@pytest.fixture(scope="session")
def matches_clean(clean_data) -> pd.DataFrame:
    return clean_data[0]


@pytest.fixture(scope="session")
def deliveries_clean(clean_data) -> pd.DataFrame:
    return clean_data[1]


@pytest.fixture(scope="session")
def summary(clean_data) -> pd.DataFrame:
    return clean_data[2]


@pytest.fixture(scope="session")
def saved_dashboard_data():
    return load_dashboard_data()


# ---------------------------------------------------------------------------
# Raw data and cleaning
# ---------------------------------------------------------------------------
def test_raw_row_counts_and_key_integrity(raw_data):
    raw_matches, raw_deliveries = raw_data

    assert raw_matches.shape == (1095, 20)
    assert raw_deliveries.shape == (260920, 17)

    assert raw_matches["id"].is_unique
    assert not raw_matches.duplicated().any()
    assert not raw_deliveries.duplicated().any()
    assert not raw_deliveries.duplicated(["match_id", "inning", "over", "ball"]).any()

    assert set(raw_deliveries["match_id"]) == set(raw_matches["id"])


def test_processed_files_exist_and_round_trip(saved_dashboard_data):
    assert PROCESSED_MATCHES_PATH.exists()
    assert PROCESSED_DELIVERIES_PATH.exists()
    assert PROCESSED_MATCH_SUMMARY_PATH.exists()

    saved_summary, saved_deliveries = saved_dashboard_data
    assert len(saved_summary) == 1095
    assert len(saved_deliveries) == 260920
    assert saved_summary["match_id"].is_unique
    assert set(saved_deliveries["match_id"]) == set(saved_summary["match_id"])
    assert saved_deliveries["is_super_over"].sum() == 161


def test_seasons_are_mapped_and_verified_against_dates(matches_clean):
    assert sorted(matches_clean["season"].unique().tolist()) == list(range(2008, 2025))
    assert matches_clean["season"].nunique() == 17
    assert (matches_clean["date"].dt.year == matches_clean["season"]).all()

    season_by_raw = (
        matches_clean.groupby("season_raw")["season"].unique().apply(list).to_dict()
    )
    for raw_season, clean_season in SEASON_RENAMES.items():
        assert season_by_raw[raw_season] == [clean_season]

    expected_counts = {
        2008: 58,
        2009: 57,
        2010: 60,
        2011: 73,
        2012: 74,
        2013: 76,
        2014: 60,
        2015: 59,
        2016: 60,
        2017: 59,
        2018: 60,
        2019: 60,
        2020: 60,
        2021: 60,
        2022: 74,
        2023: 74,
        2024: 71,
    }
    assert matches_clean["season"].value_counts().sort_index().to_dict() == expected_counts
    assert expected_counts and sum(expected_counts.values()) == 1095


def test_team_renames_are_applied_and_deccan_stays_separate(
    matches_clean, deliveries_clean
):
    teams = set(matches_clean["team1"]) | set(matches_clean["team2"])
    assert len(teams) == 15
    assert set(CURRENT_TEAMS).issubset(teams)

    for old_name, new_name in TEAM_RENAMES.items():
        assert old_name not in teams
        assert new_name in teams

    assert "Deccan Chargers" in teams
    assert "Sunrisers Hyderabad" in teams
    assert "Deccan Chargers" != "Sunrisers Hyderabad"

    assert not deliveries_clean["batting_team"].isin(TEAM_RENAMES).any()
    assert not deliveries_clean["bowling_team"].isin(TEAM_RENAMES).any()

    appearances = pd.concat(
        [matches_clean["team1"], matches_clean["team2"]], ignore_index=True
    ).value_counts()
    wins = matches_clean["winner"].value_counts()

    assert int(appearances.sum()) == 2 * 1095 == 2190
    assert int(wins.sum()) == 1090

    assert int(wins["Delhi Capitals"]) == 115
    assert int(wins["Punjab Kings"]) == 112
    assert int(wins["Royal Challengers Bengaluru"]) == 123
    assert int(wins["Rising Pune Supergiant"]) == 15
    assert int(wins["Deccan Chargers"]) == 29
    assert int(wins["Sunrisers Hyderabad"]) == 88


def test_all_15_venue_groups_are_merged(matches_clean):
    raw_venues = pd.read_csv(
        DASHBOARD_ROOT.parent / "data" / "raw" / "matches.csv",
        usecols=["venue"],
    )["venue"]
    assert raw_venues.nunique() == 58
    assert matches_clean["venue"].nunique() == 36
    assert not matches_clean["venue"].isna().any()

    counts = matches_clean["venue"].value_counts()
    expected_merged_counts = {
        "Wankhede Stadium": 118,
        "M Chinnaswamy Stadium": 94,
        "Eden Gardens": 93,
        "Arun Jaitley Stadium": 90,
        "MA Chidambaram Stadium": 85,
        "Rajiv Gandhi International Stadium": 77,
        "Punjab Cricket Association IS Bindra Stadium, Mohali": 61,
        "Sawai Mansingh Stadium": 57,
        "Maharashtra Cricket Association Stadium, Pune": 51,
        "Dr DY Patil Sports Academy": 37,
        "Sheikh Zayed Stadium": 37,
        "Narendra Modi Stadium, Ahmedabad": 36,
        "Brabourne Stadium": 27,
        "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": 15,
        "Himachal Pradesh Cricket Association Stadium": 13,
    }
    for venue, expected in expected_merged_counts.items():
        assert int(counts.get(venue, 0)) == expected
    assert int(counts.sum()) == 1095

    # The five historical names must not survive as separate venues.
    for retired_name in (
        "Feroz Shah Kotla",
        "Punjab Cricket Association Stadium, Mohali",
        "Subrata Roy Sahara Stadium",
        "Sardar Patel Stadium, Motera",
        "Zayed Cricket Stadium, Abu Dhabi",
    ):
        assert retired_name not in counts.index


def test_super_over_rows_and_ties_are_identified(clean_data):
    matches_clean, deliveries_clean, summary = clean_data

    super_over = deliveries_clean.loc[deliveries_clean["is_super_over"]]
    assert len(super_over) == 161
    assert int(super_over["total_runs"].sum()) == 286
    assert set(super_over["inning"].unique().tolist()) == {3, 4, 5, 6}
    assert not deliveries_clean.loc[~deliveries_clean["is_super_over"], "inning"].gt(2).any()

    assert int(summary["is_tie"].sum()) == 14
    assert (summary.loc[summary["is_tie"], "super_over"] == "Y").all()
    assert summary.loc[summary["is_tie"], "winner"].notna().all()

    assert int(summary["winner"].isna().sum()) == 5
    assert int(matches_clean["result"].eq("no result").sum()) == 5


def test_match_summary_innings_and_batting_order_flags(summary):
    assert len(summary) == 1095
    assert summary["match_id"].is_unique

    # Three no-result matches have only a first innings; the other two
    # no-result matches have both innings and keep their match total.
    assert int(summary["has_second_innings"].sum()) == 1092
    assert int(summary["total_match_runs"].notna().sum()) == 1092
    assert summary.loc[summary["total_match_runs"].isna(), "winner"].isna().all()

    # 5 no-results + 14 tied super-over matches are excluded from
    # chasing / batting-first splits; the other 1,076 are counted.
    decisive = summary.loc[summary["is_batting_order_decisive"]]
    assert len(decisive) == 1076
    assert int(summary.loc[~summary["is_batting_order_decisive"], "is_tie"].sum()) == 14
    assert int(summary.loc[~summary["is_batting_order_decisive"], "winner"].isna().sum()) == 5

    assert decisive["chasing_win"].notna().all()
    assert decisive["batting_first_win"].notna().all()
    assert (decisive["chasing_win"] + decisive["batting_first_win"]).eq(1).all()

    not_counted = summary.loc[~summary["is_batting_order_decisive"]]
    assert not_counted["chasing_win"].isna().all()
    assert not_counted["batting_first_win"].isna().all()


# ---------------------------------------------------------------------------
# KPI cards and team-filter semantics
# ---------------------------------------------------------------------------
def test_kpi_baseline_all_data(summary, deliveries_clean):
    kpis = M.compute_kpis(summary, deliveries_clean)
    assert kpis == {
        "total_matches": 1095,
        "total_runs": 347470,
        "fours": 29827,
        "sixes": 13036,
        "wickets": 12908,
        "seasons": 17,
    }


def test_boundary_and_wicket_rules(summary, deliveries_clean):
    regulation = deliveries_clean.loc[~deliveries_clean["is_super_over"]]

    all_fours = int(deliveries_clean["batsman_runs"].eq(4).sum())
    all_sixes = int(deliveries_clean["batsman_runs"].eq(6).sum())
    regulation_fours = int(regulation["batsman_runs"].eq(4).sum())
    regulation_sixes = int(regulation["batsman_runs"].eq(6).sum())
    assert all_fours == 29850
    assert all_sixes == 13051
    assert all_fours - regulation_fours == 23
    assert all_sixes - regulation_sixes == 15
    assert not regulation["extras_type"].eq("non boundary").any()

    all_wickets = regulation.loc[regulation["is_wicket"].eq(1)]
    assert len(all_wickets) == 12923
    assert int(all_wickets["dismissal_kind"].eq("retired hurt").sum()) == 15

    # Total wickets excludes retired hurt (15) and includes retired out (3)
    # and obstructing the field (3).
    total_wickets = all_wickets.loc[
        ~all_wickets["dismissal_kind"].isin(["retired hurt", "retired not out"])
    ]
    assert len(total_wickets) == 12908

    # Bowler wickets exclude run out, retired hurt, retired out and obstructing.
    bowler_excluded = {
        "run out",
        "retired hurt",
        "retired not out",
        "retired out",
        "obstructing the field",
    }
    bowler_wickets = all_wickets.loc[
        ~all_wickets["dismissal_kind"].isin(bowler_excluded)
    ]
    assert len(bowler_wickets) == 11795

    all_bowlers = M.top_wicket_takers(deliveries_clean, summary, n=10_000)
    assert int(all_bowlers["wickets"].sum()) == 11795


def test_team_filter_batting_bowling_and_match_semantics(summary, deliveries_clean):
    team = "Mumbai Indians"
    kpis = M.compute_kpis(summary, deliveries_clean, team=team)

    assert kpis == {
        "total_matches": 261,
        "total_runs": 42133,
        "fours": 3634,
        "sixes": 1683,
        "wickets": 1585,
        "seasons": 17,
    }

    filtered_matches = M.filter_matches(summary, team=team)
    regulation = deliveries_clean.loc[
        (~deliveries_clean["is_super_over"])
        & deliveries_clean["match_id"].isin(filtered_matches["match_id"])
    ]
    team_batting = regulation.loc[regulation["batting_team"].eq(team)]
    team_bowling = regulation.loc[regulation["bowling_team"].eq(team)]

    # Runs/fours/sixes come only from the selected team's batting.
    assert kpis["total_runs"] == int(team_batting["total_runs"].sum())
    assert kpis["fours"] == int(team_batting["batsman_runs"].eq(4).sum())
    assert kpis["sixes"] == int(team_batting["batsman_runs"].eq(6).sum())
    assert kpis["total_runs"] != int(regulation["total_runs"].sum())

    # Wickets come only from the selected team's bowling (total-wicket rule).
    expected_wickets = int(
        (
            team_bowling["is_wicket"].eq(1)
            & ~team_bowling["dismissal_kind"].isin(["retired hurt", "retired not out"])
        ).sum()
    )
    assert kpis["wickets"] == expected_wickets
    assert kpis["wickets"] != int(regulation["is_wicket"].sum())

    # Match counts use matches involving the team.
    assert kpis["total_matches"] == len(filtered_matches) == 261
    assert (
        filtered_matches["team1"].eq(team) | filtered_matches["team2"].eq(team)
    ).all()


def test_team_filter_changes_leaderboards_and_rankings(summary, deliveries_clean):
    team = "Mumbai Indians"

    top_bat = M.top_run_scorers(deliveries_clean, summary, team=team)
    assert top_bat["batter"].tolist() == [
        "RG Sharma",
        "KA Pollard",
        "SA Yadav",
        "AT Rayudu",
        "SR Tendulkar",
    ]
    assert top_bat["runs"].tolist() == [5458, 3412, 2986, 2416, 2334]
    assert "V Kohli" not in top_bat["batter"].tolist()

    top_bowl = M.top_wicket_takers(deliveries_clean, summary, team=team)
    assert top_bowl["bowler"].tolist() == [
        "SL Malinga",
        "JJ Bumrah",
        "Harbhajan Singh",
        "MJ McClenaghan",
        "KA Pollard",
    ]
    assert top_bowl["wickets"].tolist() == [170, 165, 127, 71, 69]
    assert "YS Chahal" not in top_bowl["bowler"].tolist()

    top_teams = M.top_teams_by_wins(summary, team=team)
    assert top_teams["team"].tolist() == [team]
    assert int(top_teams.iloc[0]["played"]) == 261
    assert int(top_teams.iloc[0]["wins"]) == 144


# ---------------------------------------------------------------------------
# No-data behavior
# ---------------------------------------------------------------------------
def test_empty_filter_returns_defined_no_data_values(summary, deliveries_clean):
    # Lucknow Super Giants did not exist in 2008.
    kwargs = {"season": 2008, "team": "Lucknow Super Giants"}

    assert M.compute_kpis(summary, deliveries_clean, **kwargs) == {
        "total_matches": 0,
        "total_runs": 0,
        "fours": 0,
        "sixes": 0,
        "wickets": 0,
        "seasons": 0,
    }
    assert M.top_teams_by_wins(summary, **kwargs).empty
    assert M.top_run_scorers(deliveries_clean, summary, **kwargs).empty
    assert M.top_wicket_takers(deliveries_clean, summary, **kwargs).empty
    assert M.season_summary(summary, **kwargs).empty
    assert M.champions_table(summary, **kwargs).empty
    assert M.venue_card(summary, **kwargs) is None
    assert M.venue_highest_totals(deliveries_clean, summary, venue="Wankhede Stadium", **kwargs).empty

    donut = M.wins_by_batting_order(summary, **kwargs)
    assert donut == {
        "batting_first_wins": 0,
        "chasing_wins": 0,
        "total_wins": 0,
        "batting_first_pct": None,
        "chasing_pct": None,
    }

    h2h = M.head_to_head(summary, "Mumbai Indians", "Lucknow Super Giants", season=2008)
    assert h2h["total_matches"] == 0
    assert h2h["team_a_win_pct"] is None
    assert h2h["team_b_win_pct"] is None

    toss = M.toss_impact(summary, **kwargs)
    assert toss["total_matches"] == 0
    assert toss["decided_matches"] == 0
    assert toss["toss_winner_win_pct"] is None
    assert toss["by_decision"]["decided_matches"].sum() == 0

    profile = M.player_profile(
        deliveries_clean, summary, "KL Rahul", season=2008
    )
    assert profile["has_data"] is False
    assert profile["runs"] == 0
    assert profile["strike_rate"] is None
    assert profile["economy"] is None
    assert M.player_season_trend(
        deliveries_clean, summary, "KL Rahul", season=2008
    ).empty


# ---------------------------------------------------------------------------
# Chasing / batting-first, matches won, top teams and champions
# ---------------------------------------------------------------------------
def test_chasing_excludes_super_over_ties_but_wins_still_count(summary):
    donut = M.wins_by_batting_order(summary)
    assert donut["chasing_wins"] == 584
    assert donut["batting_first_wins"] == 492
    assert donut["total_wins"] == 1076
    assert donut["chasing_pct"] == pytest.approx(584 / 1076 * 100)
    assert donut["batting_first_pct"] == pytest.approx(492 / 1076 * 100)
    assert donut["chasing_pct"] + donut["batting_first_pct"] == pytest.approx(100.0)

    # Example: 2019 tie between MI and SRH, won by MI in the super over.
    tie_match = summary.loc[summary["match_id"].eq(1178426)].iloc[0]
    assert tie_match["is_tie"]
    assert tie_match["winner"] == "Mumbai Indians"
    assert np.isnan(tie_match["chasing_win"])
    assert np.isnan(tie_match["batting_first_win"])

    # That super-over win still counts in matches won.
    team_table = M.team_wins_table(summary).set_index("team")
    assert int(team_table.loc["Mumbai Indians", "wins"]) == 144
    assert int(team_table["wins"].sum()) == 1090

    # The 14 tied matches are excluded from every season's batting-order split.
    season_table = M.season_summary(summary)
    assert int(season_table["batting_order_decisive"].sum()) == 1076
    assert int(season_table["matches"].sum()) == 1095

    # A team-filtered donut still uses matches involving that team, excludes ties.
    mi_donut = M.wins_by_batting_order(summary, team="Mumbai Indians")
    mi_matches = M.filter_matches(summary, team="Mumbai Indians")
    assert mi_donut["total_wins"] == int(mi_matches["is_batting_order_decisive"].sum())
    assert mi_donut["total_wins"] < len(mi_matches)


def test_top_teams_by_wins_includes_super_over_winners(summary):
    top5 = M.top_teams_by_wins(summary)
    assert top5["team"].tolist() == [
        "Mumbai Indians",
        "Chennai Super Kings",
        "Kolkata Knight Riders",
        "Royal Challengers Bengaluru",
        "Delhi Capitals",
    ]
    assert top5["wins"].tolist() == [144, 138, 131, 123, 115]
    assert top5["played"].tolist() == [261, 238, 251, 255, 252]
    assert top5["win_pct"].tolist() == pytest.approx(
        [144 / 261 * 100, 138 / 238 * 100, 131 / 251 * 100, 123 / 255 * 100, 115 / 252 * 100]
    )


def test_champions_table_rules(summary):
    assert "venue" not in inspect.signature(M.champions_table).parameters

    all_champions = M.champions_table(summary)
    titles = all_champions.set_index("team")["titles"].to_dict()
    assert titles == {
        "Chennai Super Kings": 5,
        "Mumbai Indians": 5,
        "Kolkata Knight Riders": 3,
        "Deccan Chargers": 1,
        "Gujarat Titans": 1,
        "Rajasthan Royals": 1,
        "Sunrisers Hyderabad": 1,
    }
    assert int(all_champions["titles"].sum()) == 17

    csk = M.champions_table(summary, team="Chennai Super Kings")
    assert csk["team"].tolist() == ["Chennai Super Kings"]
    assert int(csk.iloc[0]["titles"]) == 5
    assert csk.iloc[0]["seasons"] == [2010, 2011, 2018, 2021, 2023]

    mi_2020 = M.champions_table(summary, team="Mumbai Indians", season=2020)
    assert mi_2020["team"].tolist() == ["Mumbai Indians"]
    assert mi_2020.iloc[0]["seasons"] == [2020]

    season_2024 = M.champions_table(summary, season=2024)
    assert season_2024["team"].tolist() == ["Kolkata Knight Riders"]

    # Team filter shows only that team's titles, never other champions.
    csk_only = M.champions_table(summary, team="Chennai Super Kings")
    assert "Mumbai Indians" not in csk_only["team"].tolist()

    # No final won by LSG in 2008 (or ever) -> empty.
    assert M.champions_table(summary, season=2008, team="Lucknow Super Giants").empty


# ---------------------------------------------------------------------------
# Season summary and venue metrics
# ---------------------------------------------------------------------------
def test_season_summary_baseline(summary):
    table = M.season_summary(summary)
    assert table["season"].tolist() == list(range(2008, 2025))
    assert int(table["matches"].sum()) == 1095
    assert int(table["matches_with_both_innings"].sum()) == 1092

    by_season = table.set_index("season")
    assert int(by_season.loc[2008, "matches"]) == 58
    assert by_season.loc[2008, "avg_total_runs"] == pytest.approx(309.26, abs=0.01)
    assert by_season.loc[2024, "avg_total_runs"] == pytest.approx(365.79, abs=0.01)

    # Three one-innings no-results: 2011, 2015 and 2023.
    assert int(by_season.loc[2011, "matches_with_both_innings"]) == 72
    assert int(by_season.loc[2015, "matches_with_both_innings"]) == 58
    assert int(by_season.loc[2023, "matches_with_both_innings"]) == 73

    assert by_season.loc[2008, "chasing_win_pct"] == pytest.approx(62.07, abs=0.01)
    assert by_season.loc[2024, "chasing_win_pct"] == pytest.approx(50.70, abs=0.01)
    assert int(by_season["batting_order_decisive"].sum()) == 1076

    # Season + team filter: matches involving team, avg total runs of both sides.
    csk_2024 = M.season_summary(summary, season=2024, team="Chennai Super Kings")
    assert csk_2024["matches"].tolist() == [14]
    assert csk_2024["batting_order_decisive"].tolist() == [14]


def test_venue_card_fallback_selection_and_no_data(summary):
    card = M.venue_card(summary)
    assert card is not None
    assert card["venue"] == "Wankhede Stadium"  # most used when Venue = All
    assert card["is_fallback"] is True
    assert card["matches"] == 118
    assert card["avg_first_innings"] == pytest.approx(170.25, abs=0.01)
    assert card["batting_order_decisive"] == 117
    assert card["chasing_wins"] == 64
    assert card["batting_first_wins"] == 53
    assert card["chasing_win_pct"] == pytest.approx(64 / 117 * 100)
    assert card["batting_first_win_pct"] == pytest.approx(53 / 117 * 100)

    selected = M.venue_card(summary, venue="Wankhede Stadium")
    assert selected is not None
    assert selected["is_fallback"] is False
    assert selected["venue"] == "Wankhede Stadium"
    assert selected["matches"] == 118

    # With Team = CSK and Season = 2024 and Venue = All, the fallback is the
    # most-used venue among CSK's 2024 matches, not the all-time default.
    csk_2024 = M.venue_card(summary, season=2024, team="Chennai Super Kings")
    assert csk_2024 is not None
    assert csk_2024["venue"] == "MA Chidambaram Stadium"
    assert csk_2024["is_fallback"] is True
    assert csk_2024["matches"] == 7

    # Selected venue with no matches under filters -> no data.
    assert M.venue_card(summary, season=2008, venue="Narendra Modi Stadium, Ahmedabad") is None
    assert M.venue_card(summary, season=2008, team="Lucknow Super Giants") is None


def test_venue_highest_totals(summary, deliveries_clean):
    top = M.venue_highest_totals(
        deliveries_clean, summary, venue="Wankhede Stadium", n=5
    )
    assert top["runs"].tolist() == [235, 234, 230, 226, 223]
    assert top.iloc[0]["batting_team"] == "Royal Challengers Bengaluru"
    assert top.iloc[0]["opponent"] == "Mumbai Indians"
    assert top["innings"].isin([1, 2]).all()

    # With Team filter, only that team's batting totals are ranked.
    mi_top = M.venue_highest_totals(
        deliveries_clean, summary, venue="Wankhede Stadium", team="Mumbai Indians"
    )
    assert mi_top["runs"].tolist() == [234, 223, 218, 214, 213]
    assert (mi_top["batting_team"] == "Mumbai Indians").all()

    assert M.venue_highest_totals(
        deliveries_clean,
        summary,
        season=2008,
        venue="Narendra Modi Stadium, Ahmedabad",
    ).empty


# ---------------------------------------------------------------------------
# Team Analysis metrics
# ---------------------------------------------------------------------------
def test_head_to_head(summary):
    h2h = M.head_to_head(summary, "Mumbai Indians", "Chennai Super Kings")
    assert h2h["total_matches"] == 37
    assert h2h["team_a_wins"] == 20
    assert h2h["team_b_wins"] == 17
    assert h2h["no_result"] == 0
    assert h2h["team_a_win_pct"] == pytest.approx(20 / 37 * 100)
    assert h2h["team_b_win_pct"] == pytest.approx(17 / 37 * 100)

    with pytest.raises(ValueError):
        M.head_to_head(summary, "Mumbai Indians", "Mumbai Indians")


def test_team_season_summary(summary):
    table = M.team_season_summary(summary, "Mumbai Indians")
    assert table["season"].tolist() == list(range(2008, 2025))
    assert int(table["played"].sum()) == 261
    assert int(table["wins"].sum()) == 144
    assert int(table["losses"].sum()) == 117
    assert int(table["no_result"].sum()) == 0
    assert table.set_index("season").loc[2024, "win_pct"] == pytest.approx(4 / 14 * 100)

    assert M.team_season_summary(summary, "Lucknow Super Giants", season=2008).empty


def test_toss_impact(summary):
    toss = M.toss_impact(summary)
    assert toss["total_matches"] == 1095
    assert toss["decided_matches"] == 1090
    assert toss["no_result_matches"] == 5
    assert toss["toss_winner_won"] == 554
    assert toss["toss_loser_won"] == 536
    assert toss["toss_winner_win_pct"] == pytest.approx(554 / 1090 * 100)

    by_decision = toss["by_decision"].set_index("toss_decision")
    assert by_decision.loc["bat", "decided_matches"] == 390
    assert by_decision.loc["bat", "toss_winner_won"] == 177
    assert by_decision.loc["field", "decided_matches"] == 700
    assert by_decision.loc["field", "toss_winner_won"] == 377
    assert by_decision["toss_winner_win_pct"].tolist() == pytest.approx(
        [177 / 390 * 100, 377 / 700 * 100]
    )

    mi_toss = M.toss_impact(summary, team="Mumbai Indians")
    assert mi_toss["total_matches"] == 261
    assert mi_toss["team_toss_won"] == 143
    assert mi_toss["team_won_toss_and_match"] == 78
    assert mi_toss["team_won_after_losing_toss"] == 66
    assert mi_toss["team_toss_conversion_pct"] == pytest.approx(78 / 143 * 100)


def test_team_overview_baseline(summary, deliveries_clean):
    mi = M.team_overview(summary, deliveries_clean, "Mumbai Indians")
    assert mi["matches"] == 261
    assert mi["wins"] == 144
    assert mi["losses"] == 117
    assert mi["no_result"] == 0
    assert mi["win_pct"] == pytest.approx(144 / 261 * 100)
    assert mi["titles"] == 5
    assert mi["finals"] == 6
    assert (mi["highest_total"], mi["lowest_total"]) == (247, 87)
    assert mi["seasons"] == 17

    csk = M.team_overview(summary, deliveries_clean, "Chennai Super Kings", season=2023)
    assert (csk["matches"], csk["wins"], csk["losses"], csk["no_result"]) == (
        16,
        10,
        5,
        1,
    )
    assert csk["win_pct"] == pytest.approx(10 / 16 * 100)
    assert (csk["titles"], csk["finals"]) == (1, 1)
    assert (csk["highest_total"], csk["lowest_total"]) == (235, 144)

    rcb = M.team_overview(
        summary, deliveries_clean, "Royal Challengers Bengaluru", season=2024
    )
    assert (rcb["matches"], rcb["wins"], rcb["losses"], rcb["no_result"]) == (
        15,
        7,
        8,
        0,
    )
    assert (rcb["titles"], rcb["finals"]) == (0, 0)
    assert (rcb["highest_total"], rcb["lowest_total"]) == (262, 153)

    gt = M.team_overview(summary, deliveries_clean, "Gujarat Titans", season=2022)
    assert gt["win_pct"] == pytest.approx(12 / 16 * 100)
    assert (gt["titles"], gt["finals"]) == (1, 1)
    assert (gt["highest_total"], gt["lowest_total"]) == (199, 143)

    dch = M.team_overview(summary, deliveries_clean, "Deccan Chargers")
    assert (dch["matches"], dch["wins"], dch["titles"], dch["finals"]) == (
        75,
        29,
        1,
        1,
    )
    assert (dch["highest_total"], dch["lowest_total"]) == (214, 82)

    empty = M.team_overview(summary, deliveries_clean, "Gujarat Titans", season=2008)
    assert empty["matches"] == 0
    assert empty["win_pct"] is None
    assert empty["highest_total"] is None
    assert empty["lowest_total"] is None


def test_lowest_total_only_completed_full_length_innings(summary, deliveries_clean):
    # MI's 68/2 in 5.3 overs (match 336021, 2008) was a won chase, not a
    # completed innings, so it must not count as their lowest total.
    mi_2008 = M.team_overview(summary, deliveries_clean, "Mumbai Indians", season=2008)
    assert mi_2008["lowest_total"] == 116
    mi = M.team_overview(summary, deliveries_clean, "Mumbai Indians")
    assert mi["lowest_total"] == 87
    assert mi["highest_total"] == 247

    # All out in under 20 overs still counts (RCB 153 all out in 19.4 overs).
    rcb = M.team_overview(
        summary, deliveries_clean, "Royal Challengers Bengaluru", season=2024
    )
    assert rcb["lowest_total"] == 153

    # Full 20 overs without being all out still counts (Pune Warriors 99/9).
    pwi = M.team_overview(summary, deliveries_clean, "Pune Warriors")
    assert pwi["lowest_total"] == 99

    # D/L matches are excluded even when the innings lasted the full 20 overs:
    # CSK 114/4 in 20 overs (match 501245, 2011) and SRH 118/8 in 20 overs
    # (match 980943, 2016) are ignored.
    csk_2011 = M.team_overview(
        summary, deliveries_clean, "Chennai Super Kings", season=2011
    )
    assert csk_2011["lowest_total"] == 128
    srh_2016 = M.team_overview(
        summary, deliveries_clean, "Sunrisers Hyderabad", season=2016
    )
    assert srh_2016["lowest_total"] == 137

    # RCB 2024's 152/6 in 13.4 overs chase and CSK 2023's 138/3 in 18.4 overs
    # chase are unfinished innings and do not set the lowest total.
    csk_2023 = M.team_overview(
        summary, deliveries_clean, "Chennai Super Kings", season=2023
    )
    assert csk_2023["lowest_total"] == 144
    gt_2022 = M.team_overview(summary, deliveries_clean, "Gujarat Titans", season=2022)
    assert gt_2022["lowest_total"] == 143

    # All out under 20 overs counts (Deccan Chargers 82 all out in 18.3 overs).
    dch = M.team_overview(summary, deliveries_clean, "Deccan Chargers")
    assert dch["lowest_total"] == 82


def test_team_batting_order_record(summary):
    mi = M.team_batting_order_record(summary, "Mumbai Indians")
    assert mi["excluded"] == 4
    assert mi["batting_first"]["matches"] == 132
    assert mi["batting_first"]["wins"] == 71
    assert mi["batting_first"]["losses"] == 61
    assert mi["batting_first"]["win_pct"] == pytest.approx(71 / 132 * 100)
    assert mi["chasing"]["matches"] == 125
    assert mi["chasing"]["wins"] == 71
    assert mi["chasing"]["losses"] == 54
    assert mi["chasing"]["win_pct"] == pytest.approx(71 / 125 * 100)
    assert 132 + 125 + mi["excluded"] == 261

    csk = M.team_batting_order_record(summary, "Chennai Super Kings", season=2023)
    assert csk["excluded"] == 1
    assert (csk["batting_first"]["matches"], csk["batting_first"]["wins"]) == (9, 6)
    assert (csk["chasing"]["matches"], csk["chasing"]["wins"]) == (6, 4)
    assert csk["batting_first"]["win_pct"] == pytest.approx(6 / 9 * 100)
    assert csk["chasing"]["win_pct"] == pytest.approx(4 / 6 * 100)

    empty = M.team_batting_order_record(summary, "Gujarat Titans", season=2008)
    assert empty["excluded"] == 0
    assert empty["batting_first"]["matches"] == 0
    assert empty["batting_first"]["win_pct"] is None
    assert empty["chasing"]["win_pct"] is None


def test_team_toss_profile(summary):
    toss = M.team_toss_profile(summary, "Mumbai Indians")
    assert toss["team_toss_won"] == 143
    assert toss["team_won_toss_and_match"] == 78
    assert toss["team_toss_conversion_pct"] == pytest.approx(78 / 143 * 100)
    assert toss["team_won_after_losing_toss"] == 66
    assert toss["team_win_pct_after_losing_toss"] == pytest.approx(66 / 118 * 100)
    assert toss["team_decided_won_toss"] == 143
    assert toss["team_decided_lost_toss"] == 118
    decisions = {item["toss_decision"]: item for item in toss["team_decisions"]}
    assert decisions["bat"]["times"] == 53
    assert decisions["bat"]["wins"] == 30
    assert decisions["bat"]["win_pct"] == pytest.approx(30 / 53 * 100)
    assert decisions["field"]["times"] == 90
    assert decisions["field"]["wins"] == 48
    assert decisions["field"]["win_pct"] == pytest.approx(48 / 90 * 100)

    csk = M.team_toss_profile(summary, "Chennai Super Kings", season=2023)
    assert csk["decided_matches"] == 15
    assert csk["no_result_matches"] == 1
    decisions = {item["toss_decision"]: item for item in csk["team_decisions"]}
    assert decisions["bat"]["times"] == 4
    assert decisions["field"]["times"] == 6
    assert decisions["field"]["decided"] == 5
    assert decisions["field"]["win_pct"] == pytest.approx(4 / 5 * 100)
    assert csk["team_decided_won_toss"] == 9
    assert csk["team_decided_lost_toss"] == 6


def test_team_venue_and_head_to_head_tables(summary):
    venues = M.team_venue_record(summary, "Mumbai Indians")
    assert venues["played"].sum() == 261
    assert len(venues) == 29
    top = venues.iloc[0]
    assert top["venue"] == "Wankhede Stadium"
    assert (top["played"], top["wins"], top["losses"]) == (85, 52, 33)
    assert top["win_pct"] == pytest.approx(52 / 85 * 100)
    assert venues["played"].is_monotonic_decreasing

    h2h = M.team_head_to_head(summary, "Mumbai Indians")
    assert h2h["played"].sum() == 261
    assert len(h2h) == 14
    assert h2h["played"].is_monotonic_decreasing
    by_opp = h2h.set_index("opponent")
    assert by_opp.loc["Chennai Super Kings", "played"] == 37
    assert by_opp.loc["Chennai Super Kings", "wins"] == 20
    assert by_opp.loc["Chennai Super Kings", "win_pct"] == pytest.approx(
        20 / 37 * 100
    )
    assert by_opp.loc["Kolkata Knight Riders", "played"] == 34
    assert by_opp.loc["Kolkata Knight Riders", "wins"] == 23
    assert by_opp.loc["Kochi Tuskers Kerala", "played"] == 1
    assert by_opp.loc["Kochi Tuskers Kerala", "wins"] == 0

    csk_h2h = M.team_head_to_head(summary, "Chennai Super Kings", season=2023)
    lsg = csk_h2h.set_index("opponent").loc["Lucknow Super Giants"]
    assert (lsg["played"], lsg["wins"], lsg["no_result"]) == (2, 1, 1)
    assert int(csk_h2h["played"].sum()) == 16

    assert M.team_venue_record(summary, "Gujarat Titans", season=2008).empty
    assert M.team_head_to_head(summary, "Gujarat Titans", season=2008).empty


def test_team_phase_performance(summary, deliveries_clean):
    phase = M.team_phase_performance(deliveries_clean, summary, "Mumbai Indians")
    assert phase["phase_key"].tolist() == ["powerplay", "middle", "death"]
    assert phase["overs_label"].tolist() == ["1–6", "7–15", "16–20"]

    pp = phase.iloc[0]
    assert (pp["runs_for"], pp["balls_faced"], pp["wickets_lost"]) == (12182, 9394, 358)
    assert pp["run_rate"] == pytest.approx(12182 * 6 / 9394)
    assert (pp["runs_against"], pp["balls_bowled"], pp["wickets_taken"]) == (
        11785,
        9397,
        365,
    )
    assert pp["economy"] == pytest.approx(11785 * 6 / 9397)

    mid = phase.iloc[1]
    assert (mid["runs_for"], mid["balls_faced"], mid["wickets_lost"]) == (
        18062,
        13949,
        594,
    )
    assert mid["run_rate"] == pytest.approx(18062 * 6 / 13949)
    assert (mid["runs_against"], mid["balls_bowled"], mid["wickets_taken"]) == (
        18500,
        14055,
        581,
    )
    assert mid["economy"] == pytest.approx(18500 * 6 / 14055)

    death = phase.iloc[2]
    assert (death["runs_for"], death["balls_faced"], death["wickets_lost"]) == (
        11889,
        6881,
        609,
    )
    assert death["run_rate"] == pytest.approx(11889 * 6 / 6881)
    assert (death["runs_against"], death["balls_bowled"], death["wickets_taken"]) == (
        10966,
        6793,
        509,
    )
    assert death["economy"] == pytest.approx(10966 * 6 / 6793)

    # The three phases cover every regulation MI innings total / legal ball.
    assert phase["runs_for"].sum() == 42133
    assert phase["balls_faced"].sum() == 30224

    csk = M.team_phase_performance(
        deliveries_clean, summary, "Chennai Super Kings", season=2023
    )
    assert csk["runs_for"].tolist() == [843, 1184, 685]
    assert csk["runs_against"].tolist() == [842, 1101, 785]
    assert M.team_phase_performance(
        deliveries_clean, summary, "Gujarat Titans", season=2008
    ).empty


def test_team_biggest_wins(summary, deliveries_clean):
    runs = M.team_biggest_run_wins(summary, deliveries_clean, "Mumbai Indians")
    assert runs["match_id"].tolist() == [1082635, 1136601, 1370351, 980993, 598050]
    assert runs["margin_runs"].tolist() == [146, 102, 81, 80, 65]
    assert runs["opponent"].tolist() == [
        "Delhi Capitals",
        "Kolkata Knight Riders",
        "Lucknow Super Giants",
        "Delhi Capitals",
        "Kolkata Knight Riders",
    ]

    # PBKS 2008 includes a DLS-shortened chase win (match 336022); it must not
    # appear among run-margin wins.
    pbks_2008 = M.team_biggest_run_wins(
        summary, deliveries_clean, "Punjab Kings", season=2008, n=20
    )
    assert 336022 not in pbks_2008["match_id"].tolist()
    assert pbks_2008["match_id"].tolist()[:3] == [335991, 336019, 336003]
    assert pbks_2008["margin_runs"].tolist()[:3] == [66, 41, 9]

    wkts = M.team_biggest_wicket_wins(summary, deliveries_clean, "Mumbai Indians")
    assert wkts["match_id"].tolist() == [1216521, 548377, 829815, 336018, 1216535]
    assert wkts["wickets_left"].tolist() == [10, 10, 9, 9, 9]
    assert wkts["balls_left"].tolist() == [46, 12, 37, 37, 34]

    assert M.team_biggest_run_wins(
        summary, deliveries_clean, "Gujarat Titans", season=2008
    ).empty
    assert M.team_biggest_wicket_wins(
        summary, deliveries_clean, "Gujarat Titans", season=2008
    ).empty


def test_team_recent_results(summary, deliveries_clean):
    recent = M.team_recent_results(summary, deliveries_clean, "Mumbai Indians")
    assert len(recent) == 10
    assert recent["match_id"].tolist() == [
        1426305,
        1426298,
        1426293,
        1426289,
        1426286,
        1426281,
        1426276,
        1426271,
        1426267,
        1426263,
    ]
    assert recent["outcome"].tolist() == ["L", "L", "W", "L", "L", "L", "L", "W", "L", "W"]
    assert recent.iloc[0]["summary"] == "Lost by 18 runs"
    assert recent.iloc[2]["summary"] == "Won by 7 wickets"
    assert recent.iloc[7]["summary"] == "Won by 9 runs"
    assert recent["date"].is_monotonic_decreasing

    # No result, D/L chase win, and super-over results get explicit labels.
    dc_2008 = M.team_recent_results(
        summary, deliveries_clean, "Delhi Capitals", season=2008, n=20
    )
    dls_row = dc_2008.loc[dc_2008["match_id"].eq(336022)].iloc[0]
    assert (dls_row["outcome"], dls_row["summary"]) == ("L", "Lost via D/L method")

    dc_2011 = M.team_recent_results(
        summary, deliveries_clean, "Delhi Capitals", season=2011, n=20
    )
    nr_row = dc_2011.loc[dc_2011["match_id"].eq(501265)].iloc[0]
    assert (nr_row["outcome"], nr_row["summary"]) == ("NR", "No result")

    kkr_2009 = M.team_recent_results(
        summary, deliveries_clean, "Kolkata Knight Riders", season=2009, n=20
    )
    tie_lost = kkr_2009.loc[kkr_2009["match_id"].eq(392190)].iloc[0]
    assert (tie_lost["outcome"], tie_lost["summary"]) == ("L", "Lost super over")

    rr_2009 = M.team_recent_results(
        summary, deliveries_clean, "Rajasthan Royals", season=2009, n=20
    )
    tie_won = rr_2009.loc[rr_2009["match_id"].eq(392190)].iloc[0]
    assert (tie_won["outcome"], tie_won["summary"]) == ("W", "Won super over")

    limited = M.team_recent_results(
        summary, deliveries_clean, "Mumbai Indians", n=3
    )
    assert len(limited) == 3
    assert M.team_recent_results(
        summary, deliveries_clean, "Gujarat Titans", season=2008
    ).empty


# ---------------------------------------------------------------------------
# Player Analysis metrics
# ---------------------------------------------------------------------------
def test_player_leaderboards_baseline(summary, deliveries_clean):
    batters = M.top_run_scorers(deliveries_clean, summary)
    assert batters["batter"].tolist() == [
        "V Kohli",
        "S Dhawan",
        "RG Sharma",
        "DA Warner",
        "SK Raina",
    ]
    assert batters["runs"].tolist() == [8004, 6769, 6628, 6565, 5528]
    assert batters.iloc[0]["balls_faced"] == 6065
    assert batters.iloc[0]["strike_rate"] == pytest.approx(8004 / 6065 * 100)
    assert batters.iloc[0]["fours"] == 706
    assert batters.iloc[0]["sixes"] == 273

    bowlers = M.top_wicket_takers(deliveries_clean, summary)
    assert bowlers["bowler"].tolist() == [
        "YS Chahal",
        "PP Chawla",
        "DJ Bravo",
        "B Kumar",
        "SP Narine",
    ]
    assert bowlers["wickets"].tolist() == [205, 192, 183, 181, 180]
    assert bowlers["economy"].tolist() == pytest.approx(
        [4602 / (3521 / 6), 5108 / (3850 / 6), 4360 / (3120 / 6), 4929 / (3910 / 6), 4571 / (4075 / 6)]
    )
    assert bowlers["wickets"].is_monotonic_decreasing


def test_player_profile_strike_rate_average_and_economy(summary, deliveries_clean):
    kohli = M.player_profile(deliveries_clean, summary, "V Kohli")
    assert kohli["has_data"] is True
    assert kohli["teams"] == ["Royal Challengers Bengaluru"]
    assert kohli["runs"] == 8004
    assert kohli["balls_faced"] == 6065
    assert kohli["strike_rate"] == pytest.approx(8004 / 6065 * 100)
    assert kohli["dismissals"] == 205
    assert kohli["batting_average"] == pytest.approx(8004 / 205)
    assert kohli["fours"] == 706
    assert kohli["sixes"] == 273
    assert kohli["wickets"] == 4
    assert kohli["balls_bowled"] == 251
    assert kohli["runs_conceded"] == 368
    assert kohli["economy"] == pytest.approx(368 / (251 / 6))

    bumrah = M.player_profile(deliveries_clean, summary, "JJ Bumrah")
    assert bumrah["wickets"] == 165
    assert bumrah["balls_bowled"] == 3053
    assert bumrah["runs_conceded"] == 3715
    assert bumrah["economy"] == pytest.approx(3715 / (3053 / 6))
    assert bumrah["runs"] == 68
    assert bumrah["batting_average"] == pytest.approx(68 / 6)

    chahal = M.player_profile(deliveries_clean, summary, "YS Chahal")
    assert chahal["wickets"] == 205
    assert chahal["teams"] == [
        "Mumbai Indians",
        "Rajasthan Royals",
        "Royal Challengers Bengaluru",
    ]

    dhoni = M.player_profile(deliveries_clean, summary, "MS Dhoni")
    assert dhoni["innings_bowled"] == 0
    assert dhoni["economy"] is None
    assert dhoni["wickets"] == 0
    assert dhoni["runs"] == 5243

    # Bowler-only player: batting rates are None, not 0 or NaN.
    nel = M.player_profile(deliveries_clean, summary, "A Nel")
    assert nel["has_data"] is True
    assert nel["innings_batted"] == 0
    assert nel["strike_rate"] is None
    assert nel["batting_average"] is None
    assert nel["wickets"] == 1
    assert nel["economy"] == pytest.approx(31 / 3)


def test_player_filter_interaction_and_search(summary, deliveries_clean):
    # Team filter applies to the player's own team: Kohli never played for MI.
    kohli_for_mi = M.player_profile(
        deliveries_clean, summary, "V Kohli", team="Mumbai Indians"
    )
    assert kohli_for_mi["has_data"] is False
    assert kohli_for_mi["runs"] == 0
    assert kohli_for_mi["strike_rate"] is None

    bumrah_for_mi = M.player_profile(
        deliveries_clean, summary, "JJ Bumrah", team="Mumbai Indians"
    )
    assert bumrah_for_mi["has_data"] is True
    assert bumrah_for_mi["wickets"] == 165

    all_players = M.available_players(deliveries_clean)
    assert len(all_players) == 732
    assert "V Kohli" in all_players
    assert "JJ Bumrah" in all_players
    assert "V Kohli" in M.available_players(deliveries_clean, query="kohli")
    assert M.available_players(deliveries_clean, query="no-such-player") == []

    mi_matches = M.filter_matches(summary, team="Mumbai Indians")
    mi_players = M.available_players(
        deliveries_clean, match_ids=mi_matches["match_id"], team="Mumbai Indians"
    )
    assert len(mi_players) == 148
    assert "JJ Bumrah" in mi_players
    assert "V Kohli" not in mi_players


def test_player_season_trend(summary, deliveries_clean):
    trend = M.player_season_trend(deliveries_clean, summary, "V Kohli")
    assert trend["season"].tolist() == list(range(2008, 2025))
    assert int(trend["runs"].sum()) == 8004
    assert int(trend["wickets"].sum()) == 4
    assert int(trend["fours"].sum()) == 706
    assert int(trend["sixes"].sum()) == 273
    assert int(trend["matches"].sum()) == 245
    by_season = trend.set_index("season")
    assert int(by_season.loc[2016, "runs"]) == 973
    assert int(by_season.loc[2024, "runs"]) == 741

    nel_trend = M.player_season_trend(deliveries_clean, summary, "A Nel")
    assert nel_trend["runs"].tolist() == [0]
    assert nel_trend["wickets"].tolist() == [1]

    assert M.player_season_trend(
        deliveries_clean, summary, "V Kohli", team="Mumbai Indians"
    ).empty


def test_player_batting_and_bowling_stat_sheets(summary, deliveries_clean):
    kohli_bat = M.player_batting_stats(deliveries_clean, summary, "V Kohli")
    assert kohli_bat["has_data"] is True
    assert kohli_bat["matches"] == 245
    assert kohli_bat["innings"] == 244
    assert kohli_bat["runs"] == 8004
    assert kohli_bat["balls_faced"] == 6065
    assert kohli_bat["average"] == pytest.approx(8004 / 205)
    assert kohli_bat["strike_rate"] == pytest.approx(8004 / 6065 * 100)
    assert kohli_bat["highest_score"] == 113
    assert kohli_bat["highest_not_out"] is True
    assert kohli_bat["fifties"] == 55
    assert kohli_bat["hundreds"] == 8
    assert kohli_bat["fours"] == 706
    assert kohli_bat["sixes"] == 273
    assert kohli_bat["ducks"] == 10
    assert kohli_bat["dot_balls"] == 2031
    assert kohli_bat["dot_pct"] == pytest.approx(2031 / 6065 * 100)
    assert kohli_bat["boundary_pct"] == pytest.approx(
        (706 + 273) / 6065 * 100
    )

    kohli_bowl = M.player_bowling_stats(deliveries_clean, summary, "V Kohli")
    assert kohli_bowl["has_data"] is True
    assert kohli_bowl["innings"] == 26
    assert kohli_bowl["balls_bowled"] == 251
    assert kohli_bowl["overs"] == pytest.approx(251 / 6)
    assert kohli_bowl["runs_conceded"] == 368
    assert kohli_bowl["wickets"] == 4
    assert kohli_bowl["economy"] == pytest.approx(368 / (251 / 6))
    assert kohli_bowl["average"] == pytest.approx(368 / 4)
    assert kohli_bowl["strike_rate"] == pytest.approx(251 / 4)
    assert kohli_bowl["best_figures"] == "2/25"
    assert kohli_bowl["four_wicket_hauls"] == 0
    assert kohli_bowl["five_wicket_hauls"] == 0
    assert kohli_bowl["dot_balls"] == 52
    assert kohli_bowl["dot_pct"] == pytest.approx(52 / 251 * 100)

    # Bowler cross-check: 205 wickets, one 5W haul and six 4W hauls.
    chahal_bat = M.player_batting_stats(deliveries_clean, summary, "YS Chahal")
    assert chahal_bat["has_data"] is True
    assert chahal_bat["innings"] == 17
    assert chahal_bat["runs"] == 37
    assert chahal_bat["balls_faced"] == 86
    assert chahal_bat["ducks"] == 1
    chahal_bowl = M.player_bowling_stats(deliveries_clean, summary, "YS Chahal")
    assert chahal_bowl["has_data"] is True
    assert chahal_bowl["innings"] == 159
    assert chahal_bowl["balls_bowled"] == 3521
    assert chahal_bowl["runs_conceded"] == 4602
    assert chahal_bowl["wickets"] == 205
    assert chahal_bowl["economy"] == pytest.approx(4602 / (3521 / 6))
    assert chahal_bowl["average"] == pytest.approx(4602 / 205)
    assert chahal_bowl["strike_rate"] == pytest.approx(3521 / 205)
    assert chahal_bowl["best_figures"] == "5/40"
    assert chahal_bowl["four_wicket_hauls"] == 6
    assert chahal_bowl["five_wicket_hauls"] == 1
    assert chahal_bowl["dot_balls"] == 1194
    assert chahal_bowl["dot_pct"] == pytest.approx(1194 / 3521 * 100)

    # All-rounder: both batting and bowling sheets populated.
    pandya_bat = M.player_batting_stats(deliveries_clean, summary, "HH Pandya")
    pandya_bowl = M.player_bowling_stats(deliveries_clean, summary, "HH Pandya")
    assert pandya_bat["has_data"] is True and pandya_bowl["has_data"] is True
    assert pandya_bat["runs"] == 2525
    assert pandya_bat["innings"] == 128
    assert pandya_bat["highest_score"] == 91
    assert pandya_bat["highest_not_out"] is False
    assert pandya_bowl["wickets"] == 64
    assert pandya_bowl["innings"] == 93
    assert pandya_bowl["balls_bowled"] == 1418
    assert pandya_bowl["best_figures"] == "3/17"
    assert M.player_catches(deliveries_clean, summary, "HH Pandya") == 70
    assert len(M.player_potm_awards(deliveries_clean, summary, "HH Pandya")) == 8

    # Bowler with no batting: batting sheet is empty, rates None.
    nel_bat = M.player_batting_stats(deliveries_clean, summary, "A Nel")
    assert nel_bat["has_data"] is False
    assert nel_bat["matches"] == 1
    assert nel_bat["innings"] == 0
    assert nel_bat["runs"] == 0
    assert nel_bat["average"] is None
    assert nel_bat["strike_rate"] is None
    assert nel_bat["highest_score"] is None
    assert nel_bat["dot_pct"] is None
    assert nel_bat["boundary_pct"] is None
    nel_bowl = M.player_bowling_stats(deliveries_clean, summary, "A Nel")
    assert nel_bowl["has_data"] is True
    assert nel_bowl["innings"] == 1
    assert nel_bowl["balls_bowled"] == 18
    assert nel_bowl["wickets"] == 1
    assert nel_bowl["best_figures"] == "1/31"
    assert nel_bowl["economy"] == pytest.approx(31 / 3)
    assert nel_bowl["dot_balls"] == 7

    # Pure batter: bowling sheet empty, rates None.
    dhoni_bat = M.player_batting_stats(deliveries_clean, summary, "MS Dhoni")
    dhoni_bowl = M.player_bowling_stats(deliveries_clean, summary, "MS Dhoni")
    assert dhoni_bat["has_data"] is True
    assert dhoni_bat["runs"] == 5243
    assert dhoni_bowl["has_data"] is False
    assert dhoni_bowl["innings"] == 0
    assert dhoni_bowl["wickets"] == 0
    assert dhoni_bowl["economy"] is None
    assert dhoni_bowl["average"] is None
    assert dhoni_bowl["best_figures"] is None


def test_player_opponent_filter_scopes_everything(summary, deliveries_clean):
    # Opponent filter: only matches against that team; own team excluded.
    kohli_mi = M.player_batting_stats(
        deliveries_clean, summary, "V Kohli", opponent="Mumbai Indians"
    )
    assert kohli_mi["has_data"] is True
    assert kohli_mi["matches"] == 32
    assert kohli_mi["innings"] == 32
    assert kohli_mi["runs"] == 855
    assert kohli_mi["balls_faced"] == 674
    assert kohli_mi["strike_rate"] == pytest.approx(855 / 674 * 100)
    assert kohli_mi["highest_score"] == 92
    assert M.player_catches(
        deliveries_clean, summary, "V Kohli", opponent="Mumbai Indians"
    ) == 13
    assert M.player_potm_awards(
        deliveries_clean, summary, "V Kohli", opponent="Mumbai Indians"
    ).empty

    kohli_mi_trend = M.player_season_trend(
        deliveries_clean, summary, "V Kohli", opponent="Mumbai Indians"
    )
    assert kohli_mi_trend["season"].tolist() == list(range(2008, 2025))
    assert int(kohli_mi_trend["matches"].sum()) == 32
    assert int(kohli_mi_trend["runs"].sum()) == 855
    assert int(kohli_mi_trend["wickets"].sum()) == 0

    kohli_mi_opp = M.player_by_opponent(
        deliveries_clean, summary, "V Kohli", opponent="Mumbai Indians"
    )
    assert kohli_mi_opp["opponent"].tolist() == ["Mumbai Indians"]
    assert int(kohli_mi_opp.iloc[0]["matches"]) == 32
    assert int(kohli_mi_opp.iloc[0]["runs"]) == 855

    # Season + opponent combine.
    kohli_mi_2016 = M.player_batting_stats(
        deliveries_clean,
        summary,
        "V Kohli",
        season=2016,
        opponent="Mumbai Indians",
    )
    assert kohli_mi_2016["matches"] == 2
    assert kohli_mi_2016["runs"] == 40

    kohli_2016 = M.player_batting_stats(
        deliveries_clean, summary, "V Kohli", season=2016
    )
    assert kohli_2016["matches"] == 16
    assert kohli_2016["runs"] == 973
    assert kohli_2016["strike_rate"] == pytest.approx(973 / 640 * 100)
    assert kohli_2016["highest_score"] == 113

    # Chahal (bowler) against his former team and in one season.
    chahal_rcb = M.player_bowling_stats(
        deliveries_clean,
        summary,
        "YS Chahal",
        opponent="Royal Challengers Bengaluru",
    )
    assert chahal_rcb["has_data"] is True
    assert chahal_rcb["innings"] == 7
    assert chahal_rcb["balls_bowled"] == 168
    assert chahal_rcb["wickets"] == 6
    assert chahal_rcb["best_figures"] == "2/15"
    assert chahal_rcb["economy"] == pytest.approx(225 / (168 / 6))
    chahal_2022 = M.player_bowling_stats(
        deliveries_clean, summary, "YS Chahal", season=2022
    )
    assert chahal_2022["innings"] == 17
    assert chahal_2022["balls_bowled"] == 408
    assert chahal_2022["wickets"] == 27
    assert chahal_2022["best_figures"] == "5/40"
    assert chahal_2022["economy"] == pytest.approx(527 / (408 / 6))

    # No-data case: a player against the only team they played for, and a
    # player/opponent combination with no batting or bowling rows.
    kohli_vs_rcb_bat = M.player_batting_stats(
        deliveries_clean,
        summary,
        "V Kohli",
        opponent="Royal Challengers Bengaluru",
    )
    kohli_vs_rcb_bowl = M.player_bowling_stats(
        deliveries_clean,
        summary,
        "V Kohli",
        opponent="Royal Challengers Bengaluru",
    )
    assert kohli_vs_rcb_bat["has_data"] is False
    assert kohli_vs_rcb_bat["matches"] == 0
    assert kohli_vs_rcb_bat["runs"] == 0
    assert kohli_vs_rcb_bat["average"] is None
    assert kohli_vs_rcb_bowl["has_data"] is False
    assert kohli_vs_rcb_bowl["wickets"] == 0
    assert M.player_catches(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ) == 0
    assert M.player_potm_awards(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty
    assert M.player_by_opponent(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty
    assert M.player_by_venue(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty
    assert M.player_phase_performance(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty
    assert M.player_dismissal_types(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty
    empty_matchups = M.player_matchups(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    )
    assert empty_matchups["as_batter"].empty
    assert empty_matchups["as_bowler"].empty
    assert M.player_season_trend(
        deliveries_clean, summary, "V Kohli", opponent="Royal Challengers Bengaluru"
    ).empty

    nel_no_data = M.player_batting_stats(
        deliveries_clean, summary, "A Nel", opponent="Pune Warriors"
    )
    assert nel_no_data["has_data"] is False
    assert nel_no_data["matches"] == 0
    assert M.player_bowling_stats(
        deliveries_clean, summary, "A Nel", opponent="Pune Warriors"
    )["has_data"] is False


def test_player_splits_dismissals_matchups_catches_and_awards(
    summary, deliveries_clean
):
    # By opponent: sorted by matches, then runs / wickets.
    by_opp = M.player_by_opponent(deliveries_clean, summary, "V Kohli")
    assert by_opp.columns.tolist() == ["opponent", *M.PLAYER_SPLIT_COLUMNS]
    assert by_opp["opponent"].tolist()[:3] == [
        "Chennai Super Kings",
        "Punjab Kings",
        "Mumbai Indians",
    ]
    top = by_opp.iloc[0]
    assert int(top["matches"]) == 32
    assert int(top["runs"]) == 1053
    assert int(top["balls_faced"]) == 834
    assert top["strike_rate"] == pytest.approx(1053 / 834 * 100)
    assert int(top["wickets"]) == 1
    assert int(top["balls_bowled"]) == 60
    assert top["economy"] == pytest.approx(101 / 10)
    assert by_opp["matches"].is_monotonic_decreasing
    assert int(by_opp["matches"].sum()) == 245
    assert int(by_opp["runs"].sum()) == 8004

    # By venue: same split columns, sorted by matches.
    by_venue = M.player_by_venue(deliveries_clean, summary, "V Kohli")
    assert by_venue.columns.tolist() == ["venue", *M.PLAYER_SPLIT_COLUMNS]
    top_venue = by_venue.iloc[0]
    assert top_venue["venue"] == "M Chinnaswamy Stadium"
    assert int(top_venue["matches"]) == 86
    assert int(top_venue["runs"]) == 3040
    assert top_venue["strike_rate"] == pytest.approx(3040 / 2132 * 100)
    assert int(top_venue["wickets"]) == 1
    assert by_venue["matches"].is_monotonic_decreasing
    assert by_venue["venue"].is_unique
    assert int(by_venue["matches"].sum()) == 245
    assert int(by_venue["runs"].sum()) == 8004

    # Phase split: powerplay 1-6, middle 7-15, death 16-20 (0-based overs).
    phase = M.player_phase_performance(deliveries_clean, summary, "V Kohli")
    assert phase.columns.tolist() == M.PLAYER_PHASE_COLUMNS
    assert phase["phase_key"].tolist() == ["powerplay", "middle", "death"]
    assert phase["phase"].tolist() == ["Powerplay", "Middle", "Death"]
    power, middle, death = phase.itertuples(index=False)
    assert int(power.runs) == 2799 and int(power.balls_faced) == 2276
    assert power.strike_rate == pytest.approx(2799 / 2276 * 100)
    assert int(power.wickets) == 0 and int(power.balls_bowled) == 0
    assert pd.isna(power.economy)
    assert int(middle.runs) == 3736 and int(middle.balls_faced) == 3005
    assert middle.strike_rate == pytest.approx(3736 / 3005 * 100)
    assert int(middle.wickets) == 3
    assert int(middle.balls_bowled) == 225
    assert int(middle.runs_conceded) == 312
    assert middle.economy == pytest.approx(312 / (225 / 6))
    assert int(death.runs) == 1469 and int(death.balls_faced) == 784
    assert death.strike_rate == pytest.approx(1469 / 784 * 100)
    assert int(death.wickets) == 1
    assert int(death.balls_bowled) == 26
    assert int(death.runs_conceded) == 56
    assert death.economy == pytest.approx(56 / (26 / 6))
    assert int(phase["runs"].sum()) == 8004
    assert int(phase["balls_faced"].sum()) == 6065
    assert int(phase["wickets"].sum()) == 4
    assert int(phase["balls_bowled"].sum()) == 251

    # Bowler phases: Chahal's wickets by phase.
    chahal_phase = M.player_phase_performance(
        deliveries_clean, summary, "YS Chahal"
    )
    assert chahal_phase["wickets"].tolist() == [17, 129, 59]
    assert chahal_phase["balls_bowled"].tolist() == [398, 2510, 613]
    assert int(chahal_phase["balls_bowled"].sum()) == 3521
    assert int(chahal_phase["runs_conceded"].sum()) == 4602
    assert chahal_phase.iloc[0]["runs"] == 0
    assert pd.isna(chahal_phase.iloc[0]["strike_rate"])

    # Dismissal types match the profile's dismissal count.
    dismissals = M.player_dismissal_types(deliveries_clean, summary, "V Kohli")
    assert dismissals.columns.tolist() == M.PLAYER_DISMISSAL_COLUMNS
    assert dismissals["dismissal"].tolist() == [
        "caught",
        "bowled",
        "lbw",
        "run out",
        "stumped",
        "caught and bowled",
    ]
    assert dismissals["label"].tolist() == [
        "Caught",
        "Bowled",
        "LBW",
        "Run out",
        "Stumped",
        "Caught & bowled",
    ]
    assert dismissals["count"].tolist() == [138, 39, 12, 7, 5, 4]
    assert int(dismissals["count"].sum()) == 205
    assert dismissals["pct"].sum() == pytest.approx(100.0)
    assert dismissals.iloc[0]["pct"] == pytest.approx(138 / 205 * 100)

    # Batter vs bowler matchups: top by dismissals (batting) and wickets.
    matchups = M.player_matchups(deliveries_clean, summary, "V Kohli")
    as_batter = matchups["as_batter"]
    as_bowler = matchups["as_bowler"]
    assert as_batter.columns.tolist() == M.PLAYER_MATCHUP_BATTER_COLUMNS
    assert as_bowler.columns.tolist() == M.PLAYER_MATCHUP_BOWLER_COLUMNS
    assert len(as_batter) == 6 and len(as_bowler) == 6
    top_bowler = as_batter.iloc[0]
    assert top_bowler["bowler"] == "Sandeep Sharma"
    assert int(top_bowler["balls"]) == 74
    assert int(top_bowler["runs"]) == 104
    assert int(top_bowler["dismissals"]) == 7
    assert top_bowler["strike_rate"] == pytest.approx(104 / 74 * 100)
    assert as_batter["dismissals"].is_monotonic_decreasing
    top_batter = as_bowler.iloc[0]
    assert top_batter["batter"] == "LPC Silva"
    assert int(top_batter["balls"]) == 2
    assert int(top_batter["runs_conceded"]) == 0
    assert int(top_batter["wickets"]) == 1
    assert top_batter["economy"] == pytest.approx(0.0)
    assert as_bowler["wickets"].is_monotonic_decreasing
    assert int(as_batter["balls"].max()) <= 150
    limited = M.player_matchups(deliveries_clean, summary, "V Kohli", limit=2)
    assert len(limited["as_batter"]) == 2 and len(limited["as_bowler"]) == 2

    # Catches: caught dismissals as fielder plus caught-and-bowled dismissals
    # credited to the bowler (fielders are null on C&B rows).
    assert M.player_catches(deliveries_clean, summary, "V Kohli") == 114
    assert M.player_catches(deliveries_clean, summary, "YS Chahal") == 30
    assert M.player_catches(deliveries_clean, summary, "MS Dhoni") == 152
    assert M.player_catches(deliveries_clean, summary, "HH Pandya") == 70
    assert M.player_catches(deliveries_clean, summary, "RG Sharma") == 101
    assert M.player_catches(deliveries_clean, summary, "SP Narine") == 33
    assert M.player_catches(deliveries_clean, summary, "DJ Bravo") == 80
    assert M.player_catches(deliveries_clean, summary, "A Nel") == 0
    # Opponent filter scopes caught and caught-and-bowled alike.
    assert (
        M.player_catches(
            deliveries_clean, summary, "HH Pandya", opponent="Chennai Super Kings"
        )
        == 9
    )
    assert (
        M.player_catches(
            deliveries_clean,
            summary,
            "YS Chahal",
            opponent="Kolkata Knight Riders",
        )
        == 2
    )

    # Player of the Match awards: newest first, opponent derived from the
    # player's own team in the match.
    awards = M.player_potm_awards(deliveries_clean, summary, "V Kohli")
    assert awards.columns.tolist() == M.PLAYER_POTM_COLUMNS
    assert len(awards) == 18
    assert awards["match_id"].is_unique
    latest = awards.iloc[0]
    assert int(latest["match_id"]) == 1426296
    assert pd.Timestamp(latest["date"]) == pd.Timestamp("2024-05-09")
    assert int(latest["season"]) == 2024
    assert latest["opponent"] == "Punjab Kings"
    assert latest["venue"] == "Himachal Pradesh Cricket Association Stadium"
    assert awards["date"].is_monotonic_decreasing
    assert not awards["opponent"].eq("Royal Challengers Bengaluru").any()
    chahal_awards = M.player_potm_awards(deliveries_clean, summary, "YS Chahal")
    assert len(chahal_awards) == 6
    assert chahal_awards.iloc[0]["opponent"] == "Kolkata Knight Riders"
    assert int(chahal_awards.iloc[0]["season"]) == 2022
    assert M.player_potm_awards(deliveries_clean, summary, "A Nel").empty
    assert M.player_potm_awards(
        deliveries_clean, summary, "V Kohli", season=2024
    )["match_id"].tolist() == [1426296, 1422124]


# ---------------------------------------------------------------------------
# Team strip and filter options
# ---------------------------------------------------------------------------
def test_current_teams_strip_and_filter_options(summary):
    strip = M.current_teams_strip()
    assert len(strip) == 10
    assert [row["short"] for row in strip] == [
        "CSK",
        "DC",
        "GT",
        "KKR",
        "LSG",
        "MI",
        "PBKS",
        "RR",
        "RCB",
        "SRH",
    ]
    assert [row["team"] for row in strip] == list(CURRENT_TEAMS)

    options = M.filter_options(summary)
    assert options["seasons"] == list(range(2008, 2025))
    assert len(options["teams"]) == 15
    assert len(options["venues"]) == 36
    assert "Wankhede Stadium" in options["venues"]
    assert "Feroz Shah Kotla" not in options["venues"]


# ---------------------------------------------------------------------------
# Venue Insights and Records (Step D)
# ---------------------------------------------------------------------------
def test_venue_directory_and_options(summary):
    table = M.venue_directory(summary)
    assert table.columns.tolist() == M.VENUE_DIRECTORY_COLUMNS
    assert len(table) == 36
    assert int(table["matches"].sum()) == 1095
    assert table["matches"].is_monotonic_decreasing
    assert table.iloc[0].to_dict() == {
        "venue": "Wankhede Stadium",
        "city": "Mumbai",
        "matches": 118,
        "first_season": 2008,
        "last_season": 2024,
    }
    second = table.iloc[1]
    assert second["venue"] == "M Chinnaswamy Stadium"
    assert second["city"] == "Bangalore"
    assert int(second["matches"]) == 94
    long_name = "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow"
    long_row = table.loc[table["venue"].eq(long_name)].iloc[0]
    assert long_row["city"] == "Lucknow"
    assert int(long_row["matches"]) == 14
    assert (int(long_row["first_season"]), int(long_row["last_season"])) == (2023, 2024)

    options = M.venue_options(summary)
    assert options == table["venue"].tolist()
    assert options[0] == "Wankhede Stadium"
    assert len(options) == 36


def test_venue_scoring_totals(summary, deliveries_clean):
    totals = M.venue_scoring_totals(
        deliveries_clean, summary, venue="Wankhede Stadium", n=5
    )
    assert set(totals) == {"highest", "lowest"}
    highest = totals["highest"]
    lowest = totals["lowest"]
    assert highest.columns.tolist() == M.VENUE_SCORING_COLUMNS
    assert lowest.columns.tolist() == M.VENUE_SCORING_COLUMNS
    assert highest["runs"].tolist() == [235, 234, 230, 226, 223]
    top = highest.iloc[0]
    assert top["match_id"] == 829795 and int(top["season"]) == 2015
    assert top["batting_team"] == "Royal Challengers Bengaluru"
    assert top["opponent"] == "Mumbai Indians"
    assert (int(top["innings"]), int(top["runs"]), int(top["balls"]), int(top["wickets"])) == (
        1,
        235,
        120,
        1,
    )
    assert bool(top["all_out"]) is False

    assert lowest["runs"].tolist() == [67, 79, 87, 87, 92]
    bottom = lowest.iloc[0]
    assert bottom["match_id"] == 336021 and int(bottom["season"]) == 2008
    assert bottom["batting_team"] == "Kolkata Knight Riders"
    assert bottom["opponent"] == "Mumbai Indians"
    assert (int(bottom["innings"]), int(bottom["runs"]), int(bottom["balls"]), int(bottom["wickets"])) == (
        1,
        67,
        92,
        10,
    )
    assert bool(bottom["all_out"]) is True
    assert lowest["runs"].is_monotonic_increasing
    assert lowest["balls"].ge(1).all()

    # Lowest totals only use full-length, non-DLS, completed innings.
    meta = summary.set_index("match_id")
    for table in (highest, lowest):
        assert meta.loc[table["match_id"], "winner"].notna().all()
    low_meta = meta.loc[lowest["match_id"]]
    assert low_meta["method"].isna().all()
    assert low_meta["target_overs"].eq(20.0).all()
    assert (lowest["wickets"].ge(10) | lowest["balls"].ge(120)).all()

    # Wankhede 2024: the 125 (9 wickets, full 20 overs) is a valid lowest
    # total; the highest is MI's 234/5 vs Delhi Capitals.
    totals_2024 = M.venue_scoring_totals(
        deliveries_clean,
        summary,
        season=2024,
        venue="Wankhede Stadium",
        n=5,
    )
    assert totals_2024["highest"]["runs"].tolist() == [234, 214, 206, 205, 199]
    assert totals_2024["lowest"]["runs"].tolist() == [125, 145, 169, 173, 186]
    lowest_2024 = totals_2024["lowest"].iloc[0]
    assert lowest_2024["match_id"] == 1422132
    assert lowest_2024["batting_team"] == "Mumbai Indians"
    assert (int(lowest_2024["runs"]), int(lowest_2024["balls"]), int(lowest_2024["wickets"])) == (
        125,
        120,
        9,
    )
    assert bool(lowest_2024["all_out"]) is False
    assert bool(totals_2024["lowest"].iloc[1]["all_out"]) is True

    # Team filter keeps only that team's batting innings.
    mi = M.venue_scoring_totals(
        deliveries_clean,
        summary,
        venue="Wankhede Stadium",
        team="Mumbai Indians",
        n=5,
    )
    assert mi["highest"]["runs"].tolist() == [234, 223, 218, 214, 213]
    assert mi["lowest"]["runs"].tolist() == [87, 92, 101, 108, 121]
    assert mi["highest"]["batting_team"].eq("Mumbai Indians").all()
    assert mi["lowest"]["batting_team"].eq("Mumbai Indians").all()

    # Venue-season gaps return empty frames with the full schema.
    gap = M.venue_scoring_totals(
        deliveries_clean, summary, season=2009, venue="Wankhede Stadium"
    )
    assert gap["highest"].empty and gap["lowest"].empty
    assert gap["highest"].columns.tolist() == M.VENUE_SCORING_COLUMNS
    assert gap["lowest"].columns.tolist() == M.VENUE_SCORING_COLUMNS
    assert M.venue_scoring_totals(
        deliveries_clean, summary, venue="Wankhede Stadium", team="No Such Team"
    )["highest"].empty


def test_venue_team_records(summary):
    table = M.venue_team_records(summary, venue="Wankhede Stadium")
    assert table.columns.tolist() == M.VENUE_TEAM_RECORD_COLUMNS
    assert len(table) == 15
    assert int(table["played"].sum()) == 2 * 118
    assert int(table["wins"].sum()) == 118
    assert int(table["losses"].sum()) == 118
    assert int(table["no_result"].sum()) == 0
    assert table["wins"].is_monotonic_decreasing
    top = table.iloc[0]
    assert top["team"] == "Mumbai Indians"
    assert (int(top["played"]), int(top["wins"]), int(top["losses"]), int(top["no_result"])) == (
        85,
        52,
        33,
        0,
    )
    assert top["win_pct"] == pytest.approx(52 / 85 * 100)
    csk = table.loc[table["team"].eq("Chennai Super Kings")].iloc[0]
    assert (int(csk["played"]), int(csk["wins"]), int(csk["losses"])) == (25, 13, 12)
    rps = table.loc[table["team"].eq("Rising Pune Supergiant")].iloc[0]
    assert (int(rps["played"]), int(rps["wins"]), int(rps["losses"])) == (3, 3, 0)
    assert rps["win_pct"] == pytest.approx(100.0)

    # Season scope and team scope.
    season_2024 = M.venue_team_records(
        summary, season=2024, venue="Wankhede Stadium"
    )
    assert len(season_2024) == 8
    mi_2024 = season_2024.iloc[0]
    assert mi_2024["team"] == "Mumbai Indians"
    assert (int(mi_2024["played"]), int(mi_2024["wins"]), int(mi_2024["losses"])) == (7, 3, 4)
    assert mi_2024["win_pct"] == pytest.approx(3 / 7 * 100)
    assert int(season_2024["played"].sum()) == 14
    only_mi = M.venue_team_records(
        summary, venue="Wankhede Stadium", team="Mumbai Indians"
    )
    assert only_mi["team"].tolist() == ["Mumbai Indians"]
    assert int(only_mi.iloc[0]["played"]) == 85
    assert M.venue_team_records(
        summary, venue="Wankhede Stadium", team="No Such Team"
    ).empty
    gap = M.venue_team_records(summary, season=2009, venue="Wankhede Stadium")
    assert gap.empty and gap.columns.tolist() == M.VENUE_TEAM_RECORD_COLUMNS

    # No-result matches count as played for both sides but not as wins/losses;
    # ordering is wins, win %, played, team.
    synthetic = pd.DataFrame(
        {
            "season": [2024, 2024, 2024],
            "venue": ["Test Ground"] * 3,
            "team1": ["A", "A", "B"],
            "team2": ["B", "C", "C"],
            "winner": ["A", None, "C"],
        }
    )
    records = M.venue_team_records(synthetic, venue="Test Ground", season=2024)
    assert records["team"].tolist() == ["A", "C", "B"]
    a, c, b = records.itertuples(index=False)
    assert (int(a.played), int(a.wins), int(a.losses), int(a.no_result)) == (2, 1, 0, 1)
    assert a.win_pct == pytest.approx(50.0)
    assert (int(c.played), int(c.wins), int(c.losses), int(c.no_result)) == (2, 1, 0, 1)
    assert c.win_pct == pytest.approx(50.0)
    assert (int(b.played), int(b.wins), int(b.losses), int(b.no_result)) == (2, 0, 2, 0)
    assert b.win_pct == pytest.approx(0.0)


def test_record_highest_scores(summary, deliveries_clean):
    top = M.record_highest_scores(deliveries_clean, summary, n=5)
    assert top.columns.tolist() == M.RECORD_HIGHEST_SCORE_COLUMNS
    assert top["match_id"].tolist() == [598027, 335982, 1304112, 829795, 1216510]
    assert top["batter"].tolist() == [
        "CH Gayle",
        "BB McCullum",
        "Q de Kock",
        "AB de Villiers",
        "KL Rahul",
    ]
    assert top["batting_team"].tolist() == [
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Lucknow Super Giants",
        "Royal Challengers Bengaluru",
        "Punjab Kings",
    ]
    assert top["opponent"].tolist() == [
        "Pune Warriors",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
    ]
    assert top["season"].tolist() == [2013, 2008, 2022, 2015, 2020]
    assert top["runs"].tolist() == [175, 158, 140, 133, 132]
    assert top["balls"].tolist() == [66, 73, 70, 59, 69]
    assert top["not_out"].all()
    assert not top["dismissed"].any()
    for row in top.itertuples(index=False):
        assert row.strike_rate == pytest.approx(row.runs / row.balls * 100)
    first = top.iloc[0]
    assert str(first["date"])[:10] == "2013-04-23"
    assert first["venue"] == "M Chinnaswamy Stadium"
    assert int(first["innings"]) == 1

    # Verify the Gayle innings directly from deliveries: wides do not count
    # as balls faced and he was not dismissed.
    gayle = deliveries_clean.loc[
        deliveries_clean["match_id"].eq(598027)
        & deliveries_clean["inning"].eq(1)
        & deliveries_clean["batter"].eq("CH Gayle")
    ]
    assert int(gayle["batsman_runs"].sum()) == 175
    assert int((~gayle["is_wide"].astype(bool)).sum()) == 66
    assert int(gayle["is_wicket"].sum()) == 0

    # Dismissed batters are flagged correctly (SP Narine 109 in 2024).
    season_2024 = M.record_highest_scores(
        deliveries_clean, summary, n=3, season=2024
    )
    assert season_2024["match_id"].tolist() == [1426277, 1422137, 1426269]
    assert season_2024["batter"].tolist() == ["MP Stoinis", "V Kohli", "SP Narine"]
    assert season_2024["runs"].tolist() == [124, 113, 109]
    assert season_2024["not_out"].tolist() == [True, True, False]
    assert season_2024["dismissed"].tolist() == [False, False, True]
    assert (season_2024["season"] == 2024).all()

    rcb = M.record_highest_scores(
        deliveries_clean, summary, n=3, team="Royal Challengers Bengaluru"
    )
    assert rcb["match_id"].tolist() == [598027, 829795, 980987]
    assert rcb["batter"].tolist() == ["CH Gayle", "AB de Villiers", "AB de Villiers"]
    assert rcb["runs"].tolist() == [175, 133, 129]
    assert rcb["batting_team"].eq("Royal Challengers Bengaluru").all()

    # Both out and not-out innings appear in a wider slice.
    wider = M.record_highest_scores(deliveries_clean, summary, n=4000)
    assert wider["not_out"].any() and (~wider["not_out"]).any()
    assert wider["not_out"].eq(~wider["dismissed"]).all()
    assert int(wider.loc[~wider["not_out"], "runs"].max()) == 129

    empty = M.record_highest_scores(
        deliveries_clean, summary, team="No Such Team"
    )
    assert empty.empty and empty.columns.tolist() == M.RECORD_HIGHEST_SCORE_COLUMNS
    assert M.record_highest_scores(
        deliveries_clean, summary, venue="Wankhede Stadium", season=2009
    ).empty


def test_record_best_bowling(summary, deliveries_clean):
    top = M.record_best_bowling(deliveries_clean, summary, n=5)
    assert top.columns.tolist() == M.RECORD_BEST_BOWLING_COLUMNS
    assert top["match_id"].tolist() == [1178394, 336005, 980979, 392182, 1370351]
    assert top["bowler"].tolist() == [
        "AS Joseph",
        "Sohail Tanvir",
        "A Zampa",
        "A Kumble",
        "Akash Madhwal",
    ]
    assert top["bowling_team"].tolist() == [
        "Mumbai Indians",
        "Rajasthan Royals",
        "Rising Pune Supergiant",
        "Royal Challengers Bengaluru",
        "Mumbai Indians",
    ]
    assert top["opponent"].tolist() == [
        "Sunrisers Hyderabad",
        "Chennai Super Kings",
        "Sunrisers Hyderabad",
        "Rajasthan Royals",
        "Lucknow Super Giants",
    ]
    assert top["season"].tolist() == [2019, 2008, 2016, 2009, 2023]
    assert top["wickets"].tolist() == [6, 6, 6, 5, 5]
    assert top["runs_conceded"].tolist() == [12, 14, 19, 5, 5]
    assert top["balls"].tolist() == [22, 24, 24, 19, 21]
    for row in top.itertuples(index=False):
        assert row.economy == pytest.approx(row.runs_conceded / (row.balls / 6))
    assert top.iloc[0]["venue"] == "Rajiv Gandhi International Stadium"
    assert int(top.iloc[0]["innings"]) == 2

    season_2024 = M.record_best_bowling(
        deliveries_clean, summary, n=3, season=2024
    )
    assert season_2024["match_id"].tolist() == [1426276, 1426263, 1422139]
    assert season_2024["bowler"].tolist() == [
        "Sandeep Sharma",
        "JJ Bumrah",
        "Yash Thakur",
    ]
    assert season_2024["wickets"].tolist() == [5, 5, 5]
    assert season_2024["runs_conceded"].tolist() == [18, 21, 30]
    assert season_2024["balls"].tolist() == [24, 24, 23]
    assert (season_2024["season"] == 2024).all()

    mi = M.record_best_bowling(
        deliveries_clean, summary, n=3, team="Mumbai Indians"
    )
    assert mi["match_id"].tolist() == [1178394, 1370351, 1304102]
    assert mi["bowler"].tolist() == ["AS Joseph", "Akash Madhwal", "JJ Bumrah"]
    assert mi["bowling_team"].eq("Mumbai Indians").all()

    empty = M.record_best_bowling(deliveries_clean, summary, team="No Such Team")
    assert empty.empty and empty.columns.tolist() == M.RECORD_BEST_BOWLING_COLUMNS
    assert M.record_best_bowling(
        deliveries_clean, summary, venue="Wankhede Stadium", season=2009
    ).empty


def test_record_biggest_wins(summary, deliveries_clean):
    runs = M.record_biggest_run_wins(summary, deliveries_clean, n=5)
    assert runs.columns.tolist() == M.RECORD_BIG_RUN_WIN_COLUMNS
    assert runs["match_id"].tolist() == [1082635, 980987, 335982, 829785, 598027]
    assert runs["winner"].tolist() == [
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Royal Challengers Bengaluru",
        "Royal Challengers Bengaluru",
    ]
    assert runs["opponent"].tolist() == [
        "Delhi Capitals",
        "Gujarat Lions",
        "Royal Challengers Bengaluru",
        "Punjab Kings",
        "Pune Warriors",
    ]
    assert runs["season"].tolist() == [2017, 2016, 2008, 2015, 2013]
    assert runs["margin_runs"].tolist() == [146, 144, 140, 138, 130]
    assert runs["first_innings_runs"].tolist() == [212, 248, 222, 226, 263]
    assert runs["second_innings_runs"].tolist() == [66, 104, 82, 88, 133]
    assert (
        runs["margin_runs"]
        == runs["first_innings_runs"] - runs["second_innings_runs"]
    ).all()
    assert runs["margin_runs"].is_monotonic_decreasing

    mi = M.record_biggest_run_wins(
        summary, deliveries_clean, n=3, team="Mumbai Indians"
    )
    assert mi["match_id"].tolist() == [1082635, 1136601, 1370351]
    assert mi["margin_runs"].tolist() == [146, 102, 81]
    assert mi["winner"].eq("Mumbai Indians").all()
    season_2024 = M.record_biggest_run_wins(
        summary, deliveries_clean, n=3, season=2024
    )
    assert season_2024["match_id"].tolist() == [1422134, 1426292, 1426284]
    assert season_2024["margin_runs"].tolist() == [106, 98, 78]
    assert (season_2024["season"] == 2024).all()

    # D/L and shortened matches are excluded even when the margin is large
    # (e.g. CSK's 94-run D/L win over KKR in 2008, match 336025).
    all_runs = M.record_biggest_run_wins(summary, deliveries_clean, n=2000)
    assert 336025 not in set(all_runs["match_id"])
    meta = summary.set_index("match_id").loc[all_runs["match_id"]]
    assert meta["method"].isna().all()
    assert meta["target_overs"].eq(20.0).all()
    assert meta["result"].eq("runs").all()
    assert meta["winner"].eq(meta["first_batting_team"]).all()

    empty = M.record_biggest_run_wins(
        summary, deliveries_clean, team="No Such Team"
    )
    assert empty.empty and empty.columns.tolist() == M.RECORD_BIG_RUN_WIN_COLUMNS
    assert M.record_biggest_run_wins(
        summary, deliveries_clean, venue="Wankhede Stadium", season=2009
    ).empty

    wkts = M.record_biggest_wicket_wins(summary, deliveries_clean, n=5)
    assert wkts.columns.tolist() == M.RECORD_BIG_WKT_WIN_COLUMNS
    assert wkts["match_id"].tolist() == [1082626, 1136608, 1426295, 829757, 419115]
    assert wkts["winner"].tolist() == [
        "Punjab Kings",
        "Royal Challengers Bengaluru",
        "Sunrisers Hyderabad",
        "Royal Challengers Bengaluru",
        "Royal Challengers Bengaluru",
    ]
    assert wkts["opponent"].tolist() == [
        "Delhi Capitals",
        "Punjab Kings",
        "Lucknow Super Giants",
        "Delhi Capitals",
        "Rajasthan Royals",
    ]
    assert wkts["season"].tolist() == [2017, 2018, 2024, 2015, 2010]
    assert wkts["wickets_left"].tolist() == [10, 10, 10, 10, 10]
    assert wkts["balls_left"].tolist() == [73, 71, 62, 57, 56]
    assert wkts["balls_faced"].tolist() == [47, 49, 58, 63, 64]
    assert wkts["wickets_lost"].eq(0).all()
    assert (wkts["balls_faced"] + wkts["balls_left"] == 120).all()
    assert (wkts["wickets_lost"] + wkts["wickets_left"] == 10).all()

    rcb = M.record_biggest_wicket_wins(
        summary, deliveries_clean, n=3, team="Royal Challengers Bengaluru"
    )
    assert rcb["match_id"].tolist() == [1136608, 829757, 419115]
    assert rcb["winner"].eq("Royal Challengers Bengaluru").all()
    season_2024_w = M.record_biggest_wicket_wins(
        summary, deliveries_clean, n=3, season=2024
    )
    assert season_2024_w["match_id"].tolist() == [1426295, 1426283, 1426276]
    assert season_2024_w["wickets_left"].tolist() == [10, 9, 9]
    assert season_2024_w["winner"].tolist() == [
        "Sunrisers Hyderabad",
        "Royal Challengers Bengaluru",
        "Rajasthan Royals",
    ]

    # D/L chases are excluded (match 392183: 10 wickets left in 91 balls,
    # but D/L with a 6-over target).
    all_wkts = M.record_biggest_wicket_wins(summary, deliveries_clean, n=2000)
    assert 392183 not in set(all_wkts["match_id"])
    wmeta = summary.set_index("match_id").loc[all_wkts["match_id"]]
    assert wmeta["method"].isna().all()
    assert wmeta["target_overs"].eq(20.0).all()
    assert wmeta["result"].eq("wickets").all()
    assert wmeta["winner"].ne(wmeta["first_batting_team"]).all()

    empty_w = M.record_biggest_wicket_wins(
        summary, deliveries_clean, team="No Such Team"
    )
    assert empty_w.empty and empty_w.columns.tolist() == M.RECORD_BIG_WKT_WIN_COLUMNS


def test_orange_and_purple_cap_by_season(summary, deliveries_clean):
    orange = M.orange_cap_by_season(deliveries_clean, summary)
    assert orange.columns.tolist() == M.ORANGE_CAP_COLUMNS
    assert orange["season"].tolist() == list(range(2008, 2025))
    expected_orange = {
        2008: ("SE Marsh", "Punjab Kings", 616),
        2009: ("ML Hayden", "Chennai Super Kings", 572),
        2010: ("SR Tendulkar", "Mumbai Indians", 618),
        2011: ("CH Gayle", "Royal Challengers Bengaluru", 608),
        2012: ("CH Gayle", "Royal Challengers Bengaluru", 733),
        2013: ("MEK Hussey", "Chennai Super Kings", 733),
        2014: ("RV Uthappa", "Kolkata Knight Riders", 660),
        2015: ("DA Warner", "Sunrisers Hyderabad", 562),
        2016: ("V Kohli", "Royal Challengers Bengaluru", 973),
        2017: ("DA Warner", "Sunrisers Hyderabad", 641),
        2018: ("KS Williamson", "Sunrisers Hyderabad", 735),
        2019: ("DA Warner", "Sunrisers Hyderabad", 692),
        2020: ("KL Rahul", "Punjab Kings", 670),
        2021: ("RD Gaikwad", "Chennai Super Kings", 635),
        2022: ("JC Buttler", "Rajasthan Royals", 863),
        2023: ("Shubman Gill", "Gujarat Titans", 890),
        2024: ("V Kohli", "Royal Challengers Bengaluru", 741),
    }
    for row in orange.itertuples(index=False):
        player, team, runs = expected_orange[int(row.season)]
        assert (row.player, row.team, int(row.runs)) == (player, team, runs)
        assert int(row.innings) > 0 and int(row.balls_faced) > 0
        assert row.strike_rate == pytest.approx(row.runs / row.balls_faced * 100)

    vk = M.orange_cap_by_season(deliveries_clean, summary, season=2024)
    assert len(vk) == 1
    row = vk.iloc[0]
    assert (row["player"], row["team"], int(row["runs"])) == (
        "V Kohli",
        "Royal Challengers Bengaluru",
        741,
    )
    assert int(row["innings"]) == 15 and int(row["balls_faced"]) == 479
    assert row["strike_rate"] == pytest.approx(741 / 479 * 100)
    empty_o = M.orange_cap_by_season(deliveries_clean, summary, season=2007)
    assert empty_o.empty and empty_o.columns.tolist() == M.ORANGE_CAP_COLUMNS

    purple = M.purple_cap_by_season(deliveries_clean, summary)
    assert purple.columns.tolist() == M.PURPLE_CAP_COLUMNS
    assert purple["season"].tolist() == list(range(2008, 2025))
    expected_purple = {
        2008: ("Sohail Tanvir", "Rajasthan Royals", 22),
        2009: ("RP Singh", "Deccan Chargers", 23),
        2010: ("PP Ojha", "Deccan Chargers", 21),
        2011: ("SL Malinga", "Mumbai Indians", 28),
        2012: ("M Morkel", "Delhi Capitals", 25),
        2013: ("DJ Bravo", "Chennai Super Kings", 32),
        2014: ("MM Sharma", "Chennai Super Kings", 23),
        2015: ("DJ Bravo", "Chennai Super Kings", 26),
        2016: ("B Kumar", "Sunrisers Hyderabad", 23),
        2017: ("B Kumar", "Sunrisers Hyderabad", 26),
        2018: ("AJ Tye", "Punjab Kings", 24),
        2019: ("Imran Tahir", "Chennai Super Kings", 26),
        2020: ("K Rabada", "Delhi Capitals", 30),
        2021: ("HV Patel", "Royal Challengers Bengaluru", 32),
        2022: ("YS Chahal", "Rajasthan Royals", 27),
        2023: ("Mohammed Shami", "Gujarat Titans", 28),
        2024: ("HV Patel", "Punjab Kings", 24),
    }
    for row in purple.itertuples(index=False):
        player, team, wickets = expected_purple[int(row.season)]
        assert (row.player, row.team, int(row.wickets)) == (player, team, wickets)
        assert int(row.innings) > 0 and int(row.balls_bowled) > 0
        assert row.economy == pytest.approx(row.runs_conceded / (row.balls_bowled / 6))

    hp = M.purple_cap_by_season(deliveries_clean, summary, season=2024)
    assert len(hp) == 1
    row = hp.iloc[0]
    assert (row["player"], row["team"], int(row["wickets"])) == (
        "HV Patel",
        "Punjab Kings",
        24,
    )
    assert int(row["innings"]) == 14 and int(row["balls_bowled"]) == 294
    assert int(row["runs_conceded"]) == 477
    assert row["economy"] == pytest.approx(477 / (294 / 6))
    empty_p = M.purple_cap_by_season(deliveries_clean, summary, season=2007)
    assert empty_p.empty and empty_p.columns.tolist() == M.PURPLE_CAP_COLUMNS

    caps = M.cap_winners_by_season(deliveries_clean, summary)
    assert caps.columns.tolist() == M.CAP_WINNERS_COLUMNS
    assert caps["season"].tolist() == list(range(2008, 2025))
    assert caps["orange_player"].tolist() == orange["player"].tolist()
    assert caps["orange_team"].tolist() == orange["team"].tolist()
    assert caps["orange_runs"].tolist() == orange["runs"].tolist()
    assert caps["purple_player"].tolist() == purple["player"].tolist()
    assert caps["purple_team"].tolist() == purple["team"].tolist()
    assert caps["purple_wickets"].tolist() == purple["wickets"].tolist()
    caps_2024 = M.cap_winners_by_season(deliveries_clean, summary, season=2024)
    assert len(caps_2024) == 1
    last = caps_2024.iloc[0]
    assert (last["season"], last["orange_player"], last["purple_player"]) == (
        2024,
        "V Kohli",
        "HV Patel",
    )
    assert last["orange_strike_rate"] == pytest.approx(741 / 479 * 100)
    assert last["purple_economy"] == pytest.approx(477 / (294 / 6))
    empty_caps = M.cap_winners_by_season(deliveries_clean, summary, season=2007)
    assert empty_caps.empty and empty_caps.columns.tolist() == M.CAP_WINNERS_COLUMNS
