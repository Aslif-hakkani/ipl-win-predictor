"""Tests for the Team Analysis additions: team spans and Team Snapshot."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src import metrics as M  # noqa: E402
from src.data_prep import load_dashboard_data  # noqa: E402
from views import team as T  # noqa: E402


@pytest.fixture(scope="session")
def dashboard_data():
    return load_dashboard_data()


# ---------------------------------------------------------------------------
# Metrics: team_seasons / team_snapshot
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("team", "expected_first", "expected_last"),
    [
        ("Chennai Super Kings", 2008, 2024),
        ("Delhi Capitals", 2008, 2024),
        ("Gujarat Titans", 2022, 2024),
        ("Kolkata Knight Riders", 2008, 2024),
        ("Lucknow Super Giants", 2022, 2024),
        ("Mumbai Indians", 2008, 2024),
        ("Punjab Kings", 2008, 2024),
        ("Rajasthan Royals", 2008, 2024),
        ("Royal Challengers Bengaluru", 2008, 2024),
        ("Sunrisers Hyderabad", 2013, 2024),
        ("Deccan Chargers", 2008, 2012),
    ],
)
def test_team_seasons_use_each_teams_own_history(
    dashboard_data, team, expected_first, expected_last
):
    matches, _ = dashboard_data
    seasons = M.team_seasons(matches, team)
    assert seasons
    assert seasons[0] == expected_first
    assert seasons[-1] == expected_last
    assert seasons == sorted(seasons)
    assert len(seasons) == len(set(seasons))


def test_team_seasons_unknown_team_is_empty(dashboard_data):
    matches, _ = dashboard_data
    assert M.team_seasons(matches, "No Such Team") == []


@pytest.mark.parametrize(
    (
        "team",
        "best_season",
        "best_pct",
        "titles",
        "scorer",
        "runs",
        "bowler",
        "wickets",
        "recent",
    ),
    [
        (
            "Royal Challengers Bengaluru",
            2011,
            62.5,
            [],
            "V Kohli",
            8004,
            "YS Chahal",
            139,
            ["L", "W", "W", "W", "W"],
        ),
        (
            "Sunrisers Hyderabad",
            2016,
            64.70588235294117,
            [2016],
            "DA Warner",
            4014,
            "B Kumar",
            157,
            ["L", "W", "L", "W", "W"],
        ),
        (
            "Gujarat Titans",
            2022,
            75.0,
            [2022],
            "Shubman Gill",
            1799,
            "Rashid Khan",
            56,
            ["W", "L", "L", "L", "W"],
        ),
        (
            "Deccan Chargers",
            2009,
            56.25,
            [2009],
            "AC Gilchrist",
            1220,
            "PP Ojha",
            60,
            ["W", "W", "L", "L", "L"],
        ),
    ],
)
def test_team_snapshot_all_seasons(
    dashboard_data,
    team,
    best_season,
    best_pct,
    titles,
    scorer,
    runs,
    bowler,
    wickets,
    recent,
):
    matches, deliveries = dashboard_data
    snap = M.team_snapshot(matches, deliveries, team)

    assert snap["team"] == team
    assert snap["season"] is None
    assert snap["best_season"] == {
        "season": best_season,
        "played": snap["best_season"]["played"],
        "wins": snap["best_season"]["wins"],
        "win_pct": pytest.approx(best_pct),
    }
    assert snap["titles"] == titles
    assert snap["top_run_scorer"] == {"player": scorer, "runs": runs}
    assert snap["top_wicket_taker"] == {"player": bowler, "wickets": wickets}
    assert snap["recent"]["outcome"].tolist() == recent
    assert len(snap["recent"]) <= 5


def test_team_snapshot_covers_every_team(dashboard_data):
    matches, deliveries = dashboard_data
    teams = M.filter_options(matches)["teams"]
    assert len(teams) >= 11

    for team in teams:
        snap = M.team_snapshot(matches, deliveries, team)
        seasons = M.team_seasons(matches, team)
        assert snap["team"] == team
        assert not snap["recent"].empty
        assert len(snap["recent"]) <= 5
        assert snap["best_season"] is not None
        assert snap["best_season"]["season"] in seasons
        assert snap["titles"] == sorted(snap["titles"])
        assert set(snap["titles"]).issubset(seasons)
        assert snap["top_run_scorer"] is not None
        assert snap["top_run_scorer"]["runs"] > 0
        assert snap["top_wicket_taker"] is not None
        assert snap["top_wicket_taker"]["wickets"] > 0


def test_team_snapshot_leaders_are_scoped_to_selected_team(dashboard_data):
    matches, deliveries = dashboard_data
    rcb = M.team_snapshot(matches, deliveries, "Royal Challengers Bengaluru")
    mi = M.team_snapshot(matches, deliveries, "Mumbai Indians")

    assert rcb["top_run_scorer"]["player"] == "V Kohli"
    assert mi["top_run_scorer"]["player"] == "RG Sharma"
    assert rcb["top_run_scorer"]["player"] != mi["top_run_scorer"]["player"]


def test_team_snapshot_follows_season_filter(dashboard_data):
    matches, deliveries = dashboard_data

    srh_2016 = M.team_snapshot(
        matches, deliveries, "Sunrisers Hyderabad", season=2016
    )
    assert srh_2016["season"] == 2016
    assert srh_2016["best_season"]["season"] == 2016
    assert srh_2016["best_season"]["win_pct"] == pytest.approx(64.70588235294117)
    assert srh_2016["titles"] == [2016]
    assert srh_2016["top_run_scorer"] == {"player": "DA Warner", "runs": 848}
    assert srh_2016["top_wicket_taker"] == {"player": "B Kumar", "wickets": 23}
    assert srh_2016["recent"]["outcome"].tolist() == ["W", "W", "W", "L", "L"]

    srh_2024 = M.team_snapshot(
        matches, deliveries, "Sunrisers Hyderabad", season=2024
    )
    assert srh_2024["titles"] == []
    assert srh_2024["best_season"]["season"] == 2024
    assert srh_2024["top_run_scorer"]["runs"] == 567
    assert srh_2024["top_wicket_taker"]["wickets"] == 19

    rcb_2024 = M.team_snapshot(
        matches, deliveries, "Royal Challengers Bengaluru", season=2024
    )
    assert rcb_2024["titles"] == []
    assert rcb_2024["best_season"]["win_pct"] == pytest.approx(46.666666666666664)
    assert rcb_2024["top_run_scorer"] == {"player": "V Kohli", "runs": 741}
    assert rcb_2024["top_wicket_taker"] == {"player": "Yash Dayal", "wickets": 15}

    gt_2022 = M.team_snapshot(
        matches, deliveries, "Gujarat Titans", season=2022
    )
    assert gt_2022["best_season"]["season"] == 2022
    assert gt_2022["titles"] == [2022]
    assert gt_2022["top_run_scorer"] == {"player": "HH Pandya", "runs": 487}
    assert gt_2022["top_wicket_taker"] == {
        "player": "Mohammed Shami",
        "wickets": 20,
    }

    deccan_2009 = M.team_snapshot(
        matches, deliveries, "Deccan Chargers", season=2009
    )
    assert deccan_2009["best_season"]["season"] == 2009
    assert deccan_2009["titles"] == [2009]
    assert deccan_2009["top_run_scorer"] == {"player": "AC Gilchrist", "runs": 495}
    assert deccan_2009["top_wicket_taker"] == {"player": "RP Singh", "wickets": 23}


def test_team_snapshot_empty_season_has_no_data(dashboard_data):
    matches, deliveries = dashboard_data
    snap = M.team_snapshot(matches, deliveries, "Gujarat Titans", season=2008)

    assert snap["season"] == 2008
    assert snap["recent"].empty
    assert snap["best_season"] is None
    assert snap["titles"] == []
    assert snap["top_run_scorer"] is None
    assert snap["top_wicket_taker"] is None


# ---------------------------------------------------------------------------
# Views: hero season span and Team Snapshot HTML
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("team", "span", "has_banner"),
    [
        ("Royal Challengers Bengaluru", "2008 – 2024", True),
        ("Sunrisers Hyderabad", "2013 – 2024", True),
        ("Gujarat Titans", "2022 – 2024", True),
        ("Lucknow Super Giants", "2022 – 2024", True),
        ("Deccan Chargers", "2008 – 2012", False),
    ],
)
def test_team_hero_uses_team_specific_season_span(
    dashboard_data, team, span, has_banner
):
    matches, deliveries = dashboard_data
    overview = M.team_overview(matches, deliveries, team)
    seasons = M.team_seasons(matches, team)
    html = T._team_hero_html(
        team,
        None,
        overview,
        T._season_span_label(seasons),
    )

    assert f"All Seasons · {span}" in html
    assert f'data-team="{team}"' in html
    assert "matches ·" in html
    if has_banner:
        assert 'data-banner="true"' in html
        assert "team-hero-banner-img" in html
    else:
        assert 'data-banner="true"' not in html
        assert "team-hero-badge" in html
        assert "<h1>Deccan Chargers</h1>" in html


def test_season_span_label_formatting():
    assert T._season_span_label([2013, 2014, 2024]) == "2013 – 2024"
    assert T._season_span_label([2022, 2023, 2024]) == "2022 – 2024"
    assert T._season_span_label([]) == "No seasons"


def test_team_snapshot_html_shows_expected_values_and_chip_classes(dashboard_data):
    matches, deliveries = dashboard_data
    snap = M.team_snapshot(
        matches, deliveries, "Royal Challengers Bengaluru"
    )
    html = T._team_snapshot_html("Royal Challengers Bengaluru", None, snap)

    assert 'data-testid="team-snapshot"' in html
    assert 'data-team="Royal Challengers Bengaluru"' in html
    assert 'data-testid="snapshot-qual">All Seasons<' in html
    assert "No titles yet" in html
    assert "2011 · 62.5%" in html
    assert "Virat Kohli · 8,004" in html
    assert "Yuzvendra Chahal · 139" in html
    assert 'class="team-snap-result snap-l"' in html
    assert 'class="team-snap-result snap-w"' in html
    assert html.count('class="team-snap-result ') == 5

    season_snap = M.team_snapshot(
        matches, deliveries, "Sunrisers Hyderabad", season=2016
    )
    season_html = T._team_snapshot_html(
        "Sunrisers Hyderabad", 2016, season_snap
    )
    assert 'data-testid="snapshot-qual">2016<' in season_html
    assert 'data-testid="snapshot-titles" title="2016">2016<' in season_html
    assert "David Warner · 848" in season_html
    assert "Bhuvneshwar Kumar · 23" in season_html


def test_team_snapshot_html_empty_state_and_no_result_chip():
    empty = {
        "team": "Gujarat Titans",
        "season": 2008,
        "recent": pd.DataFrame(),
        "best_season": None,
        "titles": [],
        "top_run_scorer": None,
        "top_wicket_taker": None,
    }
    html = T._team_snapshot_html("Gujarat Titans", 2008, empty)

    assert 'data-team="Gujarat Titans"' in html
    assert 'data-testid="snapshot-qual">2008<' in html
    assert "No matches" in html
    assert "No titles yet" in html
    assert 'data-testid="snapshot-best-season" title="No completed season under these filters">—<' in html
    assert 'data-testid="snapshot-top-scorer" title="No batting data under these filters">—<' in html
    assert 'data-testid="snapshot-top-bowler" title="No bowling data under these filters">—<' in html
    assert "snap-row-optional" in html

    recent = pd.DataFrame(
        [
            {
                "outcome": "NR",
                "opponent": "Mumbai Indians",
                "summary": "No result",
                "date": pd.Timestamp("2024-04-01"),
            },
            {
                "outcome": "W",
                "opponent": "Chennai Super Kings",
                "summary": "Won by 5 wickets",
                "date": pd.Timestamp("2024-04-05"),
            },
        ]
    )
    snap = {
        "team": "Gujarat Titans",
        "season": None,
        "recent": recent,
        "best_season": None,
        "titles": [],
        "top_run_scorer": None,
        "top_wicket_taker": None,
    }
    html = T._team_snapshot_html("Gujarat Titans", None, snap)
    assert 'class="team-snap-result snap-nr"' in html
    assert 'class="team-snap-result snap-w"' in html
    assert 'data-outcome="NR"' in html
    assert "title=" in html
