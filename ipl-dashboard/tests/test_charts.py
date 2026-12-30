"""Tests for the Step B Plotly chart builders.

Run from ``ipl-dashboard/``:
    ..\\.venv\\Scripts\\python.exe -m pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src import charts as C  # noqa: E402
from src import metrics as M  # noqa: E402
from src.data_prep import load_dashboard_data  # noqa: E402


@pytest.fixture(scope="session")
def dashboard_data():
    return load_dashboard_data()


def test_team_season_chart(dashboard_data):
    matches, _ = dashboard_data
    fig, data = C.team_season_chart(matches, "Mumbai Indians", height=262)
    assert fig is not None
    assert len(data) == 17
    assert [trace.type for trace in fig.data] == ["bar", "scatter"]
    assert list(fig.data[0].y) == data["wins"].tolist()
    assert list(fig.data[1].y) == pytest.approx(data["win_pct"].round(2).tolist())
    assert list(fig.data[0].x) == data["season"].astype(str).tolist()
    assert fig.layout.height == 262
    assert fig.layout.yaxis.range[0] == 0
    assert tuple(fig.layout.yaxis2.range) == (0, 100)
    assert fig.layout.showlegend is True

    single_fig, single = C.team_season_chart(matches, "Mumbai Indians", season=2024)
    assert single_fig is not None
    assert len(single) == 1
    assert list(single_fig.data[0].y) == [4]
    assert tuple(single_fig.layout.xaxis.range) == (-0.65, 0.65)

    empty_fig, empty = C.team_season_chart(matches, "Gujarat Titans", season=2008)
    assert empty_fig is None
    assert empty.empty


def test_team_phase_chart(dashboard_data):
    matches, deliveries = dashboard_data
    phase = M.team_phase_performance(deliveries, matches, "Mumbai Indians")
    fig = C.team_phase_chart(phase, height=146)
    assert fig is not None
    assert [trace.name for trace in fig.data] == ["Runs Scored", "Runs Conceded"]
    assert list(fig.data[0].x) == ["Powerplay", "Middle", "Death"]
    assert list(fig.data[0].y) == [12182, 18062, 11889]
    assert list(fig.data[1].y) == [11785, 18500, 10966]
    assert fig.layout.height == 146
    assert fig.layout.barmode == "group"

    empty = M.team_phase_performance(deliveries, matches, "Gujarat Titans", season=2008)
    assert C.team_phase_chart(empty) is None


def test_player_season_chart(dashboard_data):
    matches, deliveries = dashboard_data
    trend = M.player_season_trend(deliveries, matches, "V Kohli")
    fig = C.player_season_chart(trend, height=262)
    assert fig is not None
    assert [trace.type for trace in fig.data] == ["bar", "scatter"]
    assert [trace.name for trace in fig.data] == ["Runs", "Wickets"]
    assert list(fig.data[0].x) == [str(s) for s in trend["season"]]
    assert list(fig.data[0].y) == trend["runs"].tolist()
    assert list(fig.data[1].y) == trend["wickets"].tolist()
    assert fig.data[0].yaxis == "y"
    assert fig.data[1].yaxis == "y2"
    assert fig.layout.height == 262
    assert fig.layout.showlegend is True
    assert fig.layout.yaxis.title.text == "Runs"
    assert fig.layout.yaxis2.title.text == "Wickets"
    assert fig.layout.yaxis.range[0] == 0
    assert fig.layout.yaxis2.range[0] == 0
    assert fig.layout.yaxis2.range[1] > max(trend["wickets"])
    assert tuple(fig.layout.xaxis.categoryarray) == tuple(
        str(s) for s in trend["season"]
    )
    assert "Matches" in fig.data[0].hovertemplate
    assert "Wickets" in fig.data[1].hovertemplate

    # Opponent filter: no wickets -> sensible default wicket axis.
    mi_trend = M.player_season_trend(
        deliveries, matches, "V Kohli", opponent="Mumbai Indians"
    )
    mi_fig = C.player_season_chart(mi_trend, height=262)
    assert mi_fig is not None
    assert sum(mi_fig.data[0].y) == 855
    assert list(mi_fig.data[1].y) == [0] * 17
    assert tuple(mi_fig.layout.yaxis2.range) == (0, 2)

    # Single-season, bowler-only player (A Nel: 0 runs, 1 wicket in 2008-09).
    nel_trend = M.player_season_trend(deliveries, matches, "A Nel")
    nel_fig = C.player_season_chart(nel_trend)
    assert nel_fig is not None
    assert list(nel_fig.data[0].y) == [0]
    assert list(nel_fig.data[1].y) == [1]
    assert tuple(nel_fig.layout.xaxis.range) == (-0.65, 0.65)
    assert nel_fig.layout.height == 262

    empty = M.player_season_trend(
        deliveries, matches, "V Kohli", opponent="Royal Challengers Bengaluru"
    )
    assert empty.empty
    assert C.player_season_chart(empty) is None
