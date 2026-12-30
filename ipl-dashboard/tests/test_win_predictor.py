"""Tests for the live-chase Win Predictor page and its input boundary.

Run from ``ipl-dashboard/``:
    ..\\.venv\\Scripts\\python.exe -m pytest tests/test_win_predictor.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src import win_models as W  # noqa: E402
from src import win_predictor as P  # noqa: E402
from views import win_predictor as V  # noqa: E402


class _ExplodingEstimator:
    """Any attempt to use the estimator fails the finished-state tests."""

    def __getattr__(self, name: str):
        raise AssertionError(f"estimator was touched via {name!r}")


@pytest.fixture(scope="session")
def chase_model():
    return joblib.load(W.MODELS_DIR / "chase_model.joblib")


@pytest.fixture(scope="session")
def report():
    return P.load_model_report()


@pytest.fixture(scope="session")
def matches():
    matches_frame, _ = W.load_cleaned_data()
    return matches_frame


# ---------------------------------------------------------------------------
# Input parsing and validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.0", (0, 0)),
        ("0.5", (0, 5)),
        ("7", (7, 0)),
        ("14.2", (14, 2)),
        (" 18.4 ", (18, 4)),
        ("20.0", (20, 0)),
    ],
)
def test_parse_overs_balls_accepts_valid_cricket_notation(raw, expected):
    assert P.parse_overs_balls(raw) == expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("", "Enter overs.balls"),
        ("abc", "Use overs.balls format"),
        ("-1.2", "Use overs.balls format"),
        ("14.55", "Use one digit after the dot"),
        ("0.6", "Balls must be between 0 and 5"),
        ("14.9", "Balls must be between 0 and 5"),
        ("20.1", "cannot exceed 20.0"),
        ("21.0", "cannot exceed 20.0"),
    ],
)
def test_parse_overs_balls_rejects_impossible_inputs(raw, message):
    with pytest.raises(ValueError, match=message):
        P.parse_overs_balls(raw)


def test_build_chase_state_derives_live_quantities():
    state = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        120,
        "14.2",
        4,
    )
    assert state.is_valid
    assert state.is_live
    assert not state.is_finished
    assert state.errors == ()
    assert (state.overs, state.balls) == (14, 2)
    assert state.legal_balls == 86
    assert state.runs_needed == 61
    assert state.balls_left == 34
    assert state.wickets_left == 6
    assert state.current_run_rate == pytest.approx(120 * 6 / 86)
    assert state.required_run_rate == pytest.approx(61 * 6 / 34)
    assert state.overs_balls_display == "14.2"
    assert state.status == "live"

    start = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        0,
        "0.0",
        0,
    )
    assert start.current_run_rate == 0.0
    assert start.required_run_rate == pytest.approx(181 * 6 / 120)
    assert start.balls_left == 120


def test_build_chase_state_rejects_all_impossible_inputs_together():
    state = P.build_chase_state(
        "Mumbai Indians",
        "Mumbai Indians",
        "Wankhede Stadium",
        0,
        -3,
        "14.6",
        11,
    )
    assert not state.is_valid
    assert not state.is_live
    assert state.status == "invalid"
    assert state.errors
    joined = " ".join(state.errors)
    assert "must be different" in joined
    assert "Target must be at least 1" in joined
    assert "Current score cannot be negative" in joined
    assert "Balls must be between 0 and 5" in joined
    assert "Wickets lost must be between 0 and 10" in joined

    too_many_overs = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        120,
        "20.1",
        4,
    )
    assert not too_many_overs.is_valid
    assert any("cannot exceed 20.0" in error for error in too_many_overs.errors)

    score_above_target = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        160,
        161,
        "15.0",
        4,
    )
    assert not score_above_target.is_valid
    assert any(
        "greater than the target" in error
        for error in score_above_target.errors
    )

    unknown = P.build_chase_state(
        "Not a Team",
        "Chennai Super Kings",
        "Not a Venue",
        181,
        120,
        "14.2",
        4,
        allowed_teams=["Mumbai Indians", "Chennai Super Kings"],
        allowed_venues=["Wankhede Stadium"],
    )
    joined_unknown = " ".join(unknown.errors)
    assert "Chasing team is not a known IPL team" in joined_unknown
    assert "Venue is not a known IPL venue" in joined_unknown


# ---------------------------------------------------------------------------
# Finished states must not call the model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    (
        "target",
        "score",
        "overs_balls",
        "wickets",
        "expected_status",
        "expected_chasing_prob",
        "winner_role",
    ),
    [
        (181, 181, "18.2", 5, "target_reached", 1.0, "chasing"),
        (181, 150, "16.4", 10, "all_out", 0.0, "defending"),
        (181, 170, "20.0", 6, "no_balls", 0.0, "defending"),
    ],
)
def test_finished_states_resolve_without_touching_estimator(
    target,
    score,
    overs_balls,
    wickets,
    expected_status,
    expected_chasing_prob,
    winner_role,
):
    state = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        target,
        score,
        overs_balls,
        wickets,
    )
    assert state.is_valid
    assert state.is_finished
    assert state.status == expected_status

    prediction = P.predict_chase(_ExplodingEstimator(), state)
    assert not prediction.used_model
    assert prediction.chasing_probability == expected_chasing_prob
    assert prediction.defending_probability == 1.0 - expected_chasing_prob
    expected_winner = (
        state.chasing_team if winner_role == "chasing" else state.defending_team
    )
    assert prediction.winner == expected_winner
    assert P.predict_chase(None, state) == prediction

    if expected_status == "target_reached":
        assert state.runs_needed == 0
        assert state.required_run_rate == 0.0
        assert state.balls_left > 0
    elif expected_status == "no_balls":
        assert state.balls_left == 0
        assert state.required_run_rate is None
        assert V._fmt_required_rate(state.required_run_rate) == "&mdash;"
    else:
        assert state.wickets_left == 0
        assert state.runs_needed > 0
        assert state.required_run_rate is not None


def test_view_resolver_never_loads_model_for_finished_or_invalid_states(
    monkeypatch,
):
    def _fail_loader():
        raise AssertionError("model loader must not be called")

    monkeypatch.setattr(V, "_load_chase_model", _fail_loader)

    finished = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        181,
        "18.2",
        5,
    )
    result = V._resolve_prediction(finished)
    assert result is not None
    assert not result.used_model
    assert result.chasing_probability == 1.0

    invalid = P.build_chase_state(
        "Mumbai Indians",
        "Mumbai Indians",
        "Wankhede Stadium",
        181,
        120,
        "14.2",
        4,
    )
    assert V._resolve_prediction(invalid) is None
    with pytest.raises(ValueError):
        P.predict_chase(_ExplodingEstimator(), invalid)


# ---------------------------------------------------------------------------
# Live model call and feature contract
# ---------------------------------------------------------------------------
def test_live_prediction_uses_saved_model_and_probabilities_complement(
    chase_model,
):
    state = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        120,
        "14.2",
        4,
    )
    prediction = P.predict_chase(chase_model, state)
    assert prediction.used_model
    assert prediction.winner is None
    assert 0.0 < prediction.chasing_probability < 1.0
    assert prediction.chasing_probability + prediction.defending_probability == 1.0

    expected = W.predict_chase_proba(chase_model, state.feature_frame())[0]
    assert prediction.chasing_probability == pytest.approx(
        min(max(float(expected), 1e-6), 1.0 - 1e-6)
    )

    features = state.feature_frame()
    assert list(features.columns) == W.CHASE_FEATURES
    row = features.iloc[0]
    assert row["runs_needed"] == 61
    assert row["balls_left"] == 34
    assert row["wickets_left"] == 6
    assert row["venue"] == "Wankhede Stadium"
    assert row["batting_team"] == "Mumbai Indians"
    assert row["bowling_team"] == "Chennai Super Kings"


def test_predictor_dropdown_options_come_from_model_era_data(matches):
    teams, venues = V._training_options(matches)
    assert len(teams) == 15
    assert teams[0] == "Mumbai Indians"
    assert "Chennai Super Kings" in teams
    assert "Deccan Chargers" in teams
    assert "Wankhede Stadium" in venues
    assert len(venues) == 35
    assert (
        "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur"
        not in venues
    )


# ---------------------------------------------------------------------------
# Report / UI copy contract
# ---------------------------------------------------------------------------
def test_report_contains_2024_accuracy_and_overs_phase_metrics(report):
    chase = report["chase"]
    assert chase["test"]["n"] == 8209
    assert chase["test"]["accuracy"] == pytest.approx(0.7952247533, abs=1e-9)

    phases = chase["accuracy_by_overs_test"]
    assert list(phases) == ["overs_1_6", "overs_7_15", "overs_16_20"]
    expected = {
        "overs_1_6": ("Overs 1-6", 2669, 0.7085050581),
        "overs_7_15": ("Overs 7-15", 3868, 0.8226473630),
        "overs_16_20": ("Overs 16-20", 1672, 0.8702153110),
    }
    for key, (label, count, accuracy) in expected.items():
        assert phases[key]["label"] == label
        assert phases[key]["n"] == count
        assert phases[key]["accuracy"] == pytest.approx(accuracy, abs=1e-9)
    assert sum(item["n"] for item in phases.values()) == chase["test"]["n"]


def test_predictor_sidebar_icon_is_registered():
    from src.icons import _ICON_PATHS, svg_icon

    assert "predictor" in _ICON_PATHS
    svg = svg_icon("predictor")
    assert svg.startswith("<svg") and "18.4" in svg


def test_page_html_shows_accuracy_phase_copy_and_about_note(
    report, chase_model
):
    hero = V._hero_html(report)
    assert "Win Predictor" in hero
    assert "79.5%" in hero
    assert "2024 Test Accuracy" in hero
    assert "Averaged over all balls of the chase" in hero
    assert "8,209 live deliveries" in hero
    assert "71 chases" in hero

    phase = V._phase_html(report)
    assert "Overs 1&ndash;6" in phase
    assert "Overs 7&ndash;15" in phase
    assert "Overs 16&ndash;20" in phase
    assert "70.9%" in phase
    assert "82.3%" in phase
    assert "87.0%" in phase
    assert "2,669 balls" in phase
    assert "3,868 balls" in phase
    assert "1,672 balls" in phase

    about = V._about_html(report)
    assert "Pre-match note" in about
    assert "no better than a coin flip" in about
    assert "50.7%" in about
    assert "Live chase model only" in about

    state = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        120,
        "14.2",
        4,
    )
    prediction = P.predict_chase(chase_model, state)
    result = V._result_html(state, prediction)
    assert "Mumbai Indians" in result
    assert "Chennai Super Kings" in result
    assert V._pct(prediction.chasing_probability) in result
    assert V._pct(prediction.defending_probability) in result
    assert "Runs needed" in result and ">61</strong>" in result
    assert "Balls left" in result and ">34</strong>" in result
    assert "Required run rate" in result and ">10.76</strong>" in result


def test_page_html_for_finished_and_invalid_states():
    finished = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        181,
        "18.2",
        5,
    )
    finished_prediction = P.predict_chase(None, finished)
    finished_html = V._result_html(finished, finished_prediction)
    assert "reached the target" in finished_html
    assert "100.0%" in finished_html
    assert "0.0%" in finished_html
    assert ">0</strong>" in finished_html
    assert ">0.00</strong>" in finished_html

    no_balls = P.build_chase_state(
        "Mumbai Indians",
        "Chennai Super Kings",
        "Wankhede Stadium",
        181,
        170,
        "20.0",
        6,
    )
    no_balls_html = V._result_html(
        no_balls, P.predict_chase(None, no_balls)
    )
    assert "No balls remaining" in no_balls_html
    assert "&mdash;" in no_balls_html
    assert ">11</strong>" in no_balls_html
    assert ">0</strong>" in no_balls_html

    invalid = P.build_chase_state(
        "Mumbai Indians",
        "Mumbai Indians",
        "Wankhede Stadium",
        181,
        120,
        "14.2",
        4,
    )
    invalid_html = V._result_html(invalid, None)
    assert "Cannot predict this match state" in invalid_html
    assert "Chasing team and defending team must be different." in invalid_html


# ---------------------------------------------------------------------------
# Sanity check: probability falls with wickets or a higher target
# ---------------------------------------------------------------------------
def test_saved_chase_model_probability_falls_with_wickets_and_higher_target(
    chase_model,
):
    team_pairs = [
        ("Mumbai Indians", "Chennai Super Kings"),
        ("Royal Challengers Bengaluru", "Kolkata Knight Riders"),
        ("Gujarat Titans", "Rajasthan Royals"),
        ("Delhi Capitals", "Punjab Kings"),
    ]
    venues = [
        "Wankhede Stadium",
        "M Chinnaswamy Stadium",
        "Eden Gardens",
    ]
    over_marks = [
        (1, 0),   # 6 legal balls bowled, 114 left
        (5, 0),   # 30 bowled, 90 left
        (10, 0),  # 60 bowled, 60 left
        (15, 0),  # 90 bowled, 30 left
        (18, 0),  # 108 bowled, 12 left
    ]

    base_rows: list[dict[str, object]] = []
    for chasing, defending in team_pairs:
        for venue in venues:
            for overs, balls in over_marks:
                legal = overs * 6 + balls
                balls_left = 120 - legal
                score = int(min(legal * 1.35, 170))
                target = score + max(6, int(round(balls_left * 8.0 / 6.0)))
                base_rows.append(
                    {
                        "chasing": chasing,
                        "defending": defending,
                        "venue": venue,
                        "overs": overs,
                        "balls": balls,
                        "legal": legal,
                        "balls_left": balls_left,
                        "score": score,
                        "target": target,
                    }
                )

    def _features(base: dict[str, object], target: int, wickets_lost: int):
        legal = int(base["legal"])
        score = int(base["score"])
        balls_left = int(base["balls_left"])
        runs_needed = target - score
        return {
            "target": int(target),
            "runs_needed": runs_needed,
            "balls_left": balls_left,
            "wickets_left": 10 - wickets_lost,
            "current_run_rate": score * 6.0 / legal if legal else 0.0,
            "required_run_rate": runs_needed * 6.0 / balls_left,
            "venue": base["venue"],
            "batting_team": base["chasing"],
            "bowling_team": base["defending"],
        }

    # Wickets fall 0 -> 9 while everything else is held fixed.
    wicket_rows: list[dict[str, object]] = []
    wicket_groups: list[tuple[int, int]] = []
    for base in base_rows:
        start = len(wicket_rows)
        for wickets_lost in range(10):
            wicket_rows.append(
                _features(base, int(base["target"]), wickets_lost)
            )
        wicket_groups.append((start, len(wicket_rows)))
    wicket_probs = W.predict_chase_proba(
        chase_model, pd.DataFrame(wicket_rows, columns=W.CHASE_FEATURES)
    )

    wicket_transitions = 0
    wicket_violations: list[str] = []
    for base, (start, end) in zip(base_rows, wicket_groups):
        group = wicket_probs[start:end]
        for index in range(len(group) - 1):
            wicket_transitions += 1
            if group[index + 1] > group[index] + 1e-12:
                wicket_violations.append(
                    f"{base['chasing']} vs {base['defending']} at {base['venue']} "
                    f"{base['overs']}.{base['balls']}: wickets "
                    f"{index}->{index + 1} raised p from {group[index]:.6f} "
                    f"to {group[index + 1]:.6f}"
                )

    # Target rises by 1 run at a time while score, overs and wickets are fixed.
    target_rows: list[dict[str, object]] = []
    target_groups: list[tuple[int, int]] = []
    for base in base_rows:
        start = len(target_rows)
        for extra in range(1, 13):
            target_rows.append(
                _features(base, int(base["target"]) + extra, 3)
            )
        target_groups.append((start, len(target_rows)))
    target_probs = W.predict_chase_proba(
        chase_model, pd.DataFrame(target_rows, columns=W.CHASE_FEATURES)
    )

    target_transitions = 0
    target_violations: list[str] = []
    for base, (start, end) in zip(base_rows, target_groups):
        group = target_probs[start:end]
        for index in range(len(group) - 1):
            target_transitions += 1
            if group[index + 1] > group[index] + 1e-12:
                target_violations.append(
                    f"{base['chasing']} vs {base['defending']} at {base['venue']} "
                    f"{base['overs']}.{base['balls']}: target "
                    f"{int(base['target']) + index + 1}->"
                    f"{int(base['target']) + index + 2} raised p from "
                    f"{group[index]:.6f} to {group[index + 1]:.6f}"
                )

    assert wicket_transitions == len(base_rows) * 9
    assert target_transitions == len(base_rows) * 11
    assert not wicket_violations, "\n".join(wicket_violations[:5])
    assert not target_violations, "\n".join(target_violations[:5])
