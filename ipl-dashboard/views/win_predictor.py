"""Win Predictor page — live second-innings chase model only."""

from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from src import win_models as W
from src.assets import team_badge_html
from src.icons import svg_icon
from src.win_predictor import (
    STATUS_ALL_OUT,
    STATUS_TARGET_REACHED,
    ChasePrediction,
    ChaseState,
    build_chase_state,
    load_model_report,
    predict_chase,
)
from views.overview import DISPLAY_TEAM_ORDER, _card_head, _esc

DEFAULT_CHASING_TEAM = "Mumbai Indians"
DEFAULT_DEFENDING_TEAM = "Chennai Super Kings"
DEFAULT_VENUE = "Wankhede Stadium"
DEFAULT_TARGET = 181
DEFAULT_SCORE = 120
DEFAULT_OVERS_BALLS = "14.2"
DEFAULT_WICKETS = 4

PHASE_ORDER: tuple[str, ...] = (
    "overs_1_6",
    "overs_7_15",
    "overs_16_20",
)


# ---------------------------------------------------------------------------
# Cached artifacts
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_chase_model():
    return joblib.load(W.MODELS_DIR / "chase_model.joblib")


@st.cache_data(show_spinner=False)
def _load_report_cached() -> dict:
    return load_model_report()


# ---------------------------------------------------------------------------
# Option lists and formatting helpers
# ---------------------------------------------------------------------------
def _training_options(matches: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Teams and venues known to the final 2008-2023 model."""
    train = matches.loc[
        matches["season"].between(W.TRAIN_START_SEASON, W.VALIDATION_SEASON)
    ]
    teams = set(train["team1"].dropna()).union(set(train["team2"].dropna()))
    ordered_teams = [team for team in DISPLAY_TEAM_ORDER if team in teams]
    ordered_teams.extend(sorted(teams.difference(DISPLAY_TEAM_ORDER)))
    venues = sorted(str(v) for v in train["venue"].dropna().unique())
    return ordered_teams, venues


def _pct(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def _fmt_required_rate(value: float | None) -> str:
    return "&mdash;" if value is None else f"{float(value):.2f}"


def _report_summary(report: dict) -> dict:
    chase = report["chase"]
    test = chase["test"]
    phases = chase.get("accuracy_by_overs_test", {})
    return {
        "test_accuracy": float(test["accuracy"]),
        "test_n": int(test["n"]),
        "test_matches": int(chase["matches"]["test"]),
        "phases": phases,
    }


def _resolve_prediction(state: ChaseState) -> ChasePrediction | None:
    """Resolve valid states; only live states load/call the chase model."""
    if not state.is_valid:
        return None
    if state.is_live:
        return predict_chase(_load_chase_model(), state)
    return predict_chase(None, state)


# ---------------------------------------------------------------------------
# HTML builders (kept pure for tests)
# ---------------------------------------------------------------------------
def _hero_html(report: dict) -> str:
    summary = _report_summary(report)
    accuracy = _pct(summary["test_accuracy"])
    return (
        '<div class="predictor-hero" data-testid="predictor-hero">'
        '<div class="predictor-hero-glow" aria-hidden="true"></div>'
        f'<div class="predictor-hero-badge">{svg_icon("predictor")}</div>'
        '<div class="predictor-hero-copy">'
        '<span class="predictor-hero-eyebrow">Live Chase Model</span>'
        "<h1>Win Predictor</h1>"
        "<p>Second-innings win probability, ball by ball "
        "&middot; Trained on 2008&ndash;2023 IPL matches</p>"
        "</div>"
        '<div class="predictor-hero-stat" data-testid="predictor-accuracy">'
        '<span class="phs-label">2024 Test Accuracy</span>'
        f'<span class="phs-value">{_esc(accuracy)}</span>'
        '<span class="phs-note">Averaged over all balls of the chase</span>'
        f'<span class="phs-sub">{summary["test_n"]:,} live deliveries '
        f'&middot; {summary["test_matches"]} chases</span>'
        "</div></div>"
    )


def _error_html(errors: tuple[str, ...] | list[str]) -> str:
    items = "".join(f"<li>{_esc(error)}</li>" for error in errors)
    return (
        '<div class="predictor-result predictor-result-error" '
        'data-testid="predictor-error" role="alert">'
        f'<div class="predictor-error-icon">{svg_icon("stumps")}</div>'
        '<div class="predictor-error-copy">'
        '<div class="predictor-error-title">Cannot predict this match state</div>'
        f'<ul class="predictor-error-list">{items}</ul>'
        "</div></div>"
    )


def _team_block(
    role: str,
    side: str,
    team: str,
    probability: float,
) -> str:
    percentage = _pct(probability)
    return (
        f'<div class="pred-team pred-team-{side}" '
        f'data-testid="predictor-{side}">'
        '<div class="pred-team-head">'
        f'<span class="pred-team-badge">{team_badge_html(team, "lg")}</span>'
        '<span class="pred-team-copy">'
        f'<span class="pred-role">{_esc(role)}</span>'
        f'<span class="pred-name" title="{_esc(team)}">{_esc(team)}</span>'
        "</span></div>"
        '<div class="pred-prob-row">'
        f'<span class="pred-pct">{_esc(percentage)}</span>'
        '<span class="pred-prob-label">win probability</span>'
        "</div></div>"
    )


def _result_html(
    state: ChaseState,
    prediction: ChasePrediction | None,
    model_error: str | None = None,
) -> str:
    if not state.is_valid:
        return _error_html(state.errors)
    if model_error is not None:
        return _error_html((model_error,))
    assert prediction is not None

    chasing_pct = prediction.chasing_probability * 100.0
    defending_pct = prediction.defending_probability * 100.0
    chasing_width = f"{chasing_pct:.3f}%"
    defending_width = f"{defending_pct:.3f}%"

    status_html = ""
    if state.is_finished:
        status_html = (
            '<div class="pred-status" data-testid="predictor-status">'
            f'{svg_icon("trophy")}<span>{_esc(_plain_status(state))}</span></div>'
        )

    return (
        '<div class="predictor-result" data-testid="predictor-result">'
        f"{status_html}"
        '<div class="pred-teams">'
        f'{_team_block("Chasing", "chase", state.chasing_team, prediction.chasing_probability)}'
        '<div class="pred-vs" aria-hidden="true">VS</div>'
        f'{_team_block("Defending", "defend", state.defending_team, prediction.defending_probability)}'
        "</div>"
        '<div class="pred-prob-bar" role="img" '
        f'aria-label="{_esc(state.chasing_team)} {_pct(prediction.chasing_probability)}, '
        f'{_esc(state.defending_team)} {_pct(prediction.defending_probability)}">'
        f'<span class="pred-prob-bar-chase" style="width:{chasing_width}"></span>'
        f'<span class="pred-prob-bar-defend" style="width:{defending_width}"></span>'
        "</div>"
        '<div class="pred-stats" data-testid="predictor-stats">'
        '<div class="pred-stat"><span class="pred-stat-label">Runs needed</span>'
        f'<strong class="pred-stat-value">{int(state.runs_needed)}</strong></div>'
        '<div class="pred-stat"><span class="pred-stat-label">Balls left</span>'
        f'<strong class="pred-stat-value">{int(state.balls_left)}</strong></div>'
        '<div class="pred-stat"><span class="pred-stat-label">Required run rate</span>'
        f'<strong class="pred-stat-value">{_fmt_required_rate(state.required_run_rate)}</strong></div>'
        "</div>"
        f'<div class="pred-footnote">Target {int(state.target)} '
        f'&middot; {int(state.score)}/{int(state.wickets_lost)} after '
        f'{_esc(state.overs_balls_display)} overs</div>'
        "</div>"
    )


def _plain_status(state: ChaseState) -> str:
    if state.status == STATUS_TARGET_REACHED:
        return f"{state.chasing_team} reached the target — won"
    if state.status == STATUS_ALL_OUT:
        return f"{state.chasing_team} all out — {state.defending_team} won"
    return f"No balls remaining — {state.defending_team} won"


def _phase_html(report: dict) -> str:
    summary = _report_summary(report)
    phases = summary["phases"]
    tiles: list[str] = []
    for key in PHASE_ORDER:
        item = phases[key]
        label = _esc(str(item.get("label", key))).replace("-", "&ndash;")
        tiles.append(
            f'<div class="predictor-phase-tile" data-phase="{_esc(key)}">'
            f'<span class="predictor-phase-label">{label}</span>'
            f'<span class="predictor-phase-value">{_esc(_pct(item["accuracy"]))}</span>'
            f'<span class="predictor-phase-note">{int(item["n"]):,} balls</span>'
            "</div>"
        )
    return (
        '<div class="predictor-phase-wrap" data-testid="predictor-phase-accuracy">'
        f'<div class="predictor-phase-grid">{"".join(tiles)}</div>'
        '<div class="predictor-phase-footnote">2024 test set: '
        f'{_esc(_pct(summary["test_accuracy"]))} overall across '
        f'{summary["test_n"]:,} live balls ({summary["test_matches"]} chases). '
        "Each phase averages every ball bowled in those overs.</div>"
        "</div>"
    )


def _about_html(report: dict) -> str:
    summary = _report_summary(report)
    return (
        '<div class="predictor-about-wrap" data-testid="predictor-about">'
        '<p class="predictor-about-text">'
        "<strong>Live chase model only.</strong> Logistic regression trained on "
        "2008&ndash;2023 second-innings states; DLS and super-over matches are "
        "excluded."
        "</p>"
        '<div class="predictor-about-callout">'
        "<strong>Pre-match note:</strong> pre-match prediction was tested and was "
        "no better than a coin flip (50.7% on the 2024 test set), so it is not "
        "used here."
        "</div>"
        f'<p class="predictor-about-footnote">The {_esc(_pct(summary["test_accuracy"]))} '
        "accuracy is averaged over every ball of the chase, not one pick per match."
        "</p></div>"
    )


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render_win_predictor(
    matches: pd.DataFrame, deliveries: pd.DataFrame | None = None
) -> None:
    del deliveries  # Only the match-level tables are needed for dropdown options.
    report = _load_report_cached()
    team_options, venue_options = _training_options(matches)

    if not team_options or not venue_options:
        st.markdown(
            '<div class="placeholder-page"><div class="placeholder-card">'
            '<div class="empty-icon" style="margin:0 auto 14px auto">'
            f'{svg_icon("predictor")}</div>'
            "<h1>Win Predictor</h1>"
            "<p>No cleaned match data is available.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )
        return

    def _default_index(options: list[str], default: str) -> int:
        return options.index(default) if default in options else 0

    with st.container(key="predictor_root"):
        st.markdown(_hero_html(report), unsafe_allow_html=True)

        input_col, result_col = st.columns([0.96, 1.04], gap="small")

        with input_col:
            with st.container(key="card_predictor_inputs"):
                st.markdown(
                    _card_head("Match State", meta="Second innings"),
                    unsafe_allow_html=True,
                )
                team_row = st.columns([1.0, 1.0], gap="small")
                with team_row[0]:
                    chasing = st.selectbox(
                        "Chasing team",
                        team_options,
                        index=_default_index(
                            team_options, DEFAULT_CHASING_TEAM
                        ),
                        key="predictor_chasing_team",
                    )
                with team_row[1]:
                    defending = st.selectbox(
                        "Defending team",
                        team_options,
                        index=_default_index(
                            team_options, DEFAULT_DEFENDING_TEAM
                        ),
                        key="predictor_defending_team",
                    )
                venue = st.selectbox(
                    "Venue",
                    venue_options,
                    index=_default_index(venue_options, DEFAULT_VENUE),
                    key="predictor_venue",
                )
                score_row = st.columns([1.0, 1.0], gap="small")
                with score_row[0]:
                    target = st.number_input(
                        "Target",
                        min_value=1,
                        value=DEFAULT_TARGET,
                        step=1,
                        format="%d",
                        key="predictor_target",
                    )
                with score_row[1]:
                    score = st.number_input(
                        "Current score",
                        min_value=0,
                        value=DEFAULT_SCORE,
                        step=1,
                        format="%d",
                        key="predictor_score",
                    )
                over_row = st.columns([1.0, 1.0], gap="small")
                with over_row[0]:
                    overs_balls = st.text_input(
                        "Overs.Balls",
                        value=DEFAULT_OVERS_BALLS,
                        key="predictor_overs_balls",
                        help=(
                            "Cricket notation: 14.2 means 14 overs and 2 balls. "
                            "Balls must be 0–5 and overs cannot exceed 20.0."
                        ),
                    )
                with over_row[1]:
                    wickets_lost = st.number_input(
                        "Wickets lost",
                        min_value=0,
                        max_value=10,
                        value=DEFAULT_WICKETS,
                        step=1,
                        format="%d",
                        key="predictor_wickets_lost",
                    )

        state = build_chase_state(
            str(chasing),
            str(defending),
            str(venue),
            int(target),
            int(score),
            str(overs_balls),
            int(wickets_lost),
            allowed_teams=team_options,
            allowed_venues=venue_options,
        )

        prediction: ChasePrediction | None = None
        model_error: str | None = None
        if state.is_valid:
            try:
                prediction = _resolve_prediction(state)
            except Exception:
                model_error = (
                    "The saved live-chase model could not be loaded. "
                    "Check the model artifacts and try again."
                )

        meta = "Check inputs"
        if state.is_live:
            meta = "Live chase"
        elif state.is_finished:
            meta = "Finished"

        with result_col:
            with st.container(key="card_predictor_result"):
                st.markdown(
                    _card_head("Win Probability", meta=meta)
                    + _result_html(state, prediction, model_error),
                    unsafe_allow_html=True,
                )

        phase_col, about_col = st.columns([1.06, 0.94], gap="small")
        with phase_col:
            with st.container(key="card_predictor_phase"):
                st.markdown(
                    _card_head(
                        "Accuracy by Overs",
                        meta="2024 test set",
                    )
                    + _phase_html(report),
                    unsafe_allow_html=True,
                )
        with about_col:
            with st.container(key="card_predictor_about"):
                st.markdown(
                    _card_head("About the Model") + _about_html(report),
                    unsafe_allow_html=True,
                )
