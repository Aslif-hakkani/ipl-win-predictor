"""Input validation and prediction state for the live-chase Win Predictor page.

The page exposes only the second-innings chase model.  Everything here is
deliberately free of Streamlit so the validation, finished-state handling and
model-call boundary can be tested directly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src import win_models as W

MAX_OVERS = 20
MAX_BALLS = MAX_OVERS * 6
TOTAL_WICKETS = 10

STATUS_INVALID = "invalid"
STATUS_LIVE = "live"
STATUS_TARGET_REACHED = "target_reached"
STATUS_ALL_OUT = "all_out"
STATUS_NO_BALLS = "no_balls"
FINISHED_STATUSES: tuple[str, ...] = (
    STATUS_TARGET_REACHED,
    STATUS_ALL_OUT,
    STATUS_NO_BALLS,
)

_OVERS_BALLS_RE = re.compile(r"^(\d+)(?:\.(\d+))?$")


@dataclass(frozen=True)
class ChaseState:
    """Validated match state plus its derived chase quantities."""

    chasing_team: str
    defending_team: str
    venue: str
    target: int | None
    score: int | None
    overs_balls: str
    wickets_lost: int | None
    overs: int | None = None
    balls: int | None = None
    legal_balls: int | None = None
    runs_needed: int | None = None
    balls_left: int | None = None
    wickets_left: int | None = None
    current_run_rate: float | None = None
    required_run_rate: float | None = None
    status: str = STATUS_INVALID
    errors: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors

    @property
    def is_live(self) -> bool:
        return self.is_valid and self.status == STATUS_LIVE

    @property
    def is_finished(self) -> bool:
        return self.is_valid and self.status in FINISHED_STATUSES

    @property
    def overs_balls_display(self) -> str:
        if self.overs is None or self.balls is None:
            return self.overs_balls
        return f"{self.overs}.{self.balls}"

    def feature_frame(self) -> pd.DataFrame:
        """One-row feature frame matching the saved chase model contract."""
        if not self.is_live:
            raise ValueError("Only live chase states have model features")
        required = (
            self.target,
            self.runs_needed,
            self.balls_left,
            self.wickets_left,
            self.current_run_rate,
            self.required_run_rate,
        )
        if any(value is None for value in required):
            raise ValueError("Live chase state is missing derived features")
        row = {
            "target": int(self.target),
            "runs_needed": int(self.runs_needed),
            "balls_left": int(self.balls_left),
            "wickets_left": int(self.wickets_left),
            "current_run_rate": float(self.current_run_rate),
            "required_run_rate": float(self.required_run_rate),
            "venue": self.venue,
            "batting_team": self.chasing_team,
            "bowling_team": self.defending_team,
        }
        return pd.DataFrame([row], columns=W.CHASE_FEATURES)


@dataclass(frozen=True)
class ChasePrediction:
    """Display-ready probability output for a validated chase state."""

    state: ChaseState
    chasing_probability: float
    defending_probability: float
    used_model: bool
    winner: str | None


def parse_overs_balls(raw: str | int) -> tuple[int, int]:
    """Parse cricket ``overs.balls`` notation into completed overs and balls.

    Only whole overs (``14``) or one decimal ball digit (``14.3``) are
    accepted.  Balls ``.6`` or higher, and anything beyond ``20.0``, are
    rejected as impossible inputs.
    """
    text = str(raw).strip()
    if not text:
        raise ValueError("Enter overs.balls (for example 14.3).")

    match = _OVERS_BALLS_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            "Use overs.balls format with digits only (for example 14.3)."
        )

    overs = int(match.group(1))
    fraction = match.group(2)
    if fraction is not None and len(fraction) != 1:
        raise ValueError(
            "Use one digit after the dot for balls (for example 14.3)."
        )
    balls = int(fraction) if fraction is not None else 0

    if balls >= 6:
        raise ValueError(
            "Balls must be between 0 and 5; overs.balls cannot end in .6, .7, .8 or .9."
        )
    if overs > MAX_OVERS or (overs == MAX_OVERS and balls > 0):
        raise ValueError("Overs.Balls cannot exceed 20.0.")
    return overs, balls


def build_chase_state(
    chasing_team: str,
    defending_team: str,
    venue: str,
    target: int,
    score: int,
    overs_balls: str | int,
    wickets_lost: int,
    *,
    allowed_teams: Iterable[str] | None = None,
    allowed_venues: Iterable[str] | None = None,
) -> ChaseState:
    """Validate raw inputs and derive live/finished chase state.

    All impossible inputs are reported together in ``errors``.  Derived
    quantities are only populated for a valid state.
    """
    chasing = str(chasing_team or "").strip()
    defending = str(defending_team or "").strip()
    venue_name = str(venue or "").strip()
    overs_text = str(overs_balls).strip()

    errors: list[str] = []
    if not chasing:
        errors.append("Select a chasing team.")
    if not defending:
        errors.append("Select a defending team.")
    if chasing and defending and chasing == defending:
        errors.append("Chasing team and defending team must be different.")

    if allowed_teams is not None:
        known_teams = set(allowed_teams)
        if chasing and chasing not in known_teams:
            errors.append("Chasing team is not a known IPL team.")
        if defending and defending not in known_teams:
            errors.append("Defending team is not a known IPL team.")

    if not venue_name:
        errors.append("Select a venue.")
    elif allowed_venues is not None and venue_name not in set(allowed_venues):
        errors.append("Venue is not a known IPL venue.")

    target_value: int | None = None
    if not isinstance(target, Integral) or isinstance(target, bool):
        errors.append("Target must be a whole number.")
    else:
        target_value = int(target)
        if target_value < 1:
            errors.append("Target must be at least 1.")

    score_value: int | None = None
    if not isinstance(score, Integral) or isinstance(score, bool):
        errors.append("Current score must be a whole number.")
    else:
        score_value = int(score)
        if score_value < 0:
            errors.append("Current score cannot be negative.")

    wickets_value: int | None = None
    if not isinstance(wickets_lost, Integral) or isinstance(wickets_lost, bool):
        errors.append("Wickets lost must be a whole number.")
    else:
        wickets_value = int(wickets_lost)
        if not 0 <= wickets_value <= TOTAL_WICKETS:
            errors.append("Wickets lost must be between 0 and 10.")

    if (
        target_value is not None
        and target_value >= 1
        and score_value is not None
        and score_value >= 0
        and score_value > target_value
    ):
        errors.append("Current score cannot be greater than the target.")

    overs_value: int | None = None
    balls_value: int | None = None
    try:
        overs_value, balls_value = parse_overs_balls(overs_balls)
    except ValueError as exc:
        errors.append(str(exc))

    if errors:
        return ChaseState(
            chasing_team=chasing,
            defending_team=defending,
            venue=venue_name,
            target=target_value,
            score=score_value,
            overs_balls=overs_text,
            wickets_lost=wickets_value,
            overs=overs_value,
            balls=balls_value,
            errors=tuple(errors),
        )

    assert target_value is not None
    assert score_value is not None
    assert wickets_value is not None
    assert overs_value is not None
    assert balls_value is not None

    legal_balls = overs_value * 6 + balls_value
    balls_left = MAX_BALLS - legal_balls
    runs_needed = target_value - score_value
    wickets_left = TOTAL_WICKETS - wickets_value
    current_run_rate = (
        score_value * 6.0 / legal_balls if legal_balls > 0 else 0.0
    )
    required_run_rate = (
        runs_needed * 6.0 / balls_left if balls_left > 0 else None
    )

    if runs_needed == 0:
        status = STATUS_TARGET_REACHED
    elif wickets_left <= 0:
        status = STATUS_ALL_OUT
    elif balls_left <= 0:
        status = STATUS_NO_BALLS
    else:
        status = STATUS_LIVE

    return ChaseState(
        chasing_team=chasing,
        defending_team=defending,
        venue=venue_name,
        target=target_value,
        score=score_value,
        overs_balls=overs_text,
        wickets_lost=wickets_value,
        overs=overs_value,
        balls=balls_value,
        legal_balls=legal_balls,
        runs_needed=runs_needed,
        balls_left=balls_left,
        wickets_left=wickets_left,
        current_run_rate=current_run_rate,
        required_run_rate=required_run_rate,
        status=status,
        errors=(),
    )


def predict_chase(estimator: Any | None, state: ChaseState) -> ChasePrediction:
    """Predict a validated chase state, resolving finished states first.

    Finished states return deterministic 100%/0% probabilities and never touch
    ``estimator`` (which may be ``None``).  Live states call the saved model.
    """
    if not state.is_valid:
        raise ValueError("Cannot predict from invalid input")

    if state.status == STATUS_TARGET_REACHED:
        return ChasePrediction(
            state=state,
            chasing_probability=1.0,
            defending_probability=0.0,
            used_model=False,
            winner=state.chasing_team,
        )
    if state.status in (STATUS_ALL_OUT, STATUS_NO_BALLS):
        return ChasePrediction(
            state=state,
            chasing_probability=0.0,
            defending_probability=1.0,
            used_model=False,
            winner=state.defending_team,
        )
    if state.status != STATUS_LIVE:
        raise ValueError(f"Unsupported chase status: {state.status}")
    if estimator is None:
        raise ValueError("A fitted chase model is required for live predictions")

    probability = float(
        W.predict_chase_proba(estimator, state.feature_frame())[0]
    )
    probability = min(max(probability, 1e-6), 1.0 - 1e-6)
    return ChasePrediction(
        state=state,
        chasing_probability=probability,
        defending_probability=1.0 - probability,
        used_model=True,
        winner=None,
    )


def load_model_report(path: Path | None = None) -> dict[str, Any]:
    """Load the saved model metrics report."""
    report_path = path or (W.REPORTS_DIR / "model_metrics.json")
    return json.loads(report_path.read_text(encoding="utf-8"))
