"""Leak-free pre-match and live-chase win models.

All training and inference code lives inside ``ipl-dashboard``.  The original
project-level ``app/``, ``notebooks/`` and ``models/`` are left untouched.

Design rules
------------
* Cleaned team and venue names come from ``data/processed`` (built by
  :mod:`src.data_prep`).
* No-result matches are dropped.
* Time split: train 2008-2022, validate 2023, test 2024.
* Model 1 (pre-match, after toss) only uses statistics from matches whose date
  is strictly earlier than the match being predicted.  Matches on the same
  calendar date are committed to history only after that date has passed.
* Model 2 (live chase) only uses the state *before* each second-innings
  delivery.  DLS matches and super-over matches are excluded.

The pre-match predictor is made swap-symmetric explicitly: training rows are
duplicated with the two teams swapped and the label flipped, and predictions
are averaged as ``0.5 * (p(x) + 1 - p(swap(x)))``.  This guarantees
complementary probabilities to floating-point precision.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = DASHBOARD_ROOT / "data" / "processed"
MODELS_DIR = DASHBOARD_ROOT / "models"
REPORTS_DIR = DASHBOARD_ROOT / "reports"

PROCESSED_MATCHES_PATH = PROCESSED_DIR / "matches_clean.csv"
PROCESSED_DELIVERIES_PATH = PROCESSED_DIR / "deliveries_clean.csv"

TRAIN_START_SEASON = 2008
TRAIN_END_SEASON = 2022
VALIDATION_SEASON = 2023
TEST_SEASON = 2024

# Total wickets follow the dashboard convention: every dismissal except
# retired hurt / retired not out counts as a wicket lost.
TOTAL_WICKET_EXCLUSIONS: tuple[str, ...] = ("retired hurt", "retired not out")

# Beta(2, 2) smoothing keeps early-season / small-sample rates away from 0/1
# while remaining strictly a pre-match statistic.  The prior mean is 0.5.
RATE_PRIOR_WINS = 2.0
RATE_PRIOR_MATCHES = 4.0

RECENT_FORM_WINDOW = 5

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
PREMARKET_FEATURES: list[str] = [
    "team1_win_rate",
    "team2_win_rate",
    "team1_recent_form",
    "team2_recent_form",
    "h2h_team1_win_rate",
    "team1_venue_win_rate",
    "team2_venue_win_rate",
    "toss_winner_is_team1",
    "toss_decision_field",
]

PREMARKET_TARGET = "team1_win"

CHASE_NUMERIC_FEATURES: list[str] = [
    "target",
    "runs_needed",
    "balls_left",
    "wickets_left",
    "current_run_rate",
    "required_run_rate",
]
CHASE_CATEGORICAL_FEATURES: list[str] = [
    "venue",
    "batting_team",
    "bowling_team",
]
CHASE_FEATURES: list[str] = CHASE_NUMERIC_FEATURES + CHASE_CATEGORICAL_FEATURES
CHASE_TARGET = "chase_win"

PREMARKET_OUTPUT_COLUMNS: list[str] = [
    "id",
    "date",
    "season",
    "team1",
    "team2",
    "venue",
    PREMARKET_TARGET,
    *PREMARKET_FEATURES,
]

CHASE_OUTPUT_COLUMNS: list[str] = [
    "match_id",
    "over",
    "ball",
    "date",
    "season",
    "venue",
    "batting_team",
    "bowling_team",
    CHASE_TARGET,
    *CHASE_NUMERIC_FEATURES,
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_cleaned_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the dashboard's cleaned matches and deliveries tables."""
    matches = pd.read_csv(PROCESSED_MATCHES_PATH, parse_dates=["date"])
    deliveries = pd.read_csv(PROCESSED_DELIVERIES_PATH)
    return matches, deliveries


# ---------------------------------------------------------------------------
# Model 1: pre-match, after toss
# ---------------------------------------------------------------------------
def _smoothed_rate(wins: float, played: float) -> float:
    """Beta(2, 2)-smoothed rate (prior mean 0.5)."""
    return (float(wins) + RATE_PRIOR_WINS) / (
        float(played) + RATE_PRIOR_MATCHES
    )


class _PrematchHistory:
    """Rolling statistics built only from already-committed earlier matches."""

    def __init__(self) -> None:
        self.team_wins: dict[str, int] = {}
        self.team_played: dict[str, int] = {}
        self.recent: dict[str, deque[int]] = {}
        self.h2h_wins: dict[tuple[str, str], int] = {}
        self.venue_wins: dict[tuple[str, str], int] = {}
        self.venue_played: dict[tuple[str, str], int] = {}

    def features(self, row: Any) -> dict[str, float]:
        team1 = row.team1
        team2 = row.team2
        venue = row.venue

        def overall(team: str) -> float:
            return _smoothed_rate(
                self.team_wins.get(team, 0),
                self.team_played.get(team, 0),
            )

        def recent_form(team: str) -> float:
            history = self.recent.get(team)
            if not history:
                return _smoothed_rate(0, 0)
            return _smoothed_rate(sum(history), len(history))

        def venue_record(team: str) -> float:
            return _smoothed_rate(
                self.venue_wins.get((team, venue), 0),
                self.venue_played.get((team, venue), 0),
            )

        h2h_team1 = self.h2h_wins.get((team1, team2), 0)
        h2h_team2 = self.h2h_wins.get((team2, team1), 0)

        return {
            "team1_win_rate": overall(team1),
            "team2_win_rate": overall(team2),
            "team1_recent_form": recent_form(team1),
            "team2_recent_form": recent_form(team2),
            "h2h_team1_win_rate": _smoothed_rate(
                h2h_team1, h2h_team1 + h2h_team2
            ),
            "team1_venue_win_rate": venue_record(team1),
            "team2_venue_win_rate": venue_record(team2),
            "toss_winner_is_team1": float(row.toss_winner == team1),
            "toss_decision_field": float(row.toss_decision == "field"),
        }

    def add(self, row: Any) -> None:
        team1 = row.team1
        team2 = row.team2
        winner = row.winner
        if winner not in (team1, team2):
            raise ValueError(
                f"Match {row.id}: winner {winner!r} is not one of the teams"
            )

        loser = team2 if winner == team1 else team1
        for team in (team1, team2):
            self.team_played[team] = self.team_played.get(team, 0) + 1
            self.recent.setdefault(team, deque(maxlen=RECENT_FORM_WINDOW))
        self.team_wins[winner] = self.team_wins.get(winner, 0) + 1
        self.recent[winner].append(1)
        self.recent[loser].append(0)

        self.h2h_wins[(winner, loser)] = (
            self.h2h_wins.get((winner, loser), 0) + 1
        )

        venue = row.venue
        for team in (team1, team2):
            key = (team, venue)
            self.venue_played[key] = self.venue_played.get(key, 0) + 1
        self.venue_wins[(winner, venue)] = (
            self.venue_wins.get((winner, venue), 0) + 1
        )


def build_prematch_dataset(matches: pd.DataFrame) -> pd.DataFrame:
    """Build one row per decided match using strictly earlier-match features.

    All matches on the same calendar date are held back until the next date, so
    a double-header on the same day cannot leak one result into the other.
    """
    required = {
        "id",
        "date",
        "season",
        "venue",
        "team1",
        "team2",
        "toss_winner",
        "toss_decision",
        "winner",
    }
    missing = required.difference(matches.columns)
    if missing:
        raise ValueError(f"Matches table is missing columns: {sorted(missing)}")

    frame = matches.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.loc[frame["winner"].notna()].copy()
    frame = frame.sort_values(["date", "id"], kind="stable").reset_index(drop=True)

    if frame.empty:
        raise ValueError("No decided matches available for pre-match modelling")

    invalid_winners = ~frame.apply(
        lambda r: r["winner"] in (r["team1"], r["team2"]), axis=1
    )
    if invalid_winners.any():
        raise ValueError("Some match winners are not one of the two teams")

    toss_bad = ~frame.apply(
        lambda r: r["toss_winner"] in (r["team1"], r["team2"]), axis=1
    )
    if toss_bad.any():
        raise ValueError("Some toss winners are not one of the two teams")
    if not frame["toss_decision"].isin(["bat", "field"]).all():
        raise ValueError("Unexpected toss decision value")

    history = _PrematchHistory()
    records: list[dict[str, Any]] = []
    pending: list[Any] = []
    current_date: pd.Timestamp | None = None

    for row in frame.itertuples(index=False):
        row_date = pd.Timestamp(row.date)
        if current_date is None:
            current_date = row_date
        elif row_date != current_date:
            # Commit all matches from the previous date only now that we have
            # moved on, so nothing from this date can see another same-day game.
            for completed in pending:
                history.add(completed)
            pending.clear()
            current_date = row_date

        features = history.features(row)
        records.append(
            {
                "id": row.id,
                "date": row_date,
                "season": int(row.season),
                "team1": row.team1,
                "team2": row.team2,
                "venue": row.venue,
                PREMARKET_TARGET: int(row.winner == row.team1),
                **features,
            }
        )
        pending.append(row)

    return pd.DataFrame(records, columns=PREMARKET_OUTPUT_COLUMNS)


def swap_prematch_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the feature table with team1/team2 swapped."""
    frame = features.loc[:, PREMARKET_FEATURES].copy()
    swapped = frame.copy()
    for left, right in (
        ("team1_win_rate", "team2_win_rate"),
        ("team1_recent_form", "team2_recent_form"),
        ("team1_venue_win_rate", "team2_venue_win_rate"),
    ):
        swapped[left] = frame[right].to_numpy()
        swapped[right] = frame[left].to_numpy()
    swapped["h2h_team1_win_rate"] = 1.0 - frame["h2h_team1_win_rate"].to_numpy()
    swapped["toss_winner_is_team1"] = 1.0 - frame["toss_winner_is_team1"].to_numpy()
    # toss_decision_field is invariant under swapping the two teams.
    return swapped.loc[:, PREMARKET_FEATURES]


def augment_prematch_swap(
    features: pd.DataFrame, target: pd.Series | np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Duplicate every row with teams swapped and label complemented."""
    y = np.asarray(target, dtype=int)
    original = features.loc[:, PREMARKET_FEATURES].reset_index(drop=True)
    swapped = swap_prematch_features(original).reset_index(drop=True)
    augmented_x = pd.concat([original, swapped], ignore_index=True)
    augmented_y = np.concatenate([y, 1 - y])
    return augmented_x, augmented_y


# ---------------------------------------------------------------------------
# Model 2: live chase, ball by ball (state before each delivery)
# ---------------------------------------------------------------------------
def build_chase_dataset(
    matches: pd.DataFrame, deliveries: pd.DataFrame
) -> pd.DataFrame:
    """Build live second-innings chase states from prior deliveries only.

    Eligible matches are decided, non-DLS, non-super-over matches with a second
    innings.  Each row represents the state immediately before a delivery.  A
    delivery whose start state is already dead (no balls left, target reached,
    or ten wickets down) is excluded.
    """
    required_matches = {
        "id",
        "date",
        "season",
        "venue",
        "winner",
        "method",
        "super_over",
        "target_overs",
    }
    required_deliveries = {
        "match_id",
        "inning",
        "batting_team",
        "bowling_team",
        "over",
        "ball",
        "total_runs",
        "is_wicket",
        "dismissal_kind",
        "is_legal_ball",
    }
    missing_m = required_matches.difference(matches.columns)
    missing_d = required_deliveries.difference(deliveries.columns)
    if missing_m:
        raise ValueError(f"Matches table is missing columns: {sorted(missing_m)}")
    if missing_d:
        raise ValueError(
            f"Deliveries table is missing columns: {sorted(missing_d)}"
        )

    eligible = matches.loc[
        matches["winner"].notna()
        & matches["method"].isna()
        & matches["super_over"].eq("N")
        & matches["target_overs"].notna()
    ].copy()
    eligible["date"] = pd.to_datetime(eligible["date"])
    eligible["target_balls"] = (
        eligible["target_overs"].astype(float).mul(6).round().astype(int)
    )
    if (eligible["target_balls"] <= 0).any():
        raise ValueError("Eligible match has non-positive target balls")

    regulation = deliveries.loc[deliveries["inning"].isin([1, 2])]
    first_innings = (
        regulation.loc[regulation["inning"].eq(1)]
        .groupby("match_id", as_index=False)
        .agg(
            first_innings_runs=("total_runs", "sum"),
            first_batting_team=("batting_team", "first"),
        )
    )
    second_ids = set(
        regulation.loc[regulation["inning"].eq(2), "match_id"].unique()
    )

    meta = eligible.loc[eligible["id"].isin(second_ids)].rename(
        columns={"id": "match_id"}
    )
    meta = meta.merge(
        first_innings,
        on="match_id",
        how="inner",
        validate="one_to_one",
    )
    meta["target"] = meta["first_innings_runs"].astype(int) + 1
    if meta.empty:
        raise ValueError("No eligible chase matches found")

    second = deliveries.loc[
        deliveries["match_id"].isin(meta["match_id"])
        & deliveries["inning"].eq(2),
        [
            "match_id",
            "inning",
            "batting_team",
            "bowling_team",
            "over",
            "ball",
            "total_runs",
            "is_wicket",
            "dismissal_kind",
            "is_legal_ball",
        ],
    ].copy()
    second = second.sort_values(
        ["match_id", "over", "ball"], kind="stable"
    ).reset_index(drop=True)

    second["_wicket_lost"] = (
        second["is_wicket"].eq(1)
        & ~second["dismissal_kind"].isin(TOTAL_WICKET_EXCLUSIONS)
    )
    grouped = second.groupby("match_id", sort=False)
    # shift-by-subtracting-current-delivery gives the cumulative state BEFORE
    # the current ball: the current ball's runs/wicket/legal-ball never enter
    # its own feature row.
    second["_runs_before"] = (
        grouped["total_runs"].cumsum() - second["total_runs"]
    )
    second["_legal_before"] = (
        grouped["is_legal_ball"].cumsum() - second["is_legal_ball"].astype(int)
    )
    second["_wickets_before"] = (
        grouped["_wicket_lost"].cumsum() - second["_wicket_lost"].astype(int)
    )

    state = second.merge(
        meta[
            [
                "match_id",
                "date",
                "season",
                "venue",
                "team1",
                "team2",
                "winner",
                "target_overs",
                "target_balls",
                "target",
            ]
        ],
        on="match_id",
        how="inner",
        validate="many_to_one",
    )

    state["runs_needed"] = state["target"] - state["_runs_before"]
    state["balls_left"] = state["target_balls"] - state["_legal_before"]
    state["wickets_left"] = 10 - state["_wickets_before"]

    # Keep only live pre-delivery states with a valid balls-left denominator.
    state = state.loc[
        state["balls_left"].gt(0)
        & state["runs_needed"].gt(0)
        & state["wickets_left"].gt(0)
    ].copy()

    state["current_run_rate"] = np.where(
        state["_legal_before"].gt(0),
        state["_runs_before"] * 6.0 / state["_legal_before"],
        0.0,
    )
    state["required_run_rate"] = (
        state["runs_needed"] * 6.0 / state["balls_left"]
    )
    state["chase_win"] = state["winner"].eq(state["batting_team"]).astype(int)

    unresolved = ~(
        state["winner"].eq(state["batting_team"])
        | state["winner"].eq(state["bowling_team"])
    )
    if unresolved.any():
        raise ValueError("Winner is neither chasing nor defending team")

    state = state.sort_values(
        ["match_id", "over", "ball"], kind="stable"
    ).reset_index(drop=True)
    return state.loc[:, CHASE_OUTPUT_COLUMNS]


# ---------------------------------------------------------------------------
# Splitting and metrics
# ---------------------------------------------------------------------------
def split_by_season(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Temporal split: train 2008-2022, validation 2023, test 2024."""
    seasons = frame["season"]
    outside = ~seasons.between(TRAIN_START_SEASON, TEST_SEASON)
    if outside.any():
        raise ValueError(
            f"Unexpected seasons outside {TRAIN_START_SEASON}-{TEST_SEASON}"
        )
    train = frame.loc[seasons.between(TRAIN_START_SEASON, TRAIN_END_SEASON)].copy()
    validation = frame.loc[seasons.eq(VALIDATION_SEASON)].copy()
    test = frame.loc[seasons.eq(TEST_SEASON)].copy()
    if len(train) + len(validation) + len(test) != len(frame):
        raise ValueError("Temporal split did not partition all rows")
    return {"train": train, "validation": validation, "test": test}


def evaluate_predictions(
    y_true: Iterable[int] | np.ndarray | pd.Series,
    probabilities: Iterable[float] | np.ndarray | pd.Series,
) -> dict[str, int | float]:
    """Return accuracy, log loss and Brier score for probabilities of class 1."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and probabilities must be non-empty and equal length")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")

    clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
    return {
        "n": int(len(y)),
        "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "brier": float(np.mean((p - y) ** 2)),
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def prematch_baselines(
    train_target: Iterable[int] | pd.Series,
    features: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Simple pre-match baselines keyed by name."""
    y_train = np.asarray(train_target, dtype=int)
    base_rate = float(y_train.mean())
    x = features.loc[:, PREMARKET_FEATURES]
    denom = x["team1_win_rate"].to_numpy() + x["team2_win_rate"].to_numpy()
    ratio = np.divide(
        x["team1_win_rate"].to_numpy(),
        denom,
        out=np.full(len(x), 0.5, dtype=float),
        where=denom > 0,
    )
    return {
        "coin_flip": np.full(len(x), 0.5, dtype=float),
        "train_base_rate": np.full(len(x), base_rate, dtype=float),
        "historical_win_rate_ratio": ratio,
    }


def chase_baselines(
    train_target: Iterable[int] | pd.Series,
    features: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Simple live-chase baselines keyed by name."""
    y_train = np.asarray(train_target, dtype=int)
    base_rate = float(y_train.mean())
    x = features.loc[:, CHASE_FEATURES]
    ahead = (
        x["current_run_rate"].to_numpy() >= x["required_run_rate"].to_numpy()
    )
    pace = np.where(ahead, base_rate, 1.0 - base_rate)
    return {
        "coin_flip": np.full(len(x), 0.5, dtype=float),
        "train_base_rate": np.full(len(x), base_rate, dtype=float),
        "run_rate_pace_rule": pace,
    }


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
PREMARKET_CANDIDATES: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)
CHASE_CANDIDATES: tuple[str, ...] = (
    "logistic_regression",
    "hist_gradient_boosting",
)


def _prematch_estimator(name: str) -> Any:
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False,
        )
    raise ValueError(f"Unknown pre-match candidate: {name}")


def _chase_preprocessor() -> ColumnTransformer:
    categorical = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                CHASE_NUMERIC_FEATURES,
            ),
            ("categorical", categorical, CHASE_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _chase_estimator(name: str) -> Any:
    if name == "logistic_regression":
        return Pipeline(
            [
                ("preprocessor", _chase_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        )
    if name == "hist_gradient_boosting":
        # The tree model does not need scaling, but reuse the same fitted
        # transformer shape for reproducibility; scaling is harmless.
        return Pipeline(
            [
                ("preprocessor", _chase_preprocessor()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=50,
                        l2_regularization=1.0,
                        random_state=42,
                        early_stopping=False,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown chase candidate: {name}")


def fit_prematch_estimator(
    name: str, features: pd.DataFrame, target: pd.Series | np.ndarray
) -> Any:
    """Fit a pre-match candidate on swap-augmented training rows."""
    X_aug, y_aug = augment_prematch_swap(features, target)
    estimator = _prematch_estimator(name)
    estimator.fit(X_aug.loc[:, PREMARKET_FEATURES], y_aug)
    return estimator


def fit_chase_estimator(
    name: str, features: pd.DataFrame, target: pd.Series | np.ndarray
) -> Any:
    estimator = _chase_estimator(name)
    estimator.fit(features.loc[:, CHASE_FEATURES], np.asarray(target, dtype=int))
    return estimator


def _positive_probability(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    proba = estimator.predict_proba(features)
    classes = list(estimator.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], got {classes}")
    return np.asarray(proba[:, 1], dtype=float)


def predict_prematch_proba(
    estimator: Any, features: pd.DataFrame
) -> np.ndarray:
    """Swap-symmetrised probability that team1 wins.

    ``g(x) = 0.5 * (f(x) + 1 - f(swap(x)))`` so ``g(swap(x)) = 1 - g(x)``
    exactly, including after symmetric clipping.
    """
    x = features.loc[:, PREMARKET_FEATURES]
    p_original = _positive_probability(estimator, x)
    p_swapped = _positive_probability(estimator, swap_prematch_features(x))
    probability = 0.5 * (p_original + 1.0 - p_swapped)
    return np.clip(probability, 1e-6, 1.0 - 1e-6)


def predict_chase_proba(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    """Probability that the chasing team (batting_team) wins."""
    x = features.loc[:, CHASE_FEATURES]
    return np.clip(_positive_probability(estimator, x), 1e-6, 1.0 - 1e-6)
