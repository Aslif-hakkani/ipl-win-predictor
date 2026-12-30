"""Leakage and artifact tests for the rebuilt win-probability models.

Run from ``ipl-dashboard/``:
    ..\\.venv\\Scripts\\python.exe -m pytest tests/test_win_models.py
"""

from __future__ import annotations

import json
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


@pytest.fixture(scope="session")
def clean_data():
    return W.load_cleaned_data()


@pytest.fixture(scope="session")
def prematch_data(clean_data):
    matches, _ = clean_data
    return W.build_prematch_dataset(matches)


@pytest.fixture(scope="session")
def chase_data(clean_data):
    matches, deliveries = clean_data
    return W.build_chase_dataset(matches, deliveries)


def _flip_winner_in_matches(matches: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    mutated = matches.copy()
    rows = mutated.loc[mask]
    mutated.loc[mask, "winner"] = np.where(
        rows["winner"].eq(rows["team1"]), rows["team2"], rows["team1"]
    )
    return mutated


# ---------------------------------------------------------------------------
# Model 1 leakage / split / symmetry tests
# ---------------------------------------------------------------------------
def test_prematch_filters_no_results_and_uses_requested_time_split(
    clean_data, prematch_data
):
    matches, _ = clean_data
    no_result_ids = set(matches.loc[matches["winner"].isna(), "id"])
    decided_ids = set(matches.loc[matches["winner"].notna(), "id"])

    assert len(no_result_ids) == 5
    assert not no_result_ids.intersection(set(prematch_data["id"]))
    assert set(prematch_data["id"]) == decided_ids
    assert prematch_data["id"].is_unique
    assert prematch_data["team1_win"].isin([0, 1]).all()

    # Cleaned names are used (no raw aliases / short codes).
    assert "Delhi Daredevils" not in set(prematch_data["team1"])
    assert "Kings XI Punjab" not in set(prematch_data["team1"])

    splits = W.split_by_season(prematch_data)
    assert len(splits["train"]) == 946
    assert len(splits["validation"]) == 73
    assert len(splits["test"]) == 71
    assert splits["train"]["season"].between(2008, 2022).all()
    assert set(splits["validation"]["season"]) == {2023}
    assert set(splits["test"]["season"]) == {2024}


def test_prematch_features_ignore_current_and_future_results(
    clean_data, prematch_data
):
    matches, _ = clean_data
    sample = prematch_data.loc[prematch_data["season"].eq(2023)].iloc[5]
    cutoff = sample["date"]

    date_norm = matches["date"].dt.normalize()
    future_or_current = matches["winner"].notna() & date_norm.ge(
        cutoff.normalize()
    )
    mutated_matches = _flip_winner_in_matches(matches, future_or_current)
    mutated = W.build_prematch_dataset(mutated_matches)

    compare = prematch_data.merge(
        mutated, on="id", suffixes=("", "_mut"), validate="one_to_one"
    )
    prefix = compare.loc[compare["date"] <= cutoff]
    assert len(prefix) == int((prematch_data["date"] <= cutoff).sum())
    for column in W.PREMARKET_FEATURES:
        assert np.allclose(
            prefix[column], prefix[f"{column}_mut"], rtol=0, atol=0
        )

    # The mutation must matter for later rows, otherwise this test is vacuous.
    suffix = compare.loc[compare["date"] > cutoff]
    changed = any(
        not np.allclose(suffix[column], suffix[f"{column}_mut"])
        for column in W.PREMARKET_FEATURES
    )
    assert changed


def test_prematch_features_ignore_same_day_double_header(
    clean_data, prematch_data
):
    matches, _ = clean_data
    decided = matches.loc[matches["winner"].notna()]
    date_counts = decided.groupby(decided["date"].dt.normalize()).size()
    double_dates = date_counts.loc[date_counts.eq(2)].index
    assert len(double_dates) > 0
    day = double_dates[0]
    same_day = decided.loc[decided["date"].dt.normalize().eq(day)].sort_values(
        ["id"]
    )
    first_id = int(same_day.iloc[0]["id"])
    second_id = int(same_day.iloc[1]["id"])

    mutated_matches = _flip_winner_in_matches(matches, matches["id"].eq(first_id))
    mutated = W.build_prematch_dataset(mutated_matches)
    first_features = prematch_data.loc[prematch_data["id"].eq(second_id)]
    second_features = mutated.loc[mutated["id"].eq(second_id)]
    for column in W.PREMARKET_FEATURES:
        assert np.isclose(
            first_features.iloc[0][column], second_features.iloc[0][column]
        )


def test_prematch_features_depend_on_earlier_matches_only(
    clean_data, prematch_data
):
    matches, _ = clean_data
    first_id = int(prematch_data.iloc[0]["id"])
    mutated_matches = _flip_winner_in_matches(matches, matches["id"].eq(first_id))
    mutated = W.build_prematch_dataset(mutated_matches)
    compare = prematch_data.merge(
        mutated, on="id", suffixes=("", "_mut"), validate="one_to_one"
    )
    first = compare.loc[compare["id"].eq(first_id)]
    for column in W.PREMARKET_FEATURES:
        assert np.isclose(first.iloc[0][column], first.iloc[0][f"{column}_mut"])

    later_changed = any(
        not np.allclose(compare[column], compare[f"{column}_mut"])
        for column in W.PREMARKET_FEATURES
    )
    assert later_changed


def test_prematch_feature_contract_and_swap_involution(prematch_data):
    assert W.PREMARKET_TARGET not in W.PREMARKET_FEATURES
    assert "winner" not in W.PREMARKET_FEATURES
    assert "id" not in W.PREMARKET_FEATURES

    sample = prematch_data.loc[:, W.PREMARKET_FEATURES].iloc[:25]
    swapped = W.swap_prematch_features(sample)
    assert not np.allclose(sample, swapped)
    assert np.allclose(
        W.swap_prematch_features(swapped).to_numpy(), sample.to_numpy()
    )
    assert np.allclose(
        sample["h2h_team1_win_rate"] + swapped["h2h_team1_win_rate"], 1.0
    )
    assert np.allclose(
        sample["toss_winner_is_team1"] + swapped["toss_winner_is_team1"], 1.0
    )

    x_aug, y_aug = W.augment_prematch_swap(
        sample, np.arange(len(sample)) % 2
    )
    assert len(x_aug) == 2 * len(sample)
    assert np.array_equal(y_aug[: len(sample)], np.arange(len(sample)) % 2)
    assert np.array_equal(y_aug[len(sample) :], 1 - (np.arange(len(sample)) % 2))
    assert np.allclose(
        x_aug.iloc[len(sample) :].to_numpy(), swapped.to_numpy()
    )


def test_saved_prematch_model_is_swap_complementary(prematch_data):
    model_path = W.MODELS_DIR / "prematch_model.joblib"
    assert model_path.is_file()
    estimator = joblib.load(model_path)
    test_features = prematch_data.loc[
        prematch_data["season"].eq(2024), W.PREMARKET_FEATURES
    ]
    probability = W.predict_prematch_proba(estimator, test_features)
    swapped_probability = W.predict_prematch_proba(
        estimator, W.swap_prematch_features(test_features)
    )
    assert np.allclose(probability + swapped_probability, 1.0, atol=1e-9)
    assert ((probability > 0) & (probability < 1)).all()


# ---------------------------------------------------------------------------
# Model 2 leakage / split / state tests
# ---------------------------------------------------------------------------
def test_chase_excludes_no_results_dls_and_super_overs(clean_data, chase_data):
    matches, deliveries = clean_data
    chase_ids = set(chase_data["match_id"])

    excluded = matches.loc[
        matches["winner"].isna()
        | matches["method"].notna()
        | matches["super_over"].eq("Y"),
        "id",
    ]
    assert len(excluded) > 0
    assert not chase_ids.intersection(set(excluded))

    second_ids = set(deliveries.loc[deliveries["inning"].eq(2), "match_id"])
    eligible_ids = set(
        matches.loc[
            matches["winner"].notna()
            & matches["method"].isna()
            & matches["super_over"].eq("N")
            & matches["id"].isin(second_ids),
            "id",
        ]
    )
    assert chase_ids == eligible_ids
    assert chase_data["match_id"].nunique() == 1055

    # Only live pre-delivery states remain.
    assert chase_data["balls_left"].min() >= 1
    assert chase_data["runs_needed"].min() >= 1
    assert chase_data["wickets_left"].between(1, 10).all()
    assert chase_data["current_run_rate"].ge(0).all()
    assert chase_data["required_run_rate"].gt(0).all()
    assert chase_data["chase_win"].isin([0, 1]).all()
    assert not chase_data.duplicated(["match_id", "over", "ball"]).any()

    # Cleaned venue/team names.
    assert "M.Chinnaswamy Stadium" not in set(chase_data["venue"])
    assert "Royal Challengers Bangalore" not in set(chase_data["batting_team"])


def test_chase_feature_contract_excludes_outcomes_and_ids(chase_data):
    assert set(W.CHASE_FEATURES) == {
        "target",
        "runs_needed",
        "balls_left",
        "wickets_left",
        "current_run_rate",
        "required_run_rate",
        "venue",
        "batting_team",
        "bowling_team",
    }
    for forbidden in (
        "winner",
        "chase_win",
        "match_id",
        "season",
        "date",
        "over",
        "ball",
        "result",
        "method",
    ):
        assert forbidden not in W.CHASE_FEATURES


def test_chase_all_balls_of_a_match_stay_in_one_split(chase_data):
    splits = W.split_by_season(chase_data)
    train_ids = set(splits["train"]["match_id"])
    validation_ids = set(splits["validation"]["match_id"])
    test_ids = set(splits["test"]["match_id"])
    assert not train_ids.intersection(validation_ids)
    assert not train_ids.intersection(test_ids)
    assert not validation_ids.intersection(test_ids)
    assert (
        len(train_ids) + len(validation_ids) + len(test_ids)
        == chase_data["match_id"].nunique()
    )

    for name, frame in splits.items():
        assert frame.groupby("match_id")["season"].nunique().max() == 1
        if name == "train":
            assert frame["season"].between(2008, 2022).all()
        elif name == "validation":
            assert set(frame["season"]) == {2023}
        else:
            assert set(frame["season"]) == {2024}

    # Also verify raw delivery counts by season partition sum to the states.
    grouped = chase_data.groupby(["match_id", "season"]).size()
    assert (
        grouped.groupby("season").sum().loc[2008:2022].sum()
        == len(splits["train"])
    )
    assert grouped.groupby("season").sum().loc[2023] == len(
        splits["validation"]
    )
    assert grouped.groupby("season").sum().loc[2024] == len(splits["test"])


def test_chase_states_use_only_prior_deliveries(clean_data, chase_data):
    matches, deliveries = clean_data
    chosen_mid = None
    chosen_state = None
    chosen_delivery = None

    for mid, rows in chase_data.groupby("match_id", sort=True):
        if len(rows) < 10:
            continue
        rows = rows.sort_values(["over", "ball"]).reset_index(drop=True)
        candidate = rows.iloc[2]
        if candidate["runs_needed"] <= 10:
            continue
        delivery = deliveries.loc[
            deliveries["match_id"].eq(mid)
            & deliveries["inning"].eq(2)
            & deliveries["over"].eq(candidate["over"])
            & deliveries["ball"].eq(candidate["ball"])
        ]
        if len(delivery) == 1 and int(delivery.iloc[0]["is_wicket"]) == 0:
            chosen_mid = int(mid)
            chosen_state = candidate
            chosen_delivery = delivery.copy()
            break

    assert chosen_mid is not None
    assert chosen_delivery is not None
    assert chosen_state is not None

    mutated_deliveries = deliveries.copy()
    mask = (
        mutated_deliveries["match_id"].eq(chosen_mid)
        & mutated_deliveries["inning"].eq(2)
        & mutated_deliveries["over"].eq(chosen_state["over"])
        & mutated_deliveries["ball"].eq(chosen_state["ball"])
    )
    mutated_deliveries.loc[mask, "total_runs"] = (
        mutated_deliveries.loc[mask, "total_runs"] + 3
    )
    mutated_deliveries.loc[mask, "is_wicket"] = 1
    mutated_deliveries.loc[mask, "dismissal_kind"] = "caught"
    mutated_deliveries.loc[mask, "player_dismissed"] = chosen_delivery.iloc[0][
        "batter"
    ]

    mutated_chase = W.build_chase_dataset(matches, mutated_deliveries)
    original_match = (
        chase_data.loc[chase_data["match_id"].eq(chosen_mid)]
        .sort_values(["over", "ball"])
        .reset_index(drop=True)
    )
    mutated_match = (
        mutated_chase.loc[mutated_chase["match_id"].eq(chosen_mid)]
        .sort_values(["over", "ball"])
        .reset_index(drop=True)
    )
    changed_pos = original_match.index[
        original_match["over"].eq(chosen_state["over"])
        & original_match["ball"].eq(chosen_state["ball"])
    ]
    assert len(changed_pos) == 1
    pos = int(changed_pos[0])
    assert len(original_match) >= pos + 2

    # Compare the changed delivery and all earlier states by (over, ball) key;
    # the mutated match may legitimately finish earlier (extra wicket).
    for idx in range(pos + 1):
        original_row = original_match.iloc[idx]
        matched = mutated_match.loc[
            mutated_match["over"].eq(original_row["over"])
            & mutated_match["ball"].eq(original_row["ball"])
        ]
        assert len(matched) == 1
        for column in W.CHASE_NUMERIC_FEATURES:
            assert np.isclose(original_row[column], matched.iloc[0][column])

    # The next delivery exists in both and sees the changed earlier state.
    next_original = original_match.iloc[pos + 1]
    next_mutated_rows = mutated_match.loc[
        mutated_match["over"].eq(next_original["over"])
        & mutated_match["ball"].eq(next_original["ball"])
    ]
    assert len(next_mutated_rows) == 1
    next_mutated = next_mutated_rows.iloc[0]
    assert np.isclose(
        next_original["runs_needed"] - next_mutated["runs_needed"], 3.0
    )
    assert np.isclose(
        next_original["wickets_left"] - next_mutated["wickets_left"], 1.0
    )


def test_chase_features_ignore_match_winner_target_label_only(
    clean_data, chase_data
):
    matches, _ = clean_data
    match_id = int(chase_data["match_id"].iloc[0])
    mutated_matches = _flip_winner_in_matches(matches, matches["id"].eq(match_id))
    mutated_chase = W.build_chase_dataset(mutated_matches, clean_data[1])

    original = chase_data.loc[chase_data["match_id"].eq(match_id)].reset_index(
        drop=True
    )
    mutated = mutated_chase.loc[
        mutated_chase["match_id"].eq(match_id)
    ].reset_index(drop=True)
    assert len(original) == len(mutated)
    for column in W.CHASE_FEATURES:
        if column in W.CHASE_NUMERIC_FEATURES:
            assert np.allclose(original[column], mutated[column])
        else:
            assert original[column].equals(mutated[column])
    assert np.array_equal(original["chase_win"].to_numpy(), 1 - mutated["chase_win"].to_numpy())


# ---------------------------------------------------------------------------
# Saved artifacts and report contract
# ---------------------------------------------------------------------------
def test_saved_models_report_and_calibration_chart(clean_data, prematch_data, chase_data):
    prematch_path = W.MODELS_DIR / "prematch_model.joblib"
    chase_path = W.MODELS_DIR / "chase_model.joblib"
    metrics_path = W.REPORTS_DIR / "model_metrics.json"
    chart_path = W.REPORTS_DIR / "calibration_test.png"
    for path in (prematch_path, chase_path, metrics_path, chart_path):
        assert path.is_file(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0

    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metadata["split"]["train"] == [2008, 2022]
    assert metadata["split"]["validation"] == 2023
    assert metadata["split"]["test"] == 2024
    assert metadata["split"]["test_evaluations"] == 1

    assert metadata["prematch"]["features"] == W.PREMARKET_FEATURES
    assert metadata["prematch"]["selected_model"] in W.PREMARKET_CANDIDATES
    assert metadata["prematch"]["test"]["n"] == len(
        prematch_data.loc[prematch_data["season"].eq(2024)]
    )
    assert metadata["chase"]["features"] == W.CHASE_FEATURES
    assert metadata["chase"]["selected_model"] in W.CHASE_CANDIDATES
    assert metadata["chase"]["test"]["n"] == len(
        chase_data.loc[chase_data["season"].eq(2024)]
    )
    for key in ("prematch", "chase"):
        for split_name in ("validation", "test"):
            metrics = metadata[key][split_name]
            for field in ("accuracy", "log_loss", "brier"):
                assert 0.0 <= float(metrics[field]) <= 1.0
        for baseline in metadata[key]["baselines_test"].values():
            for field in ("accuracy", "log_loss", "brier"):
                assert 0.0 <= float(baseline[field]) <= 1.0

    prematch_estimator = joblib.load(prematch_path)
    chase_estimator = joblib.load(chase_path)
    sample_prematch = prematch_data.loc[
        prematch_data["season"].eq(2024), W.PREMARKET_FEATURES
    ].head(10)
    p_prematch = W.predict_prematch_proba(prematch_estimator, sample_prematch)
    assert p_prematch.shape == (10,)
    sample_chase = chase_data.loc[
        chase_data["season"].eq(2024), W.CHASE_FEATURES
    ].head(10)
    p_chase = W.predict_chase_proba(chase_estimator, sample_chase)
    assert p_chase.shape == (10,)
    assert ((p_prematch >= 0) & (p_prematch <= 1)).all()
    assert ((p_chase >= 0) & (p_chase <= 1)).all()
