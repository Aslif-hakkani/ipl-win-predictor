"""Train and evaluate the leak-free pre-match and live-chase win models.

Run from ``ipl-dashboard/`` with the project virtual environment:

    ..\\.venv\\Scripts\\python.exe tools\\train_win_models.py

Development mode (never evaluates 2024):

    ..\\.venv\\Scripts\\python.exe tools\\train_win_models.py --validation-only

The final run selects each model by lowest 2023 validation log loss, refits the
selected configuration on 2008-2023, evaluates 2024 once, then writes models to
``ipl-dashboard/models/`` and the report/chart to ``ipl-dashboard/reports/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src import win_models as W  # noqa: E402


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _print_metrics_table(
    title: str, rows: dict[str, dict[str, int | float]]
) -> None:
    print(f"\n{title}")
    print(f"{'name':<32} {'n':>7} {'accuracy':>10} {'log_loss':>10} {'brier':>10}")
    print("-" * 74)
    for name, metrics in rows.items():
        print(
            f"{name:<32} {int(metrics['n']):>7d} "
            f"{metrics['accuracy']:>10.4f} "
            f"{metrics['log_loss']:>10.4f} "
            f"{metrics['brier']:>10.4f}"
        )


def _calibration_bins(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int
) -> list[dict[str, Any]]:
    """Equal-count (quantile) calibration bins, robust to tied probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    n_bins = max(1, min(n_bins, len(y)))
    order = np.argsort(p, kind="mergesort")
    bins: list[dict[str, Any]] = []
    for indices in np.array_split(order, n_bins):
        if len(indices) == 0:
            continue
        bins.append(
            {
                "count": int(len(indices)),
                "mean_predicted": round(float(p[indices].mean()), 6),
                "observed_win_rate": round(float(y[indices].mean()), 6),
                "min_predicted": round(float(p[indices].min()), 6),
                "max_predicted": round(float(p[indices].max()), 6),
            }
        )
    return bins


def _plot_calibration(
    path: Path,
    prematch_bins: list[dict[str, Any]],
    prematch_metrics: dict[str, Any],
    chase_bins: list[dict[str, Any]],
    chase_metrics: dict[str, Any],
) -> None:
    """Two-panel reliability chart on the untouched 2024 test split."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=160)
    panels = [
        (
            axes[0],
            "Pre-match (after toss) — 2024 test",
            prematch_bins,
            prematch_metrics,
        ),
        (
            axes[1],
            "Live chase (2nd innings) — 2024 test",
            chase_bins,
            chase_metrics,
        ),
    ]
    for ax, title, bins, metrics in panels:
        x = [b["mean_predicted"] for b in bins]
        y = [b["observed_win_rate"] for b in bins]
        counts = [b["count"] for b in bins]
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#8b95a7",
            linewidth=1.2,
            label="Perfect calibration",
        )
        ax.plot(
            x,
            y,
            marker="o",
            color="#1f5fbf",
            linewidth=2.0,
            markersize=6,
            label="Model",
        )
        for xb, yb, count in zip(x, y, counts):
            near_right = xb > 0.8
            near_top = yb > 0.88
            ax.annotate(
                f"n={count}",
                (xb, yb),
                textcoords="offset points",
                xytext=(-6 if near_right else 6, -13 if near_top else 6),
                ha="right" if near_right else "left",
                va="top" if near_top else "bottom",
                fontsize=7.5,
                color="#394150",
            )
        ax.set_title(title)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed win frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25, linewidth=0.7)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        summary = (
            f"n={int(metrics['n'])}\n"
            f"acc={metrics['accuracy']:.3f}\n"
            f"log loss={metrics['log_loss']:.3f}\n"
            f"Brier={metrics['brier']:.3f}"
        )
        ax.text(
            0.98,
            0.02,
            summary,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#1f2937",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#f5f7fb",
                edgecolor="#d6dce8",
            ),
        )
    fig.suptitle(
        "Calibration on held-out 2024 IPL matches", fontsize=13, y=1.02
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _select_best(
    validation_results: dict[str, dict[str, int | float]]
) -> str:
    """Choose the candidate with the lowest validation log loss."""
    return min(
        validation_results,
        key=lambda name: (
            validation_results[name]["log_loss"],
            validation_results[name]["brier"],
            name,
        ),
    )


def _evaluate_baselines(
    baseline_probabilities: dict[str, np.ndarray],
    y_true: pd.Series | np.ndarray,
) -> dict[str, dict[str, int | float]]:
    return {
        name: W.evaluate_predictions(y_true, probabilities)
        for name, probabilities in baseline_probabilities.items()
    }


CHASE_PHASE_BUCKETS: tuple[tuple[str, str, int, int], ...] = (
    ("overs_1_6", "Overs 1-6", 1, 6),
    ("overs_7_15", "Overs 7-15", 7, 15),
    ("overs_16_20", "Overs 16-20", 16, 20),
)


def _chase_phase_metrics(
    chase_test: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """2024 live-chase accuracy/log loss/Brier split by 1-based over phase."""
    over_number = chase_test["over"].astype(int).to_numpy() + 1
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    results: dict[str, dict[str, Any]] = {}
    covered = np.zeros(len(y), dtype=bool)
    for key, label, start, end in CHASE_PHASE_BUCKETS:
        mask = (over_number >= start) & (over_number <= end)
        covered |= mask
        results[key] = {
            "label": label,
            **W.evaluate_predictions(y[mask], p[mask]),
        }
    if not covered.all():
        raise ValueError("Some chase rows fell outside the overs 1-20 phases")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Fit and score candidates on 2008-2022 / 2023 only (no 2024).",
    )
    args = parser.parse_args(argv)

    matches, deliveries = W.load_cleaned_data()
    prematch_all = W.build_prematch_dataset(matches)
    chase_all = W.build_chase_dataset(matches, deliveries)
    prematch_splits = W.split_by_season(prematch_all)
    chase_splits = W.split_by_season(chase_all)

    print("Temporal split by season")
    print("  pre-match: train 2008-2022 / validation 2023 / test 2024 =",
          len(prematch_splits["train"]),
          "/",
          len(prematch_splits["validation"]),
          "/",
          len(prematch_splits["test"]))
    print("  live chase rows: train / validation / test =",
          len(chase_splits["train"]),
          "/",
          len(chase_splits["validation"]),
          "/",
          len(chase_splits["test"]))
    print("  live chase matches: train / validation / test =",
          chase_splits["train"]["match_id"].nunique(),
          "/",
          chase_splits["validation"]["match_id"].nunique(),
          "/",
          chase_splits["test"]["match_id"].nunique())

    # ------------------------------------------------------------------
    # Model 1: pre-match, after toss — select on 2023 validation
    # ------------------------------------------------------------------
    pm_train = prematch_splits["train"]
    pm_validation = prematch_splits["validation"]

    pm_validation_results: dict[str, dict[str, int | float]] = {}
    for name in W.PREMARKET_CANDIDATES:
        estimator = W.fit_prematch_estimator(
            name,
            pm_train.loc[:, W.PREMARKET_FEATURES],
            pm_train[W.PREMARKET_TARGET],
        )
        p_val = W.predict_prematch_proba(
            estimator, pm_validation.loc[:, W.PREMARKET_FEATURES]
        )
        pm_validation_results[name] = W.evaluate_predictions(
            pm_validation[W.PREMARKET_TARGET], p_val
        )
    pm_selected = _select_best(pm_validation_results)

    pm_baseline_validation = _evaluate_baselines(
        W.prematch_baselines(
            pm_train[W.PREMARKET_TARGET],
            pm_validation.loc[:, W.PREMARKET_FEATURES],
        ),
        pm_validation[W.PREMARKET_TARGET],
    )
    _print_metrics_table(
        "Model 1 — pre-match candidate validation (2023)",
        pm_validation_results,
    )
    _print_metrics_table(
        "Model 1 — pre-match simple baselines (2023)",
        pm_baseline_validation,
    )
    print(f"Model 1 selected on validation log loss: {pm_selected}")

    # ------------------------------------------------------------------
    # Model 2: live chase — select on 2023 validation
    # ------------------------------------------------------------------
    chase_train = chase_splits["train"]
    chase_validation = chase_splits["validation"]

    chase_validation_results: dict[str, dict[str, int | float]] = {}
    for name in W.CHASE_CANDIDATES:
        estimator = W.fit_chase_estimator(
            name,
            chase_train.loc[:, W.CHASE_FEATURES],
            chase_train[W.CHASE_TARGET],
        )
        p_val = W.predict_chase_proba(
            estimator, chase_validation.loc[:, W.CHASE_FEATURES]
        )
        chase_validation_results[name] = W.evaluate_predictions(
            chase_validation[W.CHASE_TARGET], p_val
        )
    chase_selected = _select_best(chase_validation_results)

    chase_baseline_validation = _evaluate_baselines(
        W.chase_baselines(
            chase_train[W.CHASE_TARGET],
            chase_validation.loc[:, W.CHASE_FEATURES],
        ),
        chase_validation[W.CHASE_TARGET],
    )
    _print_metrics_table(
        "Model 2 — live-chase candidate validation (2023)",
        chase_validation_results,
    )
    _print_metrics_table(
        "Model 2 — live-chase simple baselines (2023)",
        chase_baseline_validation,
    )
    print(f"Model 2 selected on validation log loss: {chase_selected}")

    if args.validation_only:
        print("\nValidation-only run: 2024 test was not scored or touched.")
        return 0

    # ------------------------------------------------------------------
    # Final refit on train + validation (2008-2023), single 2024 evaluation
    # ------------------------------------------------------------------
    pm_trainval = pd.concat(
        [prematch_splits["train"], prematch_splits["validation"]],
        ignore_index=True,
    )
    pm_test = prematch_splits["test"]
    pm_final = W.fit_prematch_estimator(
        pm_selected,
        pm_trainval.loc[:, W.PREMARKET_FEATURES],
        pm_trainval[W.PREMARKET_TARGET],
    )
    pm_test_p = W.predict_prematch_proba(
        pm_final, pm_test.loc[:, W.PREMARKET_FEATURES]
    )
    pm_test_metrics = W.evaluate_predictions(
        pm_test[W.PREMARKET_TARGET], pm_test_p
    )
    pm_baseline_test = _evaluate_baselines(
        W.prematch_baselines(
            pm_trainval[W.PREMARKET_TARGET],
            pm_test.loc[:, W.PREMARKET_FEATURES],
        ),
        pm_test[W.PREMARKET_TARGET],
    )

    chase_trainval = pd.concat(
        [chase_splits["train"], chase_splits["validation"]],
        ignore_index=True,
    )
    chase_test = chase_splits["test"]
    chase_final = W.fit_chase_estimator(
        chase_selected,
        chase_trainval.loc[:, W.CHASE_FEATURES],
        chase_trainval[W.CHASE_TARGET],
    )
    chase_test_p = W.predict_chase_proba(
        chase_final, chase_test.loc[:, W.CHASE_FEATURES]
    )
    chase_test_metrics = W.evaluate_predictions(
        chase_test[W.CHASE_TARGET], chase_test_p
    )
    chase_baseline_test = _evaluate_baselines(
        W.chase_baselines(
            chase_trainval[W.CHASE_TARGET],
            chase_test.loc[:, W.CHASE_FEATURES],
        ),
        chase_test[W.CHASE_TARGET],
    )

    pm_test_y = pm_test[W.PREMARKET_TARGET].to_numpy(dtype=int)
    chase_test_y = chase_test[W.CHASE_TARGET].to_numpy(dtype=int)
    pm_test_bins = _calibration_bins(pm_test_y, pm_test_p, n_bins=5)
    chase_test_bins = _calibration_bins(chase_test_y, chase_test_p, n_bins=10)
    chase_phase_metrics = _chase_phase_metrics(
        chase_test, chase_test_y, chase_test_p
    )

    # ------------------------------------------------------------------
    # Persist models and report artifacts inside ipl-dashboard/
    # ------------------------------------------------------------------
    W.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    W.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pm_model_path = W.MODELS_DIR / "prematch_model.joblib"
    chase_model_path = W.MODELS_DIR / "chase_model.joblib"
    chart_path = W.REPORTS_DIR / "calibration_test.png"
    metrics_path = W.REPORTS_DIR / "model_metrics.json"

    joblib.dump(pm_final, pm_model_path, compress=3)
    joblib.dump(chase_final, chase_model_path, compress=3)
    _plot_calibration(
        chart_path,
        pm_test_bins,
        pm_test_metrics,
        chase_test_bins,
        chase_test_metrics,
    )

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "split": {
            "train": [W.TRAIN_START_SEASON, W.TRAIN_END_SEASON],
            "validation": W.VALIDATION_SEASON,
            "test": W.TEST_SEASON,
            "selection_metric": "validation_log_loss",
            "final_fit": "train + validation (2008-2023)",
            "test_evaluations": 1,
        },
        "metric_definitions": {
            "accuracy": "threshold probability >= 0.5 predicts class 1",
            "log_loss": "binary log loss with probabilities clipped to [1e-15, 1-1e-15]",
            "brier": "mean squared error of predicted probability",
        },
        "prematch": {
            "description": (
                "Pre-match, after toss. Strictly earlier-date history only; "
                "no-result matches dropped; same-day matches held back."
            ),
            "target": W.PREMARKET_TARGET,
            "features": W.PREMARKET_FEATURES,
            "symmetry": (
                "Training rows swap-augmented; prediction averages "
                "0.5 * (p(x) + 1 - p(swap(x)))."
            ),
            "rate_smoothing": (
                "Beta(2, 2) prior (4 pseudo-matches at 0.5); recent form "
                "is last 5 earlier matches with the same prior."
            ),
            "rows": {
                "train": len(prematch_splits["train"]),
                "validation": len(prematch_splits["validation"]),
                "test": len(prematch_splits["test"]),
            },
            "candidates_validation": pm_validation_results,
            "selected_model": pm_selected,
            "validation": pm_validation_results[pm_selected],
            "test": pm_test_metrics,
            "baselines_validation": pm_baseline_validation,
            "baselines_test": pm_baseline_test,
            "test_baseline_note": (
                "Baseline priors use train+validation (2008-2023), matching "
                "the final model's information cutoff."
            ),
            "calibration_bins_test": pm_test_bins,
            "model_path": str(pm_model_path.relative_to(W.DASHBOARD_ROOT)),
        },
        "chase": {
            "description": (
                "Live second-innings chase before each delivery. Decided, "
                "non-DLS, non-super-over matches only; DLS/super-over matches "
                "excluded; dead pre-delivery states excluded."
            ),
            "target": W.CHASE_TARGET,
            "numeric_features": W.CHASE_NUMERIC_FEATURES,
            "categorical_features": W.CHASE_CATEGORICAL_FEATURES,
            "features": W.CHASE_FEATURES,
            "state_definition": {
                "target": "first_innings_runs + 1",
                "runs_needed": "target - runs_before_delivery",
                "balls_left": "target_overs*6 - legal_balls_before_delivery",
                "wickets_left": (
                    "10 - wickets_before_delivery (retired hurt/not out "
                    "not counted as wickets)"
                ),
                "current_run_rate": "runs_before*6/legal_balls_before (0 at start)",
                "required_run_rate": "runs_needed*6/balls_left",
            },
            "rows": {
                "train": len(chase_splits["train"]),
                "validation": len(chase_splits["validation"]),
                "test": len(chase_splits["test"]),
            },
            "matches": {
                "train": int(chase_splits["train"]["match_id"].nunique()),
                "validation": int(
                    chase_splits["validation"]["match_id"].nunique()
                ),
                "test": int(chase_splits["test"]["match_id"].nunique()),
            },
            "candidates_validation": chase_validation_results,
            "selected_model": chase_selected,
            "validation": chase_validation_results[chase_selected],
            "test": chase_test_metrics,
            "baselines_validation": chase_baseline_validation,
            "baselines_test": chase_baseline_test,
            "test_baseline_note": (
                "Baseline priors use train+validation (2008-2023), matching "
                "the final model's information cutoff."
            ),
            "calibration_bins_test": chase_test_bins,
            "accuracy_by_overs_test": chase_phase_metrics,
            "accuracy_by_overs_note": (
                "2024 test, 1-based match overs; each bucket averages every "
                "live chase delivery in that phase."
            ),
            "model_path": str(chase_model_path.relative_to(W.DASHBOARD_ROOT)),
        },
        "artifacts": {
            "prematch_model": str(pm_model_path.relative_to(W.DASHBOARD_ROOT)),
            "chase_model": str(chase_model_path.relative_to(W.DASHBOARD_ROOT)),
            "calibration_chart": str(chart_path.relative_to(W.DASHBOARD_ROOT)),
            "metrics": str(metrics_path.relative_to(W.DASHBOARD_ROOT)),
        },
    }
    metrics_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    _print_metrics_table(
        "FINAL 2024 test — pre-match selected model",
        {pm_selected: pm_test_metrics},
    )
    _print_metrics_table(
        "FINAL 2024 test — pre-match baselines",
        pm_baseline_test,
    )
    _print_metrics_table(
        "FINAL 2024 test — live chase selected model",
        {chase_selected: chase_test_metrics},
    )
    _print_metrics_table(
        "FINAL 2024 test — live chase baselines",
        chase_baseline_test,
    )
    print("\nArtifacts written:")
    for key, value in metadata["artifacts"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
