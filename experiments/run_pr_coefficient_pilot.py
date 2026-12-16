"""Select a learning-rate coefficient for Polyak--Ruppert averaging.

This pilot fixes the Polyak--Ruppert exponent at alpha = 0.75 and compares a
small, pre-specified grid of coefficients in

    gamma_n = c / n**alpha.

Every method uses the same simulated dataset within a Monte Carlo replication.
The coefficient ranking is based on mean relative parameter RMSE over the late
checkpoints, with the batch logistic MLE as the denominator.  The pilot data
should not be reused for the final confirmatory experiment.

Run from the project root:

    python experiments/run_pr_coefficient_pilot.py

Quick end-to-end check:

    python experiments/run_pr_coefficient_pilot.py \
        --n-replications 5 \
        --n-observations 250 \
        --output-dir results/pr_coefficient_pilot_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.batch import fit_batch_logistic_path
from src.ogd import (
    compute_iterate_average,
    default_learning_rate,
    make_polynomial_learning_rate,
    run_ogd,
)
from src.simulation import generate_logistic_dataset


EXPERIMENT_NAME = "pr_coefficient_pilot"
DEFAULT_N_REPLICATIONS = 500
DEFAULT_N_OBSERVATIONS = 10_000

# This is deliberately different from the seed in run_polyak_ruppert.py.
DEFAULT_SEED = 20_260_904
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / EXPERIMENT_NAME

BETA_STAR = np.array([0.0, 1.0], dtype=float)
BETA_INIT = np.zeros(2, dtype=float)
COEFFICIENT_NAMES = ("intercept", "slope")

BASE_CHECKPOINTS = np.array(
    [50, 100, 250, 500, 1_000, 2_000, 5_000, 10_000],
    dtype=np.int64,
)
TARGET_SELECTION_CHECKPOINTS = np.array(
    [2_000, 5_000, 10_000],
    dtype=np.int64,
)

PR_EXPONENT = 0.75
PR_OFFSET = 0.0
AVERAGING_START = 1
REFERENCE_COEFFICIENT = 1.0 / np.log(2.0)
COEFFICIENT_MULTIPLIERS = np.array(
    [0.25, 0.50, 1.00, 2.00, 4.00],
    dtype=float,
)
CANDIDATE_COEFFICIENTS = (
    REFERENCE_COEFFICIENT * COEFFICIENT_MULTIPLIERS
)

CANDIDATE_METHOD_NAMES = tuple(
    f"pr_c_x{multiplier:.2f}_average"
    for multiplier in COEFFICIENT_MULTIPLIERS
)
METHOD_NAMES = (
    "baseline_raw",
    "baseline_average",
    *CANDIDATE_METHOD_NAMES,
    "batch_mle",
)

OUTPUT_FILENAMES = (
    "config.json",
    "checkpoint_estimates.npz",
    "coefficient_summary.csv",
    "coefficient_ranking.csv",
    "run_metadata.json",
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the paired Polyak--Ruppert coefficient pilot."
    )
    parser.add_argument(
        "--n-replications",
        type=int,
        default=DEFAULT_N_REPLICATIONS,
        help=f"Monte Carlo replications (default: {DEFAULT_N_REPLICATIONS}).",
    )
    parser.add_argument(
        "--n-observations",
        type=int,
        default=DEFAULT_N_OBSERVATIONS,
        help=f"Observations per replication (default: {DEFAULT_N_OBSERVATIONS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Pilot seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Result directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of this script's known output files.",
    )

    arguments = parser.parse_args()

    if arguments.n_replications < 1:
        parser.error("--n-replications must be at least 1.")
    if arguments.n_observations < 1:
        parser.error("--n-observations must be at least 1.")
    if arguments.seed < 0:
        parser.error("--seed must be nonnegative.")

    return arguments


def _make_checkpoints(n_observations: int) -> NDArray[np.int64]:
    """Keep standard checkpoints and always include the final sample size."""
    checkpoints = BASE_CHECKPOINTS[BASE_CHECKPOINTS <= n_observations]

    if checkpoints.size == 0 or checkpoints[-1] != n_observations:
        checkpoints = np.append(checkpoints, n_observations)

    return np.asarray(checkpoints, dtype=np.int64)


def _make_selection_checkpoints(
    checkpoints: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Choose the late checkpoints used in the ranking score.

    The full pilot uses 2,000, 5,000, and 10,000.  For a shortened diagnostic
    run, the last three available checkpoints are used instead.
    """
    selected = np.intersect1d(
        checkpoints,
        TARGET_SELECTION_CHECKPOINTS,
        assume_unique=True,
    )

    if selected.size == TARGET_SELECTION_CHECKPOINTS.size:
        return selected.astype(np.int64)

    return checkpoints[-min(3, checkpoints.size) :].copy()


def _prepare_output_directory(output_dir: Path, overwrite: bool) -> Path:
    resolved = output_dir.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)

    existing = [
        resolved / filename
        for filename in OUTPUT_FILENAMES
        if (resolved / filename).exists()
    ]

    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output files already exist in {resolved}: {names}. "
            "Choose another --output-dir or pass --overwrite."
        )

    return resolved


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(_json_ready(payload), output_file, indent=2, sort_keys=True)
        output_file.write("\n")


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_standard_deviation(values: NDArray[np.float64]) -> float:
    if values.size < 2:
        return float("nan")
    return float(np.std(values, ddof=1))


def _candidate_lookup() -> dict[str, tuple[float, float]]:
    """Map candidate method names to (multiplier, coefficient)."""
    return {
        method_name: (float(multiplier), float(coefficient))
        for method_name, multiplier, coefficient in zip(
            CANDIDATE_METHOD_NAMES,
            COEFFICIENT_MULTIPLIERS,
            CANDIDATE_COEFFICIENTS,
            strict=True,
        )
    }


def _build_config(
    n_replications: int,
    n_observations: int,
    checkpoints: NDArray[np.int64],
    selection_checkpoints: NDArray[np.int64],
    seed: int,
) -> dict[str, Any]:
    candidates = [
        {
            "method": method_name,
            "multiplier": multiplier,
            "coefficient": coefficient,
        }
        for method_name, (multiplier, coefficient) in _candidate_lookup().items()
    ]

    return {
        "experiment_name": EXPERIMENT_NAME,
        "purpose": "select c before locking the confirmatory PR experiment",
        "design": "paired Monte Carlo comparisons within replication",
        "pilot_data_reused_for_final_experiment": False,
        "n_replications": n_replications,
        "n_observations": n_observations,
        "checkpoints": checkpoints,
        "selection_checkpoints": selection_checkpoints,
        "seed": seed,
        "beta_star": BETA_STAR,
        "beta_init": BETA_INIT,
        "coefficient_names": COEFFICIENT_NAMES,
        "data_generating_process": {
            "model": "binary logistic regression",
            "intercept_column": True,
            "nonintercept_covariates": "Uniform(-sqrt(3), sqrt(3))",
        },
        "polyak_ruppert": {
            "learning_rate": "coefficient / (n + offset)^exponent",
            "exponent": PR_EXPONENT,
            "offset": PR_OFFSET,
            "averaging_start": AVERAGING_START,
            "reference_coefficient": REFERENCE_COEFFICIENT,
            "candidates": candidates,
        },
        "reference_methods": {
            "baseline_raw": "gamma_n = 1 / (n * log(2)), final iterate",
            "baseline_average": (
                "gamma_n = 1 / (n * log(2)), average of beta_1,...,beta_n"
            ),
            "batch_mle": "unpenalized logistic MLE",
        },
        "ranking_score": (
            "mean over selection checkpoints of "
            "RMSE(PR candidate) / RMSE(batch MLE)"
        ),
        "automatic_recommendation": "candidate with smallest ranking score",
    }


def run_experiment(
    n_replications: int,
    n_observations: int,
    checkpoints: NDArray[np.int64],
    seed: int,
) -> dict[str, NDArray[Any]]:
    """Run the paired pilot and return raw checkpoint estimates."""
    n_methods = len(METHOD_NAMES)
    n_checkpoints = checkpoints.size
    n_parameters = BETA_STAR.size
    method_index = {name: index for index, name in enumerate(METHOD_NAMES)}

    estimates = np.full(
        (n_replications, n_methods, n_checkpoints, n_parameters),
        np.nan,
        dtype=float,
    )
    batch_success = np.zeros(
        (n_replications, n_checkpoints),
        dtype=bool,
    )
    batch_n_iterations = np.zeros(
        (n_replications, n_checkpoints),
        dtype=np.int64,
    )
    batch_objective_values = np.full(
        (n_replications, n_checkpoints),
        np.nan,
        dtype=float,
    )
    batch_gradient_norms = np.full(
        (n_replications, n_checkpoints),
        np.nan,
        dtype=float,
    )

    candidate_learning_rates = {
        method_name: make_polynomial_learning_rate(
            coefficient=coefficient,
            exponent=PR_EXPONENT,
            offset=PR_OFFSET,
        )
        for method_name, (_, coefficient) in _candidate_lookup().items()
    }

    replication_seeds = np.random.SeedSequence(seed).spawn(n_replications)
    progress_interval = max(1, n_replications // 20)

    for replication, replication_seed in enumerate(replication_seeds):
        rng = np.random.default_rng(replication_seed)
        X, y, _ = generate_logistic_dataset(
            n=n_observations,
            beta_star=BETA_STAR,
            rng=rng,
        )

        baseline_history = run_ogd(
            X=X,
            y=y,
            beta_init=BETA_INIT,
            learning_rate_fn=default_learning_rate,
        )
        baseline_average = compute_iterate_average(
            beta_history=baseline_history,
            averaging_start=AVERAGING_START,
        )
        estimates[
            replication,
            method_index["baseline_raw"],
        ] = baseline_history[checkpoints]
        estimates[
            replication,
            method_index["baseline_average"],
        ] = baseline_average[checkpoints]

        for method_name, learning_rate_fn in candidate_learning_rates.items():
            history = run_ogd(
                X=X,
                y=y,
                beta_init=BETA_INIT,
                learning_rate_fn=learning_rate_fn,
            )
            average_history = compute_iterate_average(
                beta_history=history,
                averaging_start=AVERAGING_START,
            )
            estimates[
                replication,
                method_index[method_name],
            ] = average_history[checkpoints]

        batch_path = fit_batch_logistic_path(
            X=X,
            y=y,
            checkpoints=checkpoints,
            beta_init=BETA_INIT,
        )
        batch_estimates = batch_path.beta_hats.copy()
        batch_estimates[~batch_path.success] = np.nan

        estimates[
            replication,
            method_index["batch_mle"],
        ] = batch_estimates
        batch_success[replication] = batch_path.success
        batch_n_iterations[replication] = batch_path.n_iterations
        batch_objective_values[replication] = batch_path.objective_values
        batch_gradient_norms[replication] = batch_path.gradient_norms

        completed = replication + 1
        if completed % progress_interval == 0 or completed == n_replications:
            print(
                f"Completed {completed:,}/{n_replications:,} replications",
                flush=True,
            )

    return {
        "checkpoints": checkpoints,
        "selection_target_checkpoints": TARGET_SELECTION_CHECKPOINTS,
        "beta_star": BETA_STAR,
        "beta_init": BETA_INIT,
        "coefficient_names": np.asarray(COEFFICIENT_NAMES),
        "method_names": np.asarray(METHOD_NAMES),
        "candidate_method_names": np.asarray(CANDIDATE_METHOD_NAMES),
        "coefficient_multipliers": COEFFICIENT_MULTIPLIERS,
        "candidate_coefficients": CANDIDATE_COEFFICIENTS,
        "estimates": estimates,
        "batch_success": batch_success,
        "batch_n_iterations": batch_n_iterations,
        "batch_objective_values": batch_objective_values,
        "batch_gradient_norms": batch_gradient_norms,
    }


def _make_summary_rows(
    estimates: NDArray[np.float64],
    checkpoints: NDArray[np.int64],
) -> tuple[list[dict[str, Any]], NDArray[np.float64]]:
    """Compute checkpoint bias, dispersion, and RMSE for every method."""
    parameter_rmse = np.full(
        (len(METHOD_NAMES), checkpoints.size),
        np.nan,
        dtype=float,
    )
    candidate_lookup = _candidate_lookup()
    rows: list[dict[str, Any]] = []

    for method_index, method_name in enumerate(METHOD_NAMES):
        candidate_information = candidate_lookup.get(method_name)

        for checkpoint_index, checkpoint in enumerate(checkpoints):
            values = estimates[:, method_index, checkpoint_index, :]
            valid = np.all(np.isfinite(values), axis=1)
            valid_values = values[valid]

            if valid_values.shape[0] == 0:
                mean_estimate = np.full(BETA_STAR.shape, np.nan)
                bias = np.full(BETA_STAR.shape, np.nan)
                coefficient_rmse = np.full(BETA_STAR.shape, np.nan)
                standard_deviation = np.full(BETA_STAR.shape, np.nan)
                joint_rmse = float("nan")
            else:
                errors = valid_values - BETA_STAR
                mean_estimate = np.mean(valid_values, axis=0)
                bias = np.mean(errors, axis=0)
                coefficient_rmse = np.sqrt(np.mean(errors**2, axis=0))
                standard_deviation = np.array(
                    [
                        _sample_standard_deviation(valid_values[:, index])
                        for index in range(valid_values.shape[1])
                    ]
                )
                joint_rmse = float(
                    np.sqrt(np.mean(np.sum(errors**2, axis=1)))
                )

            parameter_rmse[method_index, checkpoint_index] = joint_rmse
            row: dict[str, Any] = {
                "method": method_name,
                "coefficient_multiplier": (
                    "" if candidate_information is None else candidate_information[0]
                ),
                "coefficient": (
                    "" if candidate_information is None else candidate_information[1]
                ),
                "checkpoint": int(checkpoint),
                "n_valid": int(valid_values.shape[0]),
                "parameter_rmse": joint_rmse,
            }

            for coefficient_index, coefficient_name in enumerate(
                COEFFICIENT_NAMES
            ):
                row[f"mean_{coefficient_name}"] = float(
                    mean_estimate[coefficient_index]
                )
                row[f"bias_{coefficient_name}"] = float(
                    bias[coefficient_index]
                )
                row[f"rmse_{coefficient_name}"] = float(
                    coefficient_rmse[coefficient_index]
                )
                row[f"sd_{coefficient_name}"] = float(
                    standard_deviation[coefficient_index]
                )

            rows.append(row)

    return rows, parameter_rmse


def _make_ranking_rows(
    estimates: NDArray[np.float64],
    parameter_rmse: NDArray[np.float64],
    checkpoints: NDArray[np.int64],
    selection_checkpoints: NDArray[np.int64],
) -> list[dict[str, Any]]:
    """Rank candidates using paired late-checkpoint relative RMSE.

    If a batch fit is unavailable, both the candidate and the batch estimator
    are evaluated on the same remaining replications at that checkpoint.
    """
    method_index = {name: index for index, name in enumerate(METHOD_NAMES)}
    checkpoint_index = {
        int(checkpoint): index for index, checkpoint in enumerate(checkpoints)
    }
    selection_indices = np.array(
        [checkpoint_index[int(checkpoint)] for checkpoint in selection_checkpoints],
        dtype=np.int64,
    )
    candidate_lookup = _candidate_lookup()
    unranked_rows: list[dict[str, Any]] = []

    for method_name in CANDIDATE_METHOD_NAMES:
        multiplier, coefficient = candidate_lookup[method_name]
        relative_rmse = np.full(selection_indices.size, np.nan, dtype=float)

        for position, selected_index in enumerate(selection_indices):
            candidate_values = estimates[
                :, method_index[method_name], selected_index, :
            ]
            batch_values = estimates[
                :, method_index["batch_mle"], selected_index, :
            ]
            paired_valid = np.all(np.isfinite(candidate_values), axis=1) & np.all(
                np.isfinite(batch_values), axis=1
            )

            if not np.any(paired_valid):
                continue

            candidate_errors = candidate_values[paired_valid] - BETA_STAR
            batch_errors = batch_values[paired_valid] - BETA_STAR
            candidate_paired_rmse = float(
                np.sqrt(np.mean(np.sum(candidate_errors**2, axis=1)))
            )
            batch_paired_rmse = float(
                np.sqrt(np.mean(np.sum(batch_errors**2, axis=1)))
            )

            if batch_paired_rmse > 0.0:
                relative_rmse[position] = (
                    candidate_paired_rmse / batch_paired_rmse
                )

        finite_relative_rmse = relative_rmse[np.isfinite(relative_rmse)]
        score = (
            float(np.mean(finite_relative_rmse))
            if finite_relative_rmse.size == selection_checkpoints.size
            else float("nan")
        )

        row: dict[str, Any] = {
            "method": method_name,
            "coefficient_multiplier": multiplier,
            "coefficient": coefficient,
            "selection_score": score,
            "final_parameter_rmse": float(
                parameter_rmse[method_index[method_name], -1]
            ),
            "maximum_parameter_rmse": float(
                np.nanmax(parameter_rmse[method_index[method_name]])
            ),
        }
        for checkpoint, value in zip(
            selection_checkpoints,
            relative_rmse,
            strict=True,
        ):
            row[f"relative_rmse_n{int(checkpoint)}"] = float(value)

        unranked_rows.append(row)

    finite_scores = np.array(
        [row["selection_score"] for row in unranked_rows],
        dtype=float,
    )
    if not np.any(np.isfinite(finite_scores)):
        raise RuntimeError(
            "No candidate received a finite ranking score. "
            "Inspect the raw estimates and batch-fit diagnostics."
        )

    sorted_indices = np.argsort(
        np.where(np.isfinite(finite_scores), finite_scores, np.inf)
    )
    ranks = np.empty(len(unranked_rows), dtype=np.int64)
    ranks[sorted_indices] = np.arange(1, len(unranked_rows) + 1)
    best_index = int(sorted_indices[0])
    best_score = float(finite_scores[best_index])

    for index, row in enumerate(unranked_rows):
        row["rank"] = int(ranks[index])
        row["score_difference_from_best"] = float(
            row["selection_score"] - best_score
        )
        row["recommended_by_minimum_score"] = index == best_index

    return sorted(unranked_rows, key=lambda row: row["rank"])


def _save_results(
    output_dir: Path,
    raw_results: Mapping[str, NDArray[Any]],
    selection_checkpoints: NDArray[np.int64],
) -> list[dict[str, Any]]:
    np.savez_compressed(
        output_dir / "checkpoint_estimates.npz",
        selection_checkpoints=selection_checkpoints,
        **raw_results,
    )

    estimates = np.asarray(raw_results["estimates"], dtype=float)
    checkpoints = np.asarray(raw_results["checkpoints"], dtype=np.int64)
    summary_rows, parameter_rmse = _make_summary_rows(
        estimates=estimates,
        checkpoints=checkpoints,
    )

    coefficient_fields = [
        field
        for coefficient_name in COEFFICIENT_NAMES
        for field in (
            f"mean_{coefficient_name}",
            f"bias_{coefficient_name}",
            f"rmse_{coefficient_name}",
            f"sd_{coefficient_name}",
        )
    ]
    _write_csv(
        output_dir / "coefficient_summary.csv",
        fieldnames=[
            "method",
            "coefficient_multiplier",
            "coefficient",
            "checkpoint",
            "n_valid",
            "parameter_rmse",
            *coefficient_fields,
        ],
        rows=summary_rows,
    )

    ranking_rows = _make_ranking_rows(
        estimates=estimates,
        parameter_rmse=parameter_rmse,
        checkpoints=checkpoints,
        selection_checkpoints=selection_checkpoints,
    )
    relative_rmse_fields = [
        f"relative_rmse_n{int(checkpoint)}"
        for checkpoint in selection_checkpoints
    ]
    _write_csv(
        output_dir / "coefficient_ranking.csv",
        fieldnames=[
            "rank",
            "recommended_by_minimum_score",
            "method",
            "coefficient_multiplier",
            "coefficient",
            "selection_score",
            "score_difference_from_best",
            "final_parameter_rmse",
            "maximum_parameter_rmse",
            *relative_rmse_fields,
        ],
        rows=ranking_rows,
    )

    return ranking_rows


def main() -> None:
    arguments = _parse_arguments()
    checkpoints = _make_checkpoints(arguments.n_observations)
    selection_checkpoints = _make_selection_checkpoints(checkpoints)
    output_dir = _prepare_output_directory(
        output_dir=arguments.output_dir,
        overwrite=arguments.overwrite,
    )

    config = _build_config(
        n_replications=arguments.n_replications,
        n_observations=arguments.n_observations,
        checkpoints=checkpoints,
        selection_checkpoints=selection_checkpoints,
        seed=arguments.seed,
    )
    _write_json(output_dir / "config.json", config)

    started_at = datetime.now(timezone.utc)
    start_time = time.perf_counter()

    print(f"Writing results to {output_dir}", flush=True)
    print(
        "Configuration: "
        f"R={arguments.n_replications:,}, "
        f"N={arguments.n_observations:,}, "
        f"alpha={PR_EXPONENT}, "
        f"selection checkpoints={selection_checkpoints.tolist()}, "
        f"seed={arguments.seed}",
        flush=True,
    )

    raw_results = run_experiment(
        n_replications=arguments.n_replications,
        n_observations=arguments.n_observations,
        checkpoints=checkpoints,
        seed=arguments.seed,
    )
    ranking_rows = _save_results(
        output_dir=output_dir,
        raw_results=raw_results,
        selection_checkpoints=selection_checkpoints,
    )

    finished_at = datetime.now(timezone.utc)
    elapsed_seconds = time.perf_counter() - start_time
    batch_success = np.asarray(raw_results["batch_success"], dtype=bool)
    recommended = ranking_rows[0]

    metadata = {
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "batch_fit_attempts": int(batch_success.size),
        "batch_fit_failures": int(np.count_nonzero(~batch_success)),
        "recommended_coefficient": recommended["coefficient"],
        "recommended_multiplier": recommended["coefficient_multiplier"],
        "recommended_selection_score": recommended["selection_score"],
        "recommendation_requires_diagnostic_review": True,
        "output_files": OUTPUT_FILENAMES,
    }
    _write_json(output_dir / "run_metadata.json", metadata)

    print(
        "Minimum-score candidate: "
        f"c={recommended['coefficient']:.6g} "
        f"(x{recommended['coefficient_multiplier']:.2f}), "
        f"score={recommended['selection_score']:.4f}.",
        flush=True,
    )
    print(
        "Review coefficient_ranking.csv and the checkpoint summaries before "
        "locking the coefficient.",
        flush=True,
    )
    print(
        f"Finished in {elapsed_seconds:.1f} seconds; "
        f"batch failures: {metadata['batch_fit_failures']}/"
        f"{metadata['batch_fit_attempts']}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
