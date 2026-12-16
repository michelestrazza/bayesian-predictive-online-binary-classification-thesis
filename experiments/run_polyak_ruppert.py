"""Run the Polyak--Ruppert averaging experiment.

The experiment has two linked parts.

1. Estimation comparison from the zero initialization:
   - the final iterate from the thesis learning rate;
   - the average of that same trajectory (a naive averaging benchmark);
   - properly averaged trajectories with polynomial learning rates;
   - the batch logistic maximum-likelihood estimator.
2. Initialization sensitivity for the baseline estimator, its naive average,
   and the primary Polyak--Ruppert specification.

Within each Monte Carlo replication, every method and initialization uses the
same simulated dataset.  This paired design makes differences between methods
much less noisy than comparisons based on independent datasets.

The script deliberately contains no plotting code.  It writes raw checkpoint
estimates and compact CSV summaries for later analysis in a notebook.

Run from the project root, for example:

    python experiments/run_polyak_ruppert.py

For a quick end-to-end check:

    python experiments/run_polyak_ruppert.py \
        --n-replications 5 \
        --n-observations 250 \
        --output-dir results/polyak_ruppert_smoke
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


EXPERIMENT_NAME = "polyak_ruppert"

# Main Monte Carlo configuration.  Command-line arguments may override the
# run size, sample size, seed, and output directory without changing the file.
DEFAULT_N_REPLICATIONS = 2_000
DEFAULT_N_OBSERVATIONS = 10_000
DEFAULT_SEED = 20_260_903
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / EXPERIMENT_NAME

BETA_STAR = np.array([0.0, 1.0], dtype=float)
COEFFICIENT_NAMES = ("intercept", "slope")

BASE_CHECKPOINTS = np.array(
    [50, 100, 250, 500, 1_000, 2_000, 5_000, 10_000],
    dtype=np.int64,
)

# Proper Polyak--Ruppert specifications: gamma_n = c / n**alpha and averaging
# over beta_1, ..., beta_n.  Alpha=0.75 is the primary specification; the two
# other exponents are deliberately limited robustness checks.
PR_EXPONENTS = (0.60, 0.75, 0.90)
PRIMARY_PR_EXPONENT = 0.75
PR_COEFFICIENT = 2.0 / np.log(2.0)
PR_OFFSET = 0.0
AVERAGING_START = 1

INITIALIZATIONS: dict[str, NDArray[np.float64]] = {
    "true": np.array([0.0, 1.0], dtype=float),
    "near": np.array([0.25, 0.75], dtype=float),
    "zero": np.array([0.0, 0.0], dtype=float),
    "intercept": np.array([2.0, 1.0], dtype=float),
    "large_slope": np.array([0.0, 3.0], dtype=float),
    "wrong_sign": np.array([0.0, -1.0], dtype=float),
    "joint": np.array([1.2, -0.6], dtype=float),
}

ESTIMATION_METHODS = (
    "baseline_raw",
    "baseline_average",
    "pr_alpha_0.60_average",
    "pr_alpha_0.75_average",
    "pr_alpha_0.90_average",
    "batch_mle",
)

INITIALIZATION_METHODS = (
    "baseline_raw",
    "baseline_average",
    "pr_alpha_0.75_average",
)

OUTPUT_FILENAMES = (
    "config.json",
    "checkpoint_estimates.npz",
    "estimation_summary.csv",
    "initialization_summary.csv",
    "initialization_diameter_summary.csv",
    "run_metadata.json",
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the paired Polyak--Ruppert Monte Carlo experiment."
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
        help=f"Master random seed (default: {DEFAULT_SEED}).",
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
        help="Allow this script to replace its known output files.",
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
    """Return standard checkpoints not exceeding the requested sample size."""
    checkpoints = BASE_CHECKPOINTS[BASE_CHECKPOINTS <= n_observations]

    # This also makes small smoke tests useful and always records the final
    # estimator even when n_observations is not one of the standard values.
    if checkpoints.size == 0 or checkpoints[-1] != n_observations:
        checkpoints = np.append(checkpoints, n_observations)

    return np.asarray(checkpoints, dtype=np.int64)


def _prepare_output_directory(
    output_dir: Path,
    overwrite: bool,
) -> Path:
    """Create the output directory and guard against accidental replacement."""
    resolved = output_dir.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)

    existing_outputs = [
        resolved / filename
        for filename in OUTPUT_FILENAMES
        if (resolved / filename).exists()
    ]

    if existing_outputs and not overwrite:
        existing_names = ", ".join(path.name for path in existing_outputs)
        raise FileExistsError(
            f"Output files already exist in {resolved}: {existing_names}. "
            "Choose another --output-dir or pass --overwrite."
        )

    return resolved


def _method_name_for_exponent(exponent: float) -> str:
    return f"pr_alpha_{exponent:.2f}_average"


def _json_ready(value: Any) -> Any:
    """Convert NumPy and path objects into JSON-serializable values."""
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


def _estimation_summary_rows(
    estimates: NDArray[np.float64],
    method_names: Sequence[str],
    checkpoints: NDArray[np.int64],
) -> list[dict[str, Any]]:
    """Summarize coefficient and joint estimation error by checkpoint."""
    rows: list[dict[str, Any]] = []

    for method_index, method_name in enumerate(method_names):
        for checkpoint_index, checkpoint in enumerate(checkpoints):
            values = estimates[:, method_index, checkpoint_index, :]
            valid_vectors = np.all(np.isfinite(values), axis=1)
            valid_values = values[valid_vectors]

            if valid_values.shape[0] == 0:
                mean_estimate = np.full(BETA_STAR.shape, np.nan)
                bias = np.full(BETA_STAR.shape, np.nan)
                rmse = np.full(BETA_STAR.shape, np.nan)
                standard_deviation = np.full(BETA_STAR.shape, np.nan)
                parameter_rmse = float("nan")
            else:
                errors = valid_values - BETA_STAR
                mean_estimate = np.mean(valid_values, axis=0)
                bias = np.mean(errors, axis=0)
                rmse = np.sqrt(np.mean(errors**2, axis=0))
                standard_deviation = np.array(
                    [
                        _sample_standard_deviation(valid_values[:, index])
                        for index in range(valid_values.shape[1])
                    ]
                )
                parameter_rmse = float(
                    np.sqrt(np.mean(np.sum(errors**2, axis=1)))
                )

            row: dict[str, Any] = {
                "method": method_name,
                "checkpoint": int(checkpoint),
                "n_valid": int(valid_values.shape[0]),
                "parameter_rmse": parameter_rmse,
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
                    rmse[coefficient_index]
                )
                row[f"sd_{coefficient_name}"] = float(
                    standard_deviation[coefficient_index]
                )

            rows.append(row)

    return rows


def _initialization_summary_rows(
    estimates: NDArray[np.float64],
    method_names: Sequence[str],
    initialization_names: Sequence[str],
    checkpoints: NDArray[np.int64],
) -> list[dict[str, Any]]:
    """Summarize estimation error and distance from the true-start path."""
    reference_index = initialization_names.index("true")
    rows: list[dict[str, Any]] = []

    for method_index, method_name in enumerate(method_names):
        for initialization_index, initialization_name in enumerate(
            initialization_names
        ):
            for checkpoint_index, checkpoint in enumerate(checkpoints):
                values = estimates[
                    :, method_index, initialization_index, checkpoint_index, :
                ]
                reference_values = estimates[
                    :, method_index, reference_index, checkpoint_index, :
                ]
                valid = np.all(np.isfinite(values), axis=1) & np.all(
                    np.isfinite(reference_values), axis=1
                )
                valid_values = values[valid]
                valid_reference = reference_values[valid]

                if valid_values.shape[0] == 0:
                    parameter_rmse = float("nan")
                    median_separation = float("nan")
                    separation_p10 = float("nan")
                    separation_p90 = float("nan")
                else:
                    errors = valid_values - BETA_STAR
                    separations = np.linalg.norm(
                        valid_values - valid_reference,
                        axis=1,
                    )
                    parameter_rmse = float(
                        np.sqrt(np.mean(np.sum(errors**2, axis=1)))
                    )
                    median_separation = float(np.median(separations))
                    separation_p10, separation_p90 = np.quantile(
                        separations,
                        [0.10, 0.90],
                    )

                rows.append(
                    {
                        "method": method_name,
                        "initialization": initialization_name,
                        "checkpoint": int(checkpoint),
                        "n_valid": int(valid_values.shape[0]),
                        "parameter_rmse": parameter_rmse,
                        "median_separation_from_true_start": (
                            median_separation
                        ),
                        "separation_p10": float(separation_p10),
                        "separation_p90": float(separation_p90),
                    }
                )

    return rows


def _diameter_summary_rows(
    estimates: NDArray[np.float64],
    method_names: Sequence[str],
    checkpoints: NDArray[np.int64],
) -> list[dict[str, Any]]:
    """Summarize the maximum pairwise distance across initializations."""
    rows: list[dict[str, Any]] = []

    for method_index, method_name in enumerate(method_names):
        for checkpoint_index, checkpoint in enumerate(checkpoints):
            values = estimates[:, method_index, :, checkpoint_index, :]
            valid = np.all(np.isfinite(values), axis=(1, 2))
            valid_values = values[valid]

            if valid_values.shape[0] == 0:
                median_diameter = float("nan")
                diameter_p10 = float("nan")
                diameter_p90 = float("nan")
            else:
                pairwise_differences = (
                    valid_values[:, :, np.newaxis, :]
                    - valid_values[:, np.newaxis, :, :]
                )
                pairwise_distances = np.linalg.norm(
                    pairwise_differences,
                    axis=-1,
                )
                diameters = np.max(pairwise_distances, axis=(1, 2))
                median_diameter = float(np.median(diameters))
                diameter_p10, diameter_p90 = np.quantile(
                    diameters,
                    [0.10, 0.90],
                )

            rows.append(
                {
                    "method": method_name,
                    "checkpoint": int(checkpoint),
                    "n_valid": int(valid_values.shape[0]),
                    "median_diameter": median_diameter,
                    "diameter_p10": float(diameter_p10),
                    "diameter_p90": float(diameter_p90),
                }
            )

    return rows


def _build_config(
    n_replications: int,
    n_observations: int,
    checkpoints: NDArray[np.int64],
    seed: int,
) -> dict[str, Any]:
    return {
        "experiment_name": EXPERIMENT_NAME,
        "design": "paired Monte Carlo comparisons within replication",
        "n_replications": n_replications,
        "n_observations": n_observations,
        "checkpoints": checkpoints,
        "seed": seed,
        "beta_star": BETA_STAR,
        "coefficient_names": COEFFICIENT_NAMES,
        "data_generating_process": {
            "model": "binary logistic regression",
            "intercept_column": True,
            "nonintercept_covariates": "Uniform(-sqrt(3), sqrt(3))",
        },
        "baseline_learning_rate": "1 / (n * log(2))",
        "polyak_ruppert": {
            "learning_rate": "coefficient / (n + offset)^exponent",
            "coefficient": PR_COEFFICIENT,
            "offset": PR_OFFSET,
            "exponents": PR_EXPONENTS,
            "primary_exponent": PRIMARY_PR_EXPONENT,
            "averaging_start": AVERAGING_START,
            "averaging_definition": "mean of beta_k for k=averaging_start,...,n",
        },
        "estimation_methods": ESTIMATION_METHODS,
        "initialization_methods": INITIALIZATION_METHODS,
        "initializations": INITIALIZATIONS,
        "initialization_reference": "true",
        "batch_fit": {
            "estimator": "unpenalized logistic maximum likelihood",
            "algorithm": "L-BFGS-B with warm starts across checkpoints",
            "failed_fits_in_raw_output": "estimate stored as NaN",
        },
    }


def run_experiment(
    n_replications: int,
    n_observations: int,
    checkpoints: NDArray[np.int64],
    seed: int,
) -> dict[str, NDArray[Any]]:
    """Run all paired simulations and return raw checkpoint outputs."""
    n_checkpoints = checkpoints.size
    n_parameters = BETA_STAR.size
    initialization_names = tuple(INITIALIZATIONS)

    estimation_method_index = {
        name: index for index, name in enumerate(ESTIMATION_METHODS)
    }
    initialization_method_index = {
        name: index for index, name in enumerate(INITIALIZATION_METHODS)
    }
    initialization_index = {
        name: index for index, name in enumerate(initialization_names)
    }

    estimation_estimates = np.full(
        (
            n_replications,
            len(ESTIMATION_METHODS),
            n_checkpoints,
            n_parameters,
        ),
        np.nan,
        dtype=float,
    )
    initialization_estimates = np.full(
        (
            n_replications,
            len(INITIALIZATION_METHODS),
            len(initialization_names),
            n_checkpoints,
            n_parameters,
        ),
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

    pr_learning_rates = {
        exponent: make_polynomial_learning_rate(
            coefficient=PR_COEFFICIENT,
            exponent=exponent,
            offset=PR_OFFSET,
        )
        for exponent in PR_EXPONENTS
    }

    replication_seed_sequences = np.random.SeedSequence(seed).spawn(
        n_replications
    )
    progress_interval = max(1, n_replications // 20)

    for replication, replication_seed in enumerate(
        replication_seed_sequences
    ):
        rng = np.random.default_rng(replication_seed)
        X, y, _ = generate_logistic_dataset(
            n=n_observations,
            beta_star=BETA_STAR,
            rng=rng,
        )

        # The baseline and primary PR paths are both required for every
        # initialization.  The zero-start paths are simultaneously reused in
        # the main estimation comparison.
        for initialization_name, beta_init in INITIALIZATIONS.items():
            current_initialization_index = initialization_index[
                initialization_name
            ]

            baseline_history = run_ogd(
                X=X,
                y=y,
                beta_init=beta_init,
                learning_rate_fn=default_learning_rate,
            )
            baseline_average = compute_iterate_average(
                beta_history=baseline_history,
                averaging_start=AVERAGING_START,
            )

            baseline_at_checkpoints = baseline_history[checkpoints]
            baseline_average_at_checkpoints = baseline_average[checkpoints]

            initialization_estimates[
                replication,
                initialization_method_index["baseline_raw"],
                current_initialization_index,
            ] = baseline_at_checkpoints
            initialization_estimates[
                replication,
                initialization_method_index["baseline_average"],
                current_initialization_index,
            ] = baseline_average_at_checkpoints

            primary_pr_history = run_ogd(
                X=X,
                y=y,
                beta_init=beta_init,
                learning_rate_fn=pr_learning_rates[PRIMARY_PR_EXPONENT],
            )
            primary_pr_average = compute_iterate_average(
                beta_history=primary_pr_history,
                averaging_start=AVERAGING_START,
            )
            primary_pr_at_checkpoints = primary_pr_average[checkpoints]

            primary_method_name = _method_name_for_exponent(
                PRIMARY_PR_EXPONENT
            )
            initialization_estimates[
                replication,
                initialization_method_index[primary_method_name],
                current_initialization_index,
            ] = primary_pr_at_checkpoints

            if initialization_name == "zero":
                estimation_estimates[
                    replication,
                    estimation_method_index["baseline_raw"],
                ] = baseline_at_checkpoints
                estimation_estimates[
                    replication,
                    estimation_method_index["baseline_average"],
                ] = baseline_average_at_checkpoints
                estimation_estimates[
                    replication,
                    estimation_method_index[primary_method_name],
                ] = primary_pr_at_checkpoints

        # The non-primary exponents are robustness checks only, so they are
        # run from the zero initialization and are not repeated over the full
        # initialization grid.
        zero_initialization = INITIALIZATIONS["zero"]
        for exponent in PR_EXPONENTS:
            if exponent == PRIMARY_PR_EXPONENT:
                continue

            pr_history = run_ogd(
                X=X,
                y=y,
                beta_init=zero_initialization,
                learning_rate_fn=pr_learning_rates[exponent],
            )
            pr_average = compute_iterate_average(
                beta_history=pr_history,
                averaging_start=AVERAGING_START,
            )
            estimation_estimates[
                replication,
                estimation_method_index[_method_name_for_exponent(exponent)],
            ] = pr_average[checkpoints]

        batch_path = fit_batch_logistic_path(
            X=X,
            y=y,
            checkpoints=checkpoints,
            beta_init=np.zeros(n_parameters, dtype=float),
        )
        batch_success[replication] = batch_path.success
        batch_n_iterations[replication] = batch_path.n_iterations
        batch_objective_values[replication] = batch_path.objective_values
        batch_gradient_norms[replication] = batch_path.gradient_norms

        # Failed numerical fits are explicit missing values and therefore do
        # not silently enter the bias or RMSE calculations.
        successful_batch_estimates = batch_path.beta_hats.copy()
        successful_batch_estimates[~batch_path.success] = np.nan
        estimation_estimates[
            replication,
            estimation_method_index["batch_mle"],
        ] = successful_batch_estimates

        completed = replication + 1
        if completed % progress_interval == 0 or completed == n_replications:
            print(
                f"Completed {completed:,}/{n_replications:,} replications",
                flush=True,
            )

    return {
        "checkpoints": checkpoints,
        "beta_star": BETA_STAR,
        "coefficient_names": np.asarray(COEFFICIENT_NAMES),
        "estimation_method_names": np.asarray(ESTIMATION_METHODS),
        "estimation_estimates": estimation_estimates,
        "initialization_method_names": np.asarray(INITIALIZATION_METHODS),
        "initialization_names": np.asarray(initialization_names),
        "initialization_values": np.stack(tuple(INITIALIZATIONS.values())),
        "initialization_estimates": initialization_estimates,
        "batch_success": batch_success,
        "batch_n_iterations": batch_n_iterations,
        "batch_objective_values": batch_objective_values,
        "batch_gradient_norms": batch_gradient_norms,
    }


def _save_results(
    output_dir: Path,
    raw_results: Mapping[str, NDArray[Any]],
) -> None:
    np.savez_compressed(
        output_dir / "checkpoint_estimates.npz",
        **raw_results,
    )

    checkpoints = np.asarray(raw_results["checkpoints"], dtype=np.int64)
    estimation_estimates = np.asarray(
        raw_results["estimation_estimates"],
        dtype=float,
    )
    initialization_estimates = np.asarray(
        raw_results["initialization_estimates"],
        dtype=float,
    )

    estimation_rows = _estimation_summary_rows(
        estimates=estimation_estimates,
        method_names=ESTIMATION_METHODS,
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
        output_dir / "estimation_summary.csv",
        fieldnames=[
            "method",
            "checkpoint",
            "n_valid",
            "parameter_rmse",
            *coefficient_fields,
        ],
        rows=estimation_rows,
    )

    initialization_names = tuple(INITIALIZATIONS)
    initialization_rows = _initialization_summary_rows(
        estimates=initialization_estimates,
        method_names=INITIALIZATION_METHODS,
        initialization_names=initialization_names,
        checkpoints=checkpoints,
    )
    _write_csv(
        output_dir / "initialization_summary.csv",
        fieldnames=[
            "method",
            "initialization",
            "checkpoint",
            "n_valid",
            "parameter_rmse",
            "median_separation_from_true_start",
            "separation_p10",
            "separation_p90",
        ],
        rows=initialization_rows,
    )

    diameter_rows = _diameter_summary_rows(
        estimates=initialization_estimates,
        method_names=INITIALIZATION_METHODS,
        checkpoints=checkpoints,
    )
    _write_csv(
        output_dir / "initialization_diameter_summary.csv",
        fieldnames=[
            "method",
            "checkpoint",
            "n_valid",
            "median_diameter",
            "diameter_p10",
            "diameter_p90",
        ],
        rows=diameter_rows,
    )


def main() -> None:
    arguments = _parse_arguments()
    checkpoints = _make_checkpoints(arguments.n_observations)
    output_dir = _prepare_output_directory(
        output_dir=arguments.output_dir,
        overwrite=arguments.overwrite,
    )

    config = _build_config(
        n_replications=arguments.n_replications,
        n_observations=arguments.n_observations,
        checkpoints=checkpoints,
        seed=arguments.seed,
    )
    _write_json(output_dir / "config.json", config)

    start_time = time.perf_counter()
    started_at = datetime.now(timezone.utc)

    print(f"Writing results to {output_dir}", flush=True)
    print(
        "Configuration: "
        f"R={arguments.n_replications:,}, "
        f"N={arguments.n_observations:,}, "
        f"checkpoints={checkpoints.tolist()}, "
        f"seed={arguments.seed}",
        flush=True,
    )

    raw_results = run_experiment(
        n_replications=arguments.n_replications,
        n_observations=arguments.n_observations,
        checkpoints=checkpoints,
        seed=arguments.seed,
    )
    _save_results(
        output_dir=output_dir,
        raw_results=raw_results,
    )

    finished_at = datetime.now(timezone.utc)
    elapsed_seconds = time.perf_counter() - start_time
    batch_success = np.asarray(raw_results["batch_success"], dtype=bool)

    metadata = {
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "batch_fit_attempts": int(batch_success.size),
        "batch_fit_failures": int(np.count_nonzero(~batch_success)),
        "output_files": OUTPUT_FILENAMES,
    }
    _write_json(output_dir / "run_metadata.json", metadata)

    print(
        f"Finished in {elapsed_seconds:.1f} seconds; "
        f"batch failures: {metadata['batch_fit_failures']}/"
        f"{metadata['batch_fit_attempts']}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
