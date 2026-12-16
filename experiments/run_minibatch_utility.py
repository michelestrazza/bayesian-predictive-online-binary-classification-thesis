"""Run the block mini-batch utility experiments.

The script implements the three experiments planned for the thesis:

Experiment A
    Compare mini-batch sizes in terms of parameter estimation, population
    predictive risk, prequential loss, and the batch logistic-MLE benchmark.

Experiment B
    Measure sensitivity to global permutations of the same fixed dataset.

Experiment C
    Measure sensitivity to the seven previously defined initializations.

The data-generating process is fixed throughout:

    beta_star = (0, 1),
    X = (1, Z),  Z ~ Uniform(-sqrt(3), sqrt(3)),
    Y | X ~ Bernoulli(sigmoid(X.T @ beta_star)).

Examples
--------
Run a small pilot of all three experiments:

    python experiments/run_minibatch_utility.py --profile pilot

Run the final experiments using four worker processes:

    python experiments/run_minibatch_utility.py \
        --profile final \
        --n-jobs 4

Run only the order-sensitivity experiment:

    python experiments/run_minibatch_utility.py \
        --profile final \
        --studies B \
        --n-jobs 4

Each execution creates a new timestamped directory under
``results/minibatch_utility``. Raw arrays are saved as compressed ``.npz``
files, summaries as ``.csv`` files, and the complete configuration as JSON.
No covariance-validation experiment is performed in this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray


# Permit ``python experiments/run_minibatch_utility.py`` from the repository
# root while keeping the reusable implementation inside ``src``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.batch import fit_batch_logistic_path  # noqa: E402
from src.minibatch import run_minibatch_ogd  # noqa: E402
from src.ogd import run_ogd, sigmoid  # noqa: E402
from src.simulation import generate_logistic_dataset  # noqa: E402


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
WorkerResult = TypeVar("WorkerResult")


BETA_STAR = np.array([0.0, 1.0], dtype=float)
DEFAULT_BETA_INIT = np.array([0.0, 0.0], dtype=float)
DEFAULT_BATCH_SIZES = (1, 2, 5, 10, 25, 50)
DEFAULT_SEED = 2025
STANDARD_UNIFORM_BOUND = np.sqrt(3.0)

INITIALIZATION_LABELS = (
    "true",
    "near",
    "zero",
    "int",
    "large",
    "sign",
    "joint",
)

INITIALIZATIONS = np.array(
    [
        [0.0, 1.0],
        [0.25, 0.75],
        [0.0, 0.0],
        [2.0, 1.0],
        [0.0, 3.0],
        [0.0, -1.0],
        [1.2, -0.6],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Profile:
    """Default computational sizes for one execution profile."""

    n_observations: int
    checkpoints: tuple[int, ...]
    replications_a: int
    replications_b: int
    replications_c: int
    order_permutations: int


PROFILES = {
    "pilot": Profile(
        n_observations=1_000,
        checkpoints=(50, 100, 250, 500, 1_000),
        replications_a=200,
        replications_b=50,
        replications_c=100,
        order_permutations=10,
    ),
    "final": Profile(
        n_observations=10_000,
        checkpoints=(
            50,
            100,
            250,
            500,
            1_000,
            2_000,
            5_000,
            10_000,
        ),
        replications_a=5_000,
        replications_b=500,
        replications_c=1_000,
        order_permutations=20,
    ),
}


@dataclass(frozen=True)
class StudyAConfig:
    """Picklable configuration supplied to Experiment A workers."""

    n_observations: int
    checkpoints: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    beta_star: tuple[float, ...]
    beta_init: tuple[float, ...]
    risk_quadrature_nodes: int


@dataclass(frozen=True)
class StudyBConfig:
    """Picklable configuration supplied to Experiment B workers."""

    n_observations: int
    batch_sizes: tuple[int, ...]
    beta_star: tuple[float, ...]
    beta_init: tuple[float, ...]
    n_permutations: int


@dataclass(frozen=True)
class StudyCConfig:
    """Picklable configuration supplied to Experiment C workers."""

    n_observations: int
    checkpoints: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    beta_star: tuple[float, ...]
    initializations: tuple[tuple[float, ...], ...]


def _parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run block mini-batch utility Experiments A, B, and C."
    )

    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="pilot",
        help=(
            "Computational profile. The default is the safe pilot; choose "
            "'final' for the thesis-scale Monte Carlo runs."
        ),
    )
    parser.add_argument(
        "--studies",
        nargs="+",
        choices=("A", "B", "C", "a", "b", "c"),
        default=("A", "B", "C"),
        help="Subset of experiments to run. Default: A B C.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Batch-size grid. Default: 1 2 5 10 25 50.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=int,
        default=None,
        help="Observation-count checkpoints. Defaults depend on the profile.",
    )
    parser.add_argument(
        "--n-observations",
        type=int,
        default=None,
        help="Override the profile's maximum sample size.",
    )
    parser.add_argument(
        "--replications-a",
        type=int,
        default=None,
        help="Override the number of Experiment A replications.",
    )
    parser.add_argument(
        "--replications-b",
        type=int,
        default=None,
        help="Override the number of Experiment B datasets.",
    )
    parser.add_argument(
        "--replications-c",
        type=int,
        default=None,
        help="Override the number of Experiment C replications.",
    )
    parser.add_argument(
        "--order-permutations",
        type=int,
        default=None,
        help="Override the number of permutations per Experiment B dataset.",
    )
    parser.add_argument(
        "--risk-quadrature-nodes",
        type=int,
        default=200,
        help="Gauss-Legendre nodes for population predictive risk.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Base random seed. Default: {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of worker processes. Default: 1.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "minibatch_utility",
        help="Root directory below which a timestamped run is created.",
    )

    return parser.parse_args()


def _positive_integer(value: int, name: str) -> int:
    """Validate and return a positive integer."""
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _resolve_configuration(args: argparse.Namespace) -> dict[str, Any]:
    """Combine profile defaults with explicit command-line overrides."""
    profile = PROFILES[args.profile]

    n_observations = _positive_integer(
        args.n_observations
        if args.n_observations is not None
        else profile.n_observations,
        "n_observations",
    )

    raw_batch_sizes = (
        args.batch_sizes
        if args.batch_sizes is not None
        else DEFAULT_BATCH_SIZES
    )
    batch_sizes = tuple(sorted(set(int(value) for value in raw_batch_sizes)))

    if not batch_sizes or any(value < 1 for value in batch_sizes):
        raise ValueError("Every batch size must be a positive integer.")

    if 1 not in batch_sizes:
        raise ValueError("batch_sizes must include B=1 as the OGD baseline.")

    if any(n_observations % value != 0 for value in batch_sizes):
        raise ValueError(
            "n_observations must be divisible by every batch size."
        )

    raw_checkpoints = (
        args.checkpoints
        if args.checkpoints is not None
        else profile.checkpoints
    )
    checkpoints = tuple(int(value) for value in raw_checkpoints)

    if not checkpoints:
        raise ValueError("checkpoints must contain at least one value.")

    if any(value < 1 or value > n_observations for value in checkpoints):
        raise ValueError(
            "Every checkpoint must lie between 1 and n_observations."
        )

    if any(
        checkpoints[index] >= checkpoints[index + 1]
        for index in range(len(checkpoints) - 1)
    ):
        raise ValueError("checkpoints must be strictly increasing.")

    if any(
        checkpoint % batch_size != 0
        for checkpoint in checkpoints
        for batch_size in batch_sizes
    ):
        raise ValueError(
            "Every checkpoint must be divisible by every batch size."
        )

    if checkpoints[-1] != n_observations:
        raise ValueError(
            "The final checkpoint must equal n_observations so every path "
            "is evaluated at the complete sample size."
        )

    studies = tuple(dict.fromkeys(value.upper() for value in args.studies))

    replications_a = _positive_integer(
        args.replications_a
        if args.replications_a is not None
        else profile.replications_a,
        "replications_a",
    )
    replications_b = _positive_integer(
        args.replications_b
        if args.replications_b is not None
        else profile.replications_b,
        "replications_b",
    )
    replications_c = _positive_integer(
        args.replications_c
        if args.replications_c is not None
        else profile.replications_c,
        "replications_c",
    )
    order_permutations = _positive_integer(
        args.order_permutations
        if args.order_permutations is not None
        else profile.order_permutations,
        "order_permutations",
    )

    if order_permutations < 2:
        raise ValueError("order_permutations must be at least 2.")

    risk_quadrature_nodes = _positive_integer(
        args.risk_quadrature_nodes,
        "risk_quadrature_nodes",
    )
    if risk_quadrature_nodes < 2:
        raise ValueError("risk_quadrature_nodes must be at least 2.")

    n_jobs = _positive_integer(args.n_jobs, "n_jobs")

    if args.seed < 0:
        raise ValueError("seed must be nonnegative.")

    return {
        "profile": args.profile,
        "studies": studies,
        "n_observations": n_observations,
        "checkpoints": checkpoints,
        "batch_sizes": batch_sizes,
        "replications_a": replications_a,
        "replications_b": replications_b,
        "replications_c": replications_c,
        "order_permutations": order_permutations,
        "risk_quadrature_nodes": risk_quadrature_nodes,
        "seed": int(args.seed),
        "n_jobs": n_jobs,
        "output_root": Path(args.output_root),
    }


def _create_run_directory(
    output_root: Path,
    profile: str,
    seed: int,
) -> Path:
    """Create a new non-overwriting output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_directory = output_root / f"{profile}_seed{seed}_{timestamp}"
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def _replication_seeds(
    base_seed: int,
    study_code: int,
    n_replications: int,
) -> NDArray[np.uint64]:
    """Create reproducible independent replication seeds."""
    seed_sequence = np.random.SeedSequence([base_seed, study_code])
    children = seed_sequence.spawn(n_replications)

    return np.asarray(
        [
            child.generate_state(1, dtype=np.uint64)[0]
            for child in children
        ],
        dtype=np.uint64,
    )


def _checkpoint_estimates(
    beta_history: FloatArray,
    checkpoints: Sequence[int],
    batch_size: int,
) -> FloatArray:
    """Select block-history rows corresponding to observation checkpoints."""
    indices = np.asarray(checkpoints, dtype=np.int64) // batch_size
    return np.asarray(beta_history[indices], dtype=float)


def _prequential_average_loss(
    X: FloatArray,
    y: NDArray[np.int64],
    beta_history: FloatArray,
    batch_size: int,
    checkpoints: Sequence[int],
) -> FloatArray:
    """Compute cumulative prequential logistic loss at checkpoints."""
    parameters_used_for_prediction = np.repeat(
        beta_history[:-1],
        repeats=batch_size,
        axis=0,
    )

    if parameters_used_for_prediction.shape != X.shape:
        raise RuntimeError(
            "The expanded block history is incompatible with the dataset."
        )

    linear_predictors = np.einsum(
        "nd,nd->n",
        X,
        parameters_used_for_prediction,
    )
    losses = (
        np.logaddexp(0.0, linear_predictors)
        - y * linear_predictors
    )
    cumulative_losses = np.cumsum(losses)
    checkpoint_array = np.asarray(checkpoints, dtype=np.int64)

    return (
        cumulative_losses[checkpoint_array - 1]
        / checkpoint_array
    )


@lru_cache(maxsize=None)
def _quadrature_rule(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Return cached quadrature covariates and expectation weights."""
    nodes, weights = leggauss(n_nodes)
    covariates = STANDARD_UNIFORM_BOUND * nodes
    expectation_weights = weights / 2.0
    return covariates, expectation_weights


def _population_excess_risk(
    beta_estimates: FloatArray,
    beta_star: FloatArray,
    n_nodes: int,
) -> FloatArray:
    """Compute population logistic excess risk by numerical quadrature.

    Rows containing nonfinite coefficient estimates are returned as ``NaN``
    without being passed to the numerical loss calculation. This occurs, for
    example, when a batch-MLE fit is explicitly marked unsuccessful and is
    excluded from the benchmark summaries.
    """
    estimates = np.asarray(beta_estimates, dtype=float)
    beta_star_array = np.asarray(beta_star, dtype=float)

    if estimates.ndim != 2 or estimates.shape[1] != 2:
        raise ValueError(
            "Population risk currently requires estimates with shape (K, 2)."
        )

    if beta_star_array.shape != (2,) or not np.all(
        np.isfinite(beta_star_array)
    ):
        raise ValueError("beta_star must contain two finite coefficients.")

    finite_rows = np.all(np.isfinite(estimates), axis=1)
    excess_risks = np.full(estimates.shape[0], np.nan, dtype=float)

    if not np.any(finite_rows):
        return excess_risks

    finite_estimates = estimates[finite_rows]
    covariates, weights = _quadrature_rule(n_nodes)

    true_linear_predictors = (
        beta_star_array[0]
        + beta_star_array[1] * covariates
    )
    true_probabilities = np.asarray(
        sigmoid(true_linear_predictors),
        dtype=float,
    )

    estimated_linear_predictors = (
        finite_estimates[:, 0, None]
        + finite_estimates[:, 1, None] * covariates[None, :]
    )
    estimated_losses = (
        np.logaddexp(0.0, estimated_linear_predictors)
        - true_probabilities[None, :] * estimated_linear_predictors
    )
    estimated_risks = estimated_losses @ weights

    true_losses = (
        np.logaddexp(0.0, true_linear_predictors)
        - true_probabilities * true_linear_predictors
    )
    true_risk = float(true_losses @ weights)

    excess_risks[finite_rows] = estimated_risks - true_risk
    return excess_risks


def _study_a_worker(
    task: tuple[int, StudyAConfig],
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    BoolArray,
    FloatArray,
]:
    """Run one paired Monte Carlo replication for Experiment A."""
    seed, config = task
    rng = np.random.default_rng(seed)
    beta_star = np.asarray(config.beta_star, dtype=float)
    beta_init = np.asarray(config.beta_init, dtype=float)
    checkpoints = np.asarray(config.checkpoints, dtype=np.int64)

    X, y, _ = generate_logistic_dataset(
        n=config.n_observations,
        beta_star=beta_star,
        rng=rng,
    )

    n_batch_sizes = len(config.batch_sizes)
    n_checkpoints = len(config.checkpoints)
    dimension = beta_star.size

    estimates = np.empty(
        (n_batch_sizes, n_checkpoints, dimension),
        dtype=float,
    )
    prequential_losses = np.empty(
        (n_batch_sizes, n_checkpoints),
        dtype=float,
    )
    excess_risks = np.empty(
        (n_batch_sizes, n_checkpoints),
        dtype=float,
    )
    runtimes = np.empty(n_batch_sizes, dtype=float)

    for batch_index, batch_size in enumerate(config.batch_sizes):
        start_time = time.perf_counter()
        history = run_minibatch_ogd(
            X=X,
            y=y,
            batch_size=batch_size,
            beta_init=beta_init,
        )
        runtimes[batch_index] = time.perf_counter() - start_time

        checkpoint_values = _checkpoint_estimates(
            beta_history=history,
            checkpoints=config.checkpoints,
            batch_size=batch_size,
        )
        estimates[batch_index] = checkpoint_values
        prequential_losses[batch_index] = _prequential_average_loss(
            X=X,
            y=y,
            beta_history=history,
            batch_size=batch_size,
            checkpoints=config.checkpoints,
        )
        excess_risks[batch_index] = _population_excess_risk(
            beta_estimates=checkpoint_values,
            beta_star=beta_star,
            n_nodes=config.risk_quadrature_nodes,
        )

    batch_result = fit_batch_logistic_path(
        X=X,
        y=y,
        checkpoints=checkpoints,
        beta_init=beta_init,
    )
    batch_estimates = np.asarray(batch_result.beta_hats, dtype=float)
    batch_success = np.asarray(batch_result.success, dtype=bool)

    batch_risk_input = batch_estimates.copy()
    batch_risk_input[~batch_success] = np.nan
    batch_excess_risk = _population_excess_risk(
        beta_estimates=batch_risk_input,
        beta_star=beta_star,
        n_nodes=config.risk_quadrature_nodes,
    )

    return (
        estimates,
        prequential_losses,
        excess_risks,
        runtimes,
        batch_estimates,
        batch_success,
        batch_excess_risk,
    )


def _study_b_worker(
    task: tuple[int, StudyBConfig],
) -> FloatArray:
    """Run one fixed-dataset permutation replication for Experiment B."""
    seed, config = task
    rng = np.random.default_rng(seed)
    beta_star = np.asarray(config.beta_star, dtype=float)
    beta_init = np.asarray(config.beta_init, dtype=float)

    X, y, _ = generate_logistic_dataset(
        n=config.n_observations,
        beta_star=beta_star,
        rng=rng,
    )

    final_estimates = np.empty(
        (
            config.n_permutations,
            len(config.batch_sizes),
            beta_star.size,
        ),
        dtype=float,
    )

    for permutation_index in range(config.n_permutations):
        permutation = rng.permutation(config.n_observations)
        X_permuted = X[permutation]
        y_permuted = y[permutation]

        for batch_index, batch_size in enumerate(config.batch_sizes):
            history = run_minibatch_ogd(
                X=X_permuted,
                y=y_permuted,
                batch_size=batch_size,
                beta_init=beta_init,
            )
            final_estimates[permutation_index, batch_index] = history[-1]

    return final_estimates


def _study_c_worker(
    task: tuple[int, StudyCConfig],
) -> FloatArray:
    """Run one paired initialization replication for Experiment C."""
    seed, config = task
    rng = np.random.default_rng(seed)
    beta_star = np.asarray(config.beta_star, dtype=float)
    initializations = np.asarray(config.initializations, dtype=float)

    X, y, _ = generate_logistic_dataset(
        n=config.n_observations,
        beta_star=beta_star,
        rng=rng,
    )

    estimates = np.empty(
        (
            len(config.batch_sizes),
            initializations.shape[0],
            len(config.checkpoints),
            beta_star.size,
        ),
        dtype=float,
    )

    for batch_index, batch_size in enumerate(config.batch_sizes):
        for initialization_index, beta_init in enumerate(initializations):
            history = run_minibatch_ogd(
                X=X,
                y=y,
                batch_size=batch_size,
                beta_init=beta_init,
            )
            estimates[batch_index, initialization_index] = (
                _checkpoint_estimates(
                    beta_history=history,
                    checkpoints=config.checkpoints,
                    batch_size=batch_size,
                )
            )

    return estimates


def _run_worker_tasks(
    worker: Callable[[Any], WorkerResult],
    tasks: Sequence[Any],
    n_jobs: int,
    label: str,
) -> Iterable[WorkerResult]:
    """Run worker tasks serially or with a process pool, with progress."""
    total = len(tasks)
    progress_interval = max(1, total // 20)

    if n_jobs == 1:
        iterator = map(worker, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=n_jobs)
        iterator = executor.map(worker, tasks, chunksize=1)

    try:
        for completed, result in enumerate(iterator, start=1):
            if completed == 1 or completed % progress_interval == 0:
                print(
                    f"[{label}] completed {completed:,}/{total:,}",
                    flush=True,
                )
            yield result
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write a nonempty list of dictionaries to CSV."""
    if not rows:
        raise ValueError("Cannot write an empty CSV summary.")

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, content: dict[str, Any]) -> None:
    """Write a dictionary as indented JSON."""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2)


def _require_shape(
    name: str,
    array: NDArray[Any],
    expected_shape: tuple[int, ...],
) -> None:
    """Raise when an experiment array has an unexpected shape."""
    if array.shape != expected_shape:
        raise RuntimeError(
            f"{name} has shape {array.shape}; expected {expected_shape}."
        )


def _require_finite(name: str, array: NDArray[Any]) -> None:
    """Raise when an experiment array contains NaN or infinity."""
    if not np.all(np.isfinite(array)):
        invalid_count = int(
            np.size(array)
            - np.count_nonzero(np.isfinite(array))
        )
        raise RuntimeError(
            f"{name} contains {invalid_count} nonfinite value(s)."
        )


def _require_nonnegative(
    name: str,
    array: FloatArray,
    *,
    tolerance: float = 0.0,
) -> None:
    """Raise when an array contains values below a numerical tolerance."""
    if np.size(array) == 0:
        raise RuntimeError(f"{name} is empty.")

    minimum = float(np.min(array))
    if minimum < -tolerance:
        raise RuntimeError(
            f"{name} contains a negative value ({minimum}) below the "
            f"allowed tolerance ({tolerance})."
        )


def _require_output_files(paths: Sequence[Path]) -> None:
    """Raise when a requested result file is missing or empty."""
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"Expected output file was not created: {path}")
        if path.stat().st_size == 0:
            raise RuntimeError(f"Output file is empty: {path}")


def _mean_confidence_interval(
    values: FloatArray,
) -> tuple[float, float, float, int]:
    """Return mean, normal 95% interval, and finite sample count."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    n_values = finite_values.size

    if n_values == 0:
        return np.nan, np.nan, np.nan, 0

    mean_value = float(np.mean(finite_values))

    if n_values == 1:
        return mean_value, np.nan, np.nan, 1

    standard_error = float(
        np.std(finite_values, ddof=1)
        / np.sqrt(n_values)
    )
    margin = 1.96 * standard_error
    return mean_value, mean_value - margin, mean_value + margin, n_values


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return a ratio, or NaN when the denominator is invalid."""
    if not np.isfinite(denominator) or denominator == 0.0:
        return np.nan
    return float(numerator / denominator)


def _run_study_a(
    config: dict[str, Any],
    run_directory: Path,
) -> None:
    """Run, save, and summarize Experiment A."""
    print("\nStarting Experiment A: estimation and prediction.", flush=True)

    n_replications = config["replications_a"]
    batch_sizes = np.asarray(config["batch_sizes"], dtype=np.int64)
    checkpoints = np.asarray(config["checkpoints"], dtype=np.int64)
    n_batch_sizes = batch_sizes.size
    n_checkpoints = checkpoints.size
    dimension = BETA_STAR.size

    seeds = _replication_seeds(
        base_seed=config["seed"],
        study_code=101,
        n_replications=n_replications,
    )
    worker_config = StudyAConfig(
        n_observations=config["n_observations"],
        checkpoints=tuple(int(value) for value in checkpoints),
        batch_sizes=tuple(int(value) for value in batch_sizes),
        beta_star=tuple(float(value) for value in BETA_STAR),
        beta_init=tuple(float(value) for value in DEFAULT_BETA_INIT),
        risk_quadrature_nodes=config["risk_quadrature_nodes"],
    )
    tasks = [(int(seed), worker_config) for seed in seeds]

    estimates = np.empty(
        (
            n_replications,
            n_batch_sizes,
            n_checkpoints,
            dimension,
        ),
        dtype=float,
    )
    prequential_losses = np.empty(
        (n_replications, n_batch_sizes, n_checkpoints),
        dtype=float,
    )
    excess_risks = np.empty_like(prequential_losses)
    runtimes = np.empty((n_replications, n_batch_sizes), dtype=float)
    batch_estimates = np.empty(
        (n_replications, n_checkpoints, dimension),
        dtype=float,
    )
    batch_success = np.empty(
        (n_replications, n_checkpoints),
        dtype=bool,
    )
    batch_excess_risks = np.empty(
        (n_replications, n_checkpoints),
        dtype=float,
    )

    start_time = time.perf_counter()
    results = _run_worker_tasks(
        worker=_study_a_worker,
        tasks=tasks,
        n_jobs=config["n_jobs"],
        label="Experiment A",
    )

    for replication, result in enumerate(results):
        (
            estimates[replication],
            prequential_losses[replication],
            excess_risks[replication],
            runtimes[replication],
            batch_estimates[replication],
            batch_success[replication],
            batch_excess_risks[replication],
        ) = result

    total_runtime = time.perf_counter() - start_time

    _require_shape(
        "Experiment A mini-batch estimates",
        estimates,
        (
            n_replications,
            n_batch_sizes,
            n_checkpoints,
            dimension,
        ),
    )
    _require_shape(
        "Experiment A prequential losses",
        prequential_losses,
        (n_replications, n_batch_sizes, n_checkpoints),
    )
    _require_shape(
        "Experiment A population excess risks",
        excess_risks,
        (n_replications, n_batch_sizes, n_checkpoints),
    )
    _require_shape(
        "Experiment A batch-MLE estimates",
        batch_estimates,
        (n_replications, n_checkpoints, dimension),
    )
    _require_shape(
        "Experiment A batch-MLE success indicators",
        batch_success,
        (n_replications, n_checkpoints),
    )

    _require_finite("Experiment A mini-batch estimates", estimates)
    _require_finite("Experiment A prequential losses", prequential_losses)
    _require_finite("Experiment A population excess risks", excess_risks)
    _require_finite("Experiment A algorithm runtimes", runtimes)
    _require_nonnegative(
        "Experiment A prequential losses",
        prequential_losses,
        tolerance=1e-14,
    )
    _require_nonnegative(
        "Experiment A population excess risks",
        excess_risks,
        tolerance=1e-12,
    )

    successful_batch_estimates = batch_estimates[batch_success]
    successful_batch_risks = batch_excess_risks[batch_success]
    _require_finite(
        "Successful Experiment A batch-MLE estimates",
        successful_batch_estimates,
    )
    _require_finite(
        "Successful Experiment A batch-MLE excess risks",
        successful_batch_risks,
    )
    _require_nonnegative(
        "Successful Experiment A batch-MLE excess risks",
        successful_batch_risks,
        tolerance=1e-12,
    )

    if not np.all(np.isnan(batch_excess_risks[~batch_success])):
        raise RuntimeError(
            "Unsuccessful batch-MLE fits must have NaN excess risk."
        )

    batch_success_counts = np.sum(batch_success, axis=0)
    minimum_required_successes = min(2, n_replications)
    if np.any(batch_success_counts < minimum_required_successes):
        problematic = checkpoints[
            batch_success_counts < minimum_required_successes
        ]
        raise RuntimeError(
            "Too few successful batch-MLE benchmark fits at checkpoint(s): "
            f"{problematic.tolist()}."
        )

    raw_output_path = run_directory / "experiment_a_raw.npz"
    np.savez_compressed(
        raw_output_path,
        beta_star=BETA_STAR,
        beta_init=DEFAULT_BETA_INIT,
        batch_sizes=batch_sizes,
        checkpoints=checkpoints,
        replication_seeds=seeds,
        minibatch_estimates=estimates,
        prequential_average_losses=prequential_losses,
        population_excess_risks=excess_risks,
        algorithm_runtimes_seconds=runtimes,
        batch_mle_estimates=batch_estimates,
        batch_mle_success=batch_success,
        batch_mle_excess_risks=batch_excess_risks,
        total_runtime_seconds=np.array(total_runtime),
    )

    errors = estimates - BETA_STAR[None, None, None, :]
    coefficient_bias = np.mean(errors, axis=0)
    coefficient_sd = np.std(estimates, axis=0, ddof=1)
    coefficient_rmse = np.sqrt(np.mean(errors**2, axis=0))
    joint_squared_errors = np.sum(errors**2, axis=-1)
    joint_mse = np.mean(joint_squared_errors, axis=0)

    masked_batch_estimates = np.where(
        batch_success[..., None],
        batch_estimates,
        np.nan,
    )
    batch_errors = masked_batch_estimates - BETA_STAR[None, None, :]
    batch_bias = np.nanmean(batch_errors, axis=0)
    batch_sd = np.nanstd(masked_batch_estimates, axis=0, ddof=1)
    batch_rmse = np.sqrt(np.nanmean(batch_errors**2, axis=0))
    batch_joint_mse = np.nanmean(
        np.sum(batch_errors**2, axis=-1),
        axis=0,
    )

    baseline_index = int(np.flatnonzero(batch_sizes == 1)[0])
    coefficient_rows: list[dict[str, Any]] = []
    joint_rows: list[dict[str, Any]] = []
    batch_success_rows: list[dict[str, Any]] = []

    for batch_index, batch_size in enumerate(batch_sizes):
        for checkpoint_index, checkpoint in enumerate(checkpoints):
            for coefficient in range(dimension):
                coefficient_rows.append(
                    {
                        "method": f"minibatch_B{int(batch_size)}",
                        "batch_size": int(batch_size),
                        "n": int(checkpoint),
                        "coefficient": coefficient,
                        "bias": coefficient_bias[
                            batch_index,
                            checkpoint_index,
                            coefficient,
                        ],
                        "sd": coefficient_sd[
                            batch_index,
                            checkpoint_index,
                            coefficient,
                        ],
                        "rmse": coefficient_rmse[
                            batch_index,
                            checkpoint_index,
                            coefficient,
                        ],
                        "replications": n_replications,
                    }
                )

            paired_mse_difference = (
                joint_squared_errors[:, batch_index, checkpoint_index]
                - joint_squared_errors[:, baseline_index, checkpoint_index]
            )
            (
                paired_mse_mean,
                paired_mse_lower,
                paired_mse_upper,
                _,
            ) = _mean_confidence_interval(paired_mse_difference)

            paired_loss_difference = (
                prequential_losses[:, batch_index, checkpoint_index]
                - prequential_losses[:, baseline_index, checkpoint_index]
            )
            (
                paired_loss_mean,
                paired_loss_lower,
                paired_loss_upper,
                _,
            ) = _mean_confidence_interval(paired_loss_difference)

            current_mse = float(joint_mse[batch_index, checkpoint_index])
            baseline_mse = float(
                joint_mse[baseline_index, checkpoint_index]
            )
            current_batch_mse = float(batch_joint_mse[checkpoint_index])

            joint_rows.append(
                {
                    "batch_size": int(batch_size),
                    "n": int(checkpoint),
                    "joint_mse": current_mse,
                    "mse_ratio_to_B1": _safe_ratio(
                        current_mse,
                        baseline_mse,
                    ),
                    "mse_ratio_to_batch_mle": _safe_ratio(
                        current_mse,
                        current_batch_mse,
                    ),
                    "mean_population_excess_risk": float(
                        np.mean(
                            excess_risks[:, batch_index, checkpoint_index]
                        )
                    ),
                    "mean_prequential_loss": float(
                        np.mean(
                            prequential_losses[
                                :, batch_index, checkpoint_index
                            ]
                        )
                    ),
                    "paired_mse_difference_vs_B1": paired_mse_mean,
                    "paired_mse_ci_lower": paired_mse_lower,
                    "paired_mse_ci_upper": paired_mse_upper,
                    "probability_lower_squared_error_than_B1": float(
                        np.mean(paired_mse_difference < 0.0)
                    ),
                    "paired_prequential_difference_vs_B1": paired_loss_mean,
                    "paired_prequential_ci_lower": paired_loss_lower,
                    "paired_prequential_ci_upper": paired_loss_upper,
                    "mean_full_path_runtime_seconds": float(
                        np.mean(runtimes[:, batch_index])
                    ),
                    "replications": n_replications,
                }
            )

    for checkpoint_index, checkpoint in enumerate(checkpoints):
        successes = int(batch_success_counts[checkpoint_index])
        failures = n_replications - successes
        batch_success_rows.append(
            {
                "n": int(checkpoint),
                "successful_fits": successes,
                "failed_fits": failures,
                "total_fits": n_replications,
                "success_rate": successes / n_replications,
            }
        )

        for coefficient in range(dimension):
            coefficient_rows.append(
                {
                    "method": "batch_mle",
                    "batch_size": "",
                    "n": int(checkpoint),
                    "coefficient": coefficient,
                    "bias": batch_bias[checkpoint_index, coefficient],
                    "sd": batch_sd[checkpoint_index, coefficient],
                    "rmse": batch_rmse[checkpoint_index, coefficient],
                    "replications": int(
                        np.sum(batch_success[:, checkpoint_index])
                    ),
                }
            )

    coefficient_output_path = (
        run_directory / "experiment_a_coefficients.csv"
    )
    joint_output_path = run_directory / "experiment_a_joint.csv"
    batch_success_output_path = (
        run_directory / "experiment_a_batch_mle_success.csv"
    )
    checks_output_path = run_directory / "experiment_a_checks.json"

    _write_csv(coefficient_output_path, coefficient_rows)
    _write_csv(joint_output_path, joint_rows)
    _write_csv(batch_success_output_path, batch_success_rows)

    total_batch_fits = int(batch_success.size)
    total_batch_successes = int(np.sum(batch_success))
    total_batch_failures = total_batch_fits - total_batch_successes
    check_report = {
        "status": "passed",
        "array_shapes_valid": True,
        "minibatch_estimates_finite": True,
        "prequential_losses_finite_and_nonnegative": True,
        "population_excess_risks_finite_and_nonnegative": True,
        "batch_mle_total_fits": total_batch_fits,
        "batch_mle_successful_fits": total_batch_successes,
        "batch_mle_failed_fits": total_batch_failures,
        "batch_mle_success_rate": (
            total_batch_successes / total_batch_fits
        ),
        "batch_mle_failures_excluded_from_benchmark_summaries": True,
        "batch_mle_success_by_checkpoint": batch_success_rows,
    }
    _write_json(checks_output_path, check_report)
    _require_output_files(
        (
            raw_output_path,
            coefficient_output_path,
            joint_output_path,
            batch_success_output_path,
            checks_output_path,
        )
    )

    print("Experiment A checks passed:", flush=True)
    print("  - all mini-batch outputs are finite", flush=True)
    print("  - losses and excess risks are valid", flush=True)
    print(
        "  - batch MLE fits: "
        f"{total_batch_successes:,}/{total_batch_fits:,} successful",
        flush=True,
    )
    if total_batch_failures > 0:
        print(
            "  - failed batch-MLE fits were excluded from benchmark "
            "summaries; see experiment_a_batch_mle_success.csv",
            flush=True,
        )
    print("  - raw and summary files were written successfully", flush=True)

    print(
        f"Experiment A finished in {total_runtime:.1f} seconds.",
        flush=True,
    )


def _run_study_b(
    config: dict[str, Any],
    run_directory: Path,
) -> None:
    """Run, save, and summarize Experiment B."""
    print("\nStarting Experiment B: order sensitivity.", flush=True)

    n_replications = config["replications_b"]
    n_permutations = config["order_permutations"]
    batch_sizes = np.asarray(config["batch_sizes"], dtype=np.int64)
    dimension = BETA_STAR.size

    seeds = _replication_seeds(
        base_seed=config["seed"],
        study_code=202,
        n_replications=n_replications,
    )
    worker_config = StudyBConfig(
        n_observations=config["n_observations"],
        batch_sizes=tuple(int(value) for value in batch_sizes),
        beta_star=tuple(float(value) for value in BETA_STAR),
        beta_init=tuple(float(value) for value in DEFAULT_BETA_INIT),
        n_permutations=n_permutations,
    )
    tasks = [(int(seed), worker_config) for seed in seeds]

    final_estimates = np.empty(
        (
            n_replications,
            n_permutations,
            batch_sizes.size,
            dimension,
        ),
        dtype=float,
    )

    start_time = time.perf_counter()
    results = _run_worker_tasks(
        worker=_study_b_worker,
        tasks=tasks,
        n_jobs=config["n_jobs"],
        label="Experiment B",
    )
    for replication, result in enumerate(results):
        final_estimates[replication] = result

    total_runtime = time.perf_counter() - start_time

    permutation_means = np.mean(final_estimates, axis=1)
    centered = final_estimates - permutation_means[:, None, :, :]
    order_dispersion = np.mean(np.sum(centered**2, axis=-1), axis=1)
    coefficient_order_sd = np.std(final_estimates, axis=1, ddof=1)

    _require_shape(
        "Experiment B final estimates",
        final_estimates,
        (
            n_replications,
            n_permutations,
            batch_sizes.size,
            dimension,
        ),
    )
    _require_shape(
        "Experiment B order dispersion",
        order_dispersion,
        (n_replications, batch_sizes.size),
    )
    _require_shape(
        "Experiment B coefficient order SD",
        coefficient_order_sd,
        (n_replications, batch_sizes.size, dimension),
    )
    _require_finite("Experiment B final estimates", final_estimates)
    _require_finite("Experiment B order dispersion", order_dispersion)
    _require_finite(
        "Experiment B coefficient order SD",
        coefficient_order_sd,
    )
    _require_nonnegative(
        "Experiment B order dispersion",
        order_dispersion,
        tolerance=1e-14,
    )

    raw_output_path = run_directory / "experiment_b_raw.npz"
    np.savez_compressed(
        raw_output_path,
        beta_star=BETA_STAR,
        beta_init=DEFAULT_BETA_INIT,
        batch_sizes=batch_sizes,
        n_observations=np.array(config["n_observations"]),
        n_permutations=np.array(n_permutations),
        replication_seeds=seeds,
        final_estimates=final_estimates,
        permutation_means=permutation_means,
        order_dispersion=order_dispersion,
        coefficient_order_sd=coefficient_order_sd,
        total_runtime_seconds=np.array(total_runtime),
    )

    baseline_index = int(np.flatnonzero(batch_sizes == 1)[0])
    baseline_median = float(
        np.median(order_dispersion[:, baseline_index])
    )
    squared_errors = np.sum(
        (final_estimates - BETA_STAR[None, None, None, :]) ** 2,
        axis=-1,
    )

    rows: list[dict[str, Any]] = []
    for batch_index, batch_size in enumerate(batch_sizes):
        current_dispersion = order_dispersion[:, batch_index]
        rows.append(
            {
                "batch_size": int(batch_size),
                "n": config["n_observations"],
                "datasets": n_replications,
                "permutations_per_dataset": n_permutations,
                "mean_order_dispersion": float(
                    np.mean(current_dispersion)
                ),
                "median_order_dispersion": float(
                    np.median(current_dispersion)
                ),
                "order_dispersion_q10": float(
                    np.quantile(current_dispersion, 0.10)
                ),
                "order_dispersion_q90": float(
                    np.quantile(current_dispersion, 0.90)
                ),
                "median_dispersion_ratio_to_B1": _safe_ratio(
                    float(np.median(current_dispersion)),
                    baseline_median,
                ),
                "mean_order_sd_intercept": float(
                    np.mean(coefficient_order_sd[:, batch_index, 0])
                ),
                "mean_order_sd_slope": float(
                    np.mean(coefficient_order_sd[:, batch_index, 1])
                ),
                "mean_squared_error_across_orders": float(
                    np.mean(squared_errors[:, :, batch_index])
                ),
            }
        )

    summary_output_path = run_directory / "experiment_b_summary.csv"
    checks_output_path = run_directory / "experiment_b_checks.json"
    _write_csv(summary_output_path, rows)
    _write_json(
        checks_output_path,
        {
            "status": "passed",
            "array_shapes_valid": True,
            "final_estimates_finite": True,
            "order_dispersion_finite_and_nonnegative": True,
            "datasets": n_replications,
            "permutations_per_dataset": n_permutations,
            "within_block_invariance_checked_before_run": True,
        },
    )
    _require_output_files(
        (raw_output_path, summary_output_path, checks_output_path)
    )

    print("Experiment B checks passed:", flush=True)
    print("  - all final estimates are finite", flush=True)
    print("  - order-dispersion measures are valid", flush=True)
    print("  - raw and summary files were written successfully", flush=True)

    print(
        f"Experiment B finished in {total_runtime:.1f} seconds.",
        flush=True,
    )


def _initialization_diameter(estimates: FloatArray) -> FloatArray:
    """Compute maximum pairwise distance across initializations.

    ``estimates`` must have shape ``(R, B, I, K, d)``. The returned array has
    shape ``(R, B, K)``.
    """
    values = np.transpose(estimates, axes=(0, 1, 3, 2, 4))
    pairwise_differences = (
        values[..., :, None, :]
        - values[..., None, :, :]
    )
    pairwise_distances = np.linalg.norm(pairwise_differences, axis=-1)
    return np.max(pairwise_distances, axis=(-2, -1))


def _run_study_c(
    config: dict[str, Any],
    run_directory: Path,
) -> None:
    """Run, save, and summarize Experiment C."""
    print("\nStarting Experiment C: initialization sensitivity.", flush=True)

    n_replications = config["replications_c"]
    batch_sizes = np.asarray(config["batch_sizes"], dtype=np.int64)
    checkpoints = np.asarray(config["checkpoints"], dtype=np.int64)

    seeds = _replication_seeds(
        base_seed=config["seed"],
        study_code=303,
        n_replications=n_replications,
    )
    worker_config = StudyCConfig(
        n_observations=config["n_observations"],
        checkpoints=tuple(int(value) for value in checkpoints),
        batch_sizes=tuple(int(value) for value in batch_sizes),
        beta_star=tuple(float(value) for value in BETA_STAR),
        initializations=tuple(
            tuple(float(value) for value in initialization)
            for initialization in INITIALIZATIONS
        ),
    )
    tasks = [(int(seed), worker_config) for seed in seeds]

    estimates = np.empty(
        (
            n_replications,
            batch_sizes.size,
            INITIALIZATIONS.shape[0],
            checkpoints.size,
            BETA_STAR.size,
        ),
        dtype=float,
    )

    start_time = time.perf_counter()
    results = _run_worker_tasks(
        worker=_study_c_worker,
        tasks=tasks,
        n_jobs=config["n_jobs"],
        label="Experiment C",
    )
    for replication, result in enumerate(results):
        estimates[replication] = result

    total_runtime = time.perf_counter() - start_time
    diameters = _initialization_diameter(estimates)

    _require_shape(
        "Experiment C estimates",
        estimates,
        (
            n_replications,
            batch_sizes.size,
            INITIALIZATIONS.shape[0],
            checkpoints.size,
            BETA_STAR.size,
        ),
    )
    _require_shape(
        "Experiment C initialization diameters",
        diameters,
        (n_replications, batch_sizes.size, checkpoints.size),
    )
    _require_finite("Experiment C estimates", estimates)
    _require_finite("Experiment C initialization diameters", diameters)
    _require_nonnegative(
        "Experiment C initialization diameters",
        diameters,
        tolerance=1e-14,
    )

    raw_output_path = run_directory / "experiment_c_raw.npz"
    np.savez_compressed(
        raw_output_path,
        beta_star=BETA_STAR,
        initialization_labels=np.asarray(INITIALIZATION_LABELS),
        initializations=INITIALIZATIONS,
        batch_sizes=batch_sizes,
        checkpoints=checkpoints,
        replication_seeds=seeds,
        estimates=estimates,
        initialization_diameters=diameters,
        total_runtime_seconds=np.array(total_runtime),
    )

    baseline_index = int(np.flatnonzero(batch_sizes == 1)[0])
    diameter_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []

    for batch_index, batch_size in enumerate(batch_sizes):
        for checkpoint_index, checkpoint in enumerate(checkpoints):
            current_diameters = diameters[:, batch_index, checkpoint_index]
            baseline_median = float(
                np.median(diameters[:, baseline_index, checkpoint_index])
            )

            diameter_rows.append(
                {
                    "batch_size": int(batch_size),
                    "n": int(checkpoint),
                    "mean_initialization_diameter": float(
                        np.mean(current_diameters)
                    ),
                    "median_initialization_diameter": float(
                        np.median(current_diameters)
                    ),
                    "diameter_q10": float(
                        np.quantile(current_diameters, 0.10)
                    ),
                    "diameter_q90": float(
                        np.quantile(current_diameters, 0.90)
                    ),
                    "median_diameter_ratio_to_B1": _safe_ratio(
                        float(np.median(current_diameters)),
                        baseline_median,
                    ),
                    "replications": n_replications,
                }
            )

            for initialization_index, label in enumerate(
                INITIALIZATION_LABELS
            ):
                current_estimates = estimates[
                    :,
                    batch_index,
                    initialization_index,
                    checkpoint_index,
                    :,
                ]
                current_errors = current_estimates - BETA_STAR

                for coefficient in range(BETA_STAR.size):
                    coefficient_rows.append(
                        {
                            "batch_size": int(batch_size),
                            "n": int(checkpoint),
                            "initialization": label,
                            "coefficient": coefficient,
                            "bias": float(
                                np.mean(current_errors[:, coefficient])
                            ),
                            "sd": float(
                                np.std(
                                    current_estimates[:, coefficient],
                                    ddof=1,
                                )
                            ),
                            "rmse": float(
                                np.sqrt(
                                    np.mean(
                                        current_errors[:, coefficient] ** 2
                                    )
                                )
                            ),
                            "replications": n_replications,
                        }
                    )

    diameter_output_path = run_directory / "experiment_c_diameters.csv"
    coefficient_output_path = (
        run_directory / "experiment_c_coefficients.csv"
    )
    checks_output_path = run_directory / "experiment_c_checks.json"

    _write_csv(diameter_output_path, diameter_rows)
    _write_csv(coefficient_output_path, coefficient_rows)
    _write_json(
        checks_output_path,
        {
            "status": "passed",
            "array_shapes_valid": True,
            "estimates_finite": True,
            "initialization_diameters_finite_and_nonnegative": True,
            "replications": n_replications,
            "initialization_count": len(INITIALIZATION_LABELS),
        },
    )
    _require_output_files(
        (
            raw_output_path,
            diameter_output_path,
            coefficient_output_path,
            checks_output_path,
        )
    )

    print("Experiment C checks passed:", flush=True)
    print("  - all coefficient estimates are finite", flush=True)
    print("  - initialization diameters are valid", flush=True)
    print("  - raw and summary files were written successfully", flush=True)

    print(
        f"Experiment C finished in {total_runtime:.1f} seconds.",
        flush=True,
    )


def _validate_minibatch_implementation() -> None:
    """Run inexpensive invariance checks before the Monte Carlo experiments."""
    rng = np.random.default_rng(91_337)
    X, y, _ = generate_logistic_dataset(
        n=100,
        beta_star=BETA_STAR,
        rng=rng,
    )
    beta_init = np.array([0.25, -0.50], dtype=float)

    ogd_history = run_ogd(X=X, y=y, beta_init=beta_init)
    batch_one_history = run_minibatch_ogd(
        X=X,
        y=y,
        batch_size=1,
        beta_init=beta_init,
    )
    if not np.array_equal(ogd_history, batch_one_history):
        raise RuntimeError("B=1 does not exactly reproduce run_ogd.")

    batch_size = 5
    original_history = run_minibatch_ogd(
        X=X,
        y=y,
        batch_size=batch_size,
        beta_init=beta_init,
    )
    within_block_permutation = np.concatenate(
        [
            np.arange(start, start + batch_size)[::-1]
            for start in range(0, X.shape[0], batch_size)
        ]
    )
    permuted_history = run_minibatch_ogd(
        X=X[within_block_permutation],
        y=y[within_block_permutation],
        batch_size=batch_size,
        beta_init=beta_init,
    )
    if not np.allclose(
        original_history,
        permuted_history,
        rtol=1e-13,
        atol=1e-13,
    ):
        raise RuntimeError(
            "The implementation is not invariant to within-block order."
        )


def _write_run_configuration(
    config: dict[str, Any],
    run_directory: Path,
) -> None:
    """Write a JSON record sufficient to reproduce the execution."""
    serializable_config = {
        key: (
            str(value)
            if isinstance(value, Path)
            else list(value)
            if isinstance(value, tuple)
            else value
        )
        for key, value in config.items()
    }
    if config["output_root"].is_relative_to(PROJECT_ROOT):
        serializable_config["output_root"] = str(
            config["output_root"].relative_to(PROJECT_ROOT)
        )
    serializable_config.update(
        {
            "beta_star": BETA_STAR.tolist(),
            "default_beta_init": DEFAULT_BETA_INIT.tolist(),
            "initialization_labels": list(INITIALIZATION_LABELS),
            "initializations": INITIALIZATIONS.tolist(),
            "command": sys.argv,
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "cpu_count": os.cpu_count(),
            "minibatch_update": (
                "theta_k = theta_(k-1) + "
                "[1 / (k * B * log(2))] * sum_block score_i(theta_(k-1))"
            ),
            "covariance_validation_included": False,
        }
    )

    with (run_directory / "configuration.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(serializable_config, stream, indent=2)


def main() -> None:
    """Run the requested experiments."""
    args = _parse_arguments()
    config = _resolve_configuration(args)
    run_directory = _create_run_directory(
        output_root=config["output_root"],
        profile=config["profile"],
        seed=config["seed"],
    )
    _write_run_configuration(config, run_directory)

    print("Mini-batch utility experiments", flush=True)
    print(f"Profile: {config['profile']}", flush=True)
    print(f"Studies: {', '.join(config['studies'])}", flush=True)
    print(f"Batch sizes: {config['batch_sizes']}", flush=True)
    print(f"Observations: {config['n_observations']:,}", flush=True)
    print(f"Worker processes: {config['n_jobs']}", flush=True)
    print(f"Output: {run_directory}", flush=True)

    _validate_minibatch_implementation()
    print("Implementation checks passed.", flush=True)

    total_start = time.perf_counter()

    if "A" in config["studies"]:
        _run_study_a(config=config, run_directory=run_directory)

    if "B" in config["studies"]:
        _run_study_b(config=config, run_directory=run_directory)

    if "C" in config["studies"]:
        _run_study_c(config=config, run_directory=run_directory)

    total_runtime = time.perf_counter() - total_start
    completion = {
        "status": "completed_and_validated",
        "studies": list(config["studies"]),
        "total_runtime_seconds": total_runtime,
        "study_check_files": [
            f"experiment_{study.lower()}_checks.json"
            for study in config["studies"]
        ],
    }
    with (run_directory / "completion.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(completion, stream, indent=2)

    print(
        f"\nAll requested experiments finished in {total_runtime:.1f} seconds.",
        flush=True,
    )
    print(f"Results saved in: {run_directory}", flush=True)


if __name__ == "__main__":
    main()
