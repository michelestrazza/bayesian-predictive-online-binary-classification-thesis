"""Run a small number of very long OGD trajectories.

The experiment is designed to study the pathwise convergence of the OGD
estimator over a much longer horizon than the main Monte Carlo validation.
It records three independent trajectories on a logarithmic checkpoint grid,
without storing every iterate or holding the complete dataset in memory.

For each replication, the script:

1. generates logistic-regression observations in manageable chunks;
2. continues the same OGD recursion across chunks, using the absolute
   iteration number in the learning-rate sequence;
3. records beta_n at logarithmically spaced checkpoints;
4. computes signed, absolute, Euclidean, and square-root-n-scaled errors;
5. saves raw arrays, a plotting-ready long-format table, a small summary,
   and a reproducibility configuration.

The average signed error across only three trajectories is useful as a
pathwise diagnostic, but it is not a precise Monte Carlo estimate of bias.

Run from the repository root with:

    python -m experiments.run_long_path_convergence

Outputs are written to:

    results/long_path_convergence/
        long_path_raw.npz
        long_path_paths.csv
        long_path_summary.csv
        config.json
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.ogd import default_learning_rate, run_ogd
from src.simulation import (
    STANDARD_UNIFORM_BOUND,
    generate_logistic_dataset,
)


# =====================================================================
# Repository paths
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "long_path_convergence"

RAW_RESULTS_FILE = RESULTS_DIR / "long_path_raw.npz"
PATHS_FILE = RESULTS_DIR / "long_path_paths.csv"
SUMMARY_FILE = RESULTS_DIR / "long_path_summary.csv"
CONFIG_FILE = RESULTS_DIR / "config.json"


# =====================================================================
# Experiment configuration
# =====================================================================

# True logistic-regression parameter, consistent with the theoretical
# validation experiment.
BETA_STAR = np.array(
    [0.0, 1.0],
    dtype=float,
)

# Common OGD initial value.
BETA_INIT = np.zeros_like(BETA_STAR)

# Number of independent long trajectories.
N_REPLICATIONS = 3

# Length of each trajectory. Increase this value if an even longer horizon
# is required; memory use is controlled by CHUNK_SIZE rather than N_MAX.
N_MAX = 10_000_000

# Number of observations processed in each in-memory block.
CHUNK_SIZE = 250_000

# Requested number of logarithmically spaced saved points. Rounding and
# removal of duplicates may make the final number slightly smaller.
N_PATH_CHECKPOINTS = 400

# Master seed used to generate independent replication seeds.
BASE_SEED = 2_025

COEFFICIENT_NAMES = [
    "intercept",
    "slope",
]


# =====================================================================
# Derived configuration and validation
# =====================================================================

DIMENSION = BETA_STAR.size

if len(COEFFICIENT_NAMES) != DIMENSION:
    raise ValueError(
        "COEFFICIENT_NAMES must have one entry for each coefficient."
    )

if N_REPLICATIONS < 1:
    raise ValueError("N_REPLICATIONS must be at least 1.")

if N_MAX < 1:
    raise ValueError("N_MAX must be at least 1.")

if CHUNK_SIZE < 1:
    raise ValueError("CHUNK_SIZE must be at least 1.")

if N_PATH_CHECKPOINTS < 2:
    raise ValueError("N_PATH_CHECKPOINTS must be at least 2.")


def build_path_checkpoints() -> np.ndarray:
    """Build the logarithmic sample-size grid used to store each path."""
    checkpoints = np.unique(
        np.rint(
            np.geomspace(
                1,
                N_MAX,
                num=N_PATH_CHECKPOINTS,
            )
        ).astype(np.int64)
    )

    if checkpoints[0] != 1:
        checkpoints = np.insert(checkpoints, 0, 1)

    if checkpoints[-1] != N_MAX:
        checkpoints = np.append(checkpoints, N_MAX)

    return checkpoints


PATH_CHECKPOINTS = build_path_checkpoints()
N_SAVED_CHECKPOINTS = PATH_CHECKPOINTS.size


# =====================================================================
# Long-path simulation
# =====================================================================

def run_one_long_path(
    seed: int,
    replication_number: int,
) -> tuple[np.ndarray, float]:
    """Run one OGD trajectory and retain only requested checkpoints.

    ``run_ogd`` numbers iterations locally from one. When it is called on a
    later chunk, the wrapper below shifts the iteration number so the learning
    rate remains gamma_n = 1 / (n log(2)) for the absolute observation index.
    """
    rng = np.random.default_rng(seed)

    beta_at_checkpoints = np.full(
        (N_SAVED_CHECKPOINTS, DIMENSION),
        np.nan,
        dtype=float,
    )

    beta_current = BETA_INIT.copy()
    updates_completed = 0
    start_time = time.perf_counter()

    while updates_completed < N_MAX:
        chunk_start = updates_completed
        chunk_length = min(
            CHUNK_SIZE,
            N_MAX - chunk_start,
        )
        chunk_end = chunk_start + chunk_length

        X_chunk, y_chunk, probabilities = generate_logistic_dataset(
            n=chunk_length,
            beta_star=BETA_STAR,
            rng=rng,
        )

        # The true probabilities are not required after generating y.
        del probabilities

        def absolute_learning_rate(
            local_n: int,
            offset: int = chunk_start,
        ) -> float:
            return default_learning_rate(offset + local_n)

        beta_history = run_ogd(
            X=X_chunk,
            y=y_chunk,
            beta_init=beta_current,
            learning_rate_fn=absolute_learning_rate,
        )

        first_checkpoint_index = int(
            np.searchsorted(
                PATH_CHECKPOINTS,
                chunk_start,
                side="right",
            )
        )
        last_checkpoint_index = int(
            np.searchsorted(
                PATH_CHECKPOINTS,
                chunk_end,
                side="right",
            )
        )

        selected_checkpoints = PATH_CHECKPOINTS[
            first_checkpoint_index:last_checkpoint_index
        ]

        if selected_checkpoints.size > 0:
            local_indices = selected_checkpoints - chunk_start

            beta_at_checkpoints[
                first_checkpoint_index:last_checkpoint_index
            ] = beta_history[local_indices]

        beta_current = beta_history[-1].copy()
        updates_completed = chunk_end

        elapsed = time.perf_counter() - start_time
        fraction_complete = updates_completed / N_MAX
        estimated_total = elapsed / fraction_complete
        estimated_remaining = max(estimated_total - elapsed, 0.0)

        print(
            f"Replication {replication_number}/{N_REPLICATIONS} | "
            f"n={updates_completed:,}/{N_MAX:,} | "
            f"elapsed={elapsed / 60:.1f} min | "
            f"estimated remaining={estimated_remaining / 60:.1f} min"
        )

        del X_chunk, y_chunk, beta_history

    if not np.all(np.isfinite(beta_at_checkpoints)):
        missing = PATH_CHECKPOINTS[
            ~np.all(np.isfinite(beta_at_checkpoints), axis=1)
        ]
        raise RuntimeError(
            "Some path checkpoints were not recorded: "
            f"{missing.tolist()}"
        )

    elapsed_seconds = time.perf_counter() - start_time

    return beta_at_checkpoints, elapsed_seconds


def run_experiment(
    replication_seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all independent long trajectories."""
    beta_paths = np.full(
        (
            N_REPLICATIONS,
            N_SAVED_CHECKPOINTS,
            DIMENSION,
        ),
        np.nan,
        dtype=float,
    )
    elapsed_seconds = np.full(
        N_REPLICATIONS,
        np.nan,
        dtype=float,
    )

    for replication, seed in enumerate(replication_seeds):
        print()
        print("-" * 70)
        print(
            f"Starting replication {replication + 1}/{N_REPLICATIONS} "
            f"with seed {int(seed)}"
        )
        print("-" * 70)

        (
            beta_paths[replication],
            elapsed_seconds[replication],
        ) = run_one_long_path(
            seed=int(seed),
            replication_number=replication + 1,
        )

    return beta_paths, elapsed_seconds


# =====================================================================
# Derived path diagnostics
# =====================================================================

def compute_path_diagnostics(
    beta_paths: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute quantities used to plot convergence and directional error."""
    signed_errors = beta_paths - BETA_STAR[None, None, :]
    absolute_errors = np.abs(signed_errors)
    euclidean_errors = np.linalg.norm(
        signed_errors,
        axis=2,
    )

    sqrt_n = np.sqrt(PATH_CHECKPOINTS.astype(float))
    sqrt_n_scaled_errors = signed_errors * sqrt_n[None, :, None]
    sqrt_n_scaled_euclidean_errors = (
        euclidean_errors * sqrt_n[None, :]
    )

    return {
        "signed_errors": signed_errors,
        "absolute_errors": absolute_errors,
        "euclidean_errors": euclidean_errors,
        "sqrt_n_scaled_errors": sqrt_n_scaled_errors,
        "sqrt_n_scaled_euclidean_errors": (
            sqrt_n_scaled_euclidean_errors
        ),
    }


def build_paths_table(
    beta_paths: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    replication_seeds: np.ndarray,
) -> pd.DataFrame:
    """Build a long-format table containing every stored trajectory."""
    rows: list[dict[str, float | int]] = []

    for replication in range(N_REPLICATIONS):
        for checkpoint_index, n in enumerate(PATH_CHECKPOINTS):
            row: dict[str, float | int] = {
                "replication": replication + 1,
                "seed": int(replication_seeds[replication]),
                "n": int(n),
                "euclidean_error": float(
                    diagnostics["euclidean_errors"][
                        replication,
                        checkpoint_index,
                    ]
                ),
                "sqrt_n_scaled_euclidean_error": float(
                    diagnostics["sqrt_n_scaled_euclidean_errors"]
                    [replication, checkpoint_index]
                ),
            }

            for coefficient_index, name in enumerate(COEFFICIENT_NAMES):
                row[f"beta_{name}"] = float(
                    beta_paths[
                        replication,
                        checkpoint_index,
                        coefficient_index,
                    ]
                )
                row[f"error_{name}"] = float(
                    diagnostics["signed_errors"]
                    [replication, checkpoint_index, coefficient_index]
                )
                row[f"absolute_error_{name}"] = float(
                    diagnostics["absolute_errors"]
                    [replication, checkpoint_index, coefficient_index]
                )
                row[f"sqrt_n_scaled_error_{name}"] = float(
                    diagnostics["sqrt_n_scaled_errors"]
                    [replication, checkpoint_index, coefficient_index]
                )

            rows.append(row)

    return pd.DataFrame(rows)


def build_summary_table(
    beta_paths: np.ndarray,
    diagnostics: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Summarize the three paths at each saved checkpoint.

    The mean signed errors are deliberately named ``three_path_mean_error``
    rather than ``bias`` because three replications do not provide a precise
    Monte Carlo estimate of the expectation defining statistical bias.
    """
    rows: list[dict[str, float | int]] = []

    for checkpoint_index, n in enumerate(PATH_CHECKPOINTS):
        euclidean_errors = diagnostics["euclidean_errors"][
            :,
            checkpoint_index,
        ]

        row: dict[str, float | int] = {
            "n": int(n),
            "mean_euclidean_error": float(
                np.mean(euclidean_errors)
            ),
            "median_euclidean_error": float(
                np.median(euclidean_errors)
            ),
            "root_mean_squared_euclidean_error": float(
                np.sqrt(np.mean(np.square(euclidean_errors)))
            ),
        }

        for coefficient_index, name in enumerate(COEFFICIENT_NAMES):
            coefficient_estimates = beta_paths[
                :,
                checkpoint_index,
                coefficient_index,
            ]
            coefficient_errors = diagnostics["signed_errors"]
            coefficient_errors = coefficient_errors[
                :,
                checkpoint_index,
                coefficient_index,
            ]

            mean_error = float(np.mean(coefficient_errors))

            row[f"mean_beta_{name}"] = float(
                np.mean(coefficient_estimates)
            )
            row[f"three_path_mean_error_{name}"] = mean_error
            row[f"absolute_three_path_mean_error_{name}"] = abs(
                mean_error
            )
            row[f"mean_absolute_error_{name}"] = float(
                np.mean(np.abs(coefficient_errors))
            )
            row[f"rmse_{name}"] = float(
                np.sqrt(np.mean(np.square(coefficient_errors)))
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =====================================================================
# Saving and validation
# =====================================================================

def validate_results(
    beta_paths: np.ndarray,
    diagnostics: dict[str, np.ndarray],
) -> None:
    """Check the outputs before writing experiment files."""
    arrays_to_check = {
        "beta paths": beta_paths,
        **diagnostics,
    }

    for name, values in arrays_to_check.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Nonfinite values were found in {name}.")

    if not np.array_equal(
        PATH_CHECKPOINTS,
        np.unique(PATH_CHECKPOINTS),
    ):
        raise RuntimeError("Path checkpoints are not unique and sorted.")

    if PATH_CHECKPOINTS[-1] != N_MAX:
        raise RuntimeError("The final OGD iterate was not requested.")


def save_raw_results(
    beta_paths: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    replication_seeds: np.ndarray,
    elapsed_seconds: np.ndarray,
) -> None:
    """Save all arrays needed for later analysis and plotting."""
    np.savez_compressed(
        RAW_RESULTS_FILE,
        beta_star=BETA_STAR,
        beta_init=BETA_INIT,
        checkpoints=PATH_CHECKPOINTS,
        replication_seeds=replication_seeds,
        n_replications=np.array(N_REPLICATIONS),
        n_max=np.array(N_MAX),
        chunk_size=np.array(CHUNK_SIZE),
        beta_paths=beta_paths,
        signed_errors=diagnostics["signed_errors"],
        absolute_errors=diagnostics["absolute_errors"],
        euclidean_errors=diagnostics["euclidean_errors"],
        sqrt_n_scaled_errors=diagnostics["sqrt_n_scaled_errors"],
        sqrt_n_scaled_euclidean_errors=(
            diagnostics["sqrt_n_scaled_euclidean_errors"]
        ),
        elapsed_seconds=elapsed_seconds,
    )


def save_config(
    replication_seeds: np.ndarray,
    elapsed_seconds: np.ndarray,
) -> None:
    """Save a human-readable and reproducible experiment configuration."""
    config = {
        "experiment": "long_path_convergence",
        "research_question": (
            "How do a few OGD trajectories behave over a very long horizon, "
            "how quickly do their errors shrink, and do persistent signed "
            "errors remain visible?"
        ),
        "beta_star": BETA_STAR.tolist(),
        "beta_init": BETA_INIT.tolist(),
        "dimension": DIMENSION,
        "coefficient_names": COEFFICIENT_NAMES,
        "n_max": N_MAX,
        "n_replications": N_REPLICATIONS,
        "chunk_size": CHUNK_SIZE,
        "base_seed": BASE_SEED,
        "replication_seeds": replication_seeds.tolist(),
        "learning_rate": "1 / (n * log(2))",
        "checkpoint_grid": {
            "type": "logarithmic",
            "requested_number": N_PATH_CHECKPOINTS,
            "actual_number": N_SAVED_CHECKPOINTS,
            "first": int(PATH_CHECKPOINTS[0]),
            "last": int(PATH_CHECKPOINTS[-1]),
        },
        "covariate_distribution": {
            "name": "standardized_uniform",
            "lower_bound": -float(STANDARD_UNIFORM_BOUND),
            "upper_bound": float(STANDARD_UNIFORM_BOUND),
            "mean": 0.0,
            "variance": 1.0,
        },
        "intercept_included": True,
        "stored_diagnostics": [
            "beta paths",
            "signed coefficient errors",
            "absolute coefficient errors",
            "Euclidean parameter error",
            "sqrt(n)-scaled coefficient errors",
            "sqrt(n)-scaled Euclidean error",
        ],
        "interpretation_note": (
            "The mean signed error across three paths is a descriptive "
            "pathwise diagnostic, not a precise Monte Carlo estimate of bias."
        ),
        "elapsed_seconds_by_replication": elapsed_seconds.tolist(),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    with CONFIG_FILE.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    """Run and save the long-path convergence experiment."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 70)
    print("LONG-PATH OGD CONVERGENCE EXPERIMENT")
    print("=" * 70)
    print(f"beta_star: {BETA_STAR}")
    print(f"beta_init: {BETA_INIT}")
    print(f"Number of trajectories: {N_REPLICATIONS}")
    print(f"Length of each trajectory: {N_MAX:,}")
    print(f"Chunk size: {CHUNK_SIZE:,}")
    print(f"Saved checkpoints: {N_SAVED_CHECKPOINTS}")

    master_rng = np.random.default_rng(BASE_SEED)
    replication_seeds = master_rng.integers(
        low=0,
        high=np.iinfo(np.int64).max,
        size=N_REPLICATIONS,
        dtype=np.int64,
    )

    total_start = time.perf_counter()

    beta_paths, elapsed_seconds = run_experiment(
        replication_seeds=replication_seeds,
    )

    diagnostics = compute_path_diagnostics(beta_paths)

    validate_results(
        beta_paths=beta_paths,
        diagnostics=diagnostics,
    )

    paths_table = build_paths_table(
        beta_paths=beta_paths,
        diagnostics=diagnostics,
        replication_seeds=replication_seeds,
    )
    summary_table = build_summary_table(
        beta_paths=beta_paths,
        diagnostics=diagnostics,
    )

    save_raw_results(
        beta_paths=beta_paths,
        diagnostics=diagnostics,
        replication_seeds=replication_seeds,
        elapsed_seconds=elapsed_seconds,
    )
    paths_table.to_csv(PATHS_FILE, index=False)
    summary_table.to_csv(SUMMARY_FILE, index=False)
    save_config(
        replication_seeds=replication_seeds,
        elapsed_seconds=elapsed_seconds,
    )

    total_elapsed = time.perf_counter() - total_start

    print()
    print("=" * 70)
    print("FINAL STORED ESTIMATES")
    print("=" * 70)

    for replication in range(N_REPLICATIONS):
        final_beta = beta_paths[replication, -1]
        final_error = diagnostics["signed_errors"][replication, -1]

        print(
            f"Replication {replication + 1}: "
            f"beta_n={final_beta}, error={final_error}"
        )

    print()
    print("Files saved:")
    print(RAW_RESULTS_FILE.relative_to(ROOT))
    print(PATHS_FILE.relative_to(ROOT))
    print(SUMMARY_FILE.relative_to(ROOT))
    print(CONFIG_FILE.relative_to(ROOT))
    print(f"Total runtime: {total_elapsed / 60:.1f} minutes")
    print("Experiment completed successfully.")
    print()


if __name__ == "__main__":
    main()
