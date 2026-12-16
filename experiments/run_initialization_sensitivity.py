"""Initialization-sensitivity experiment for online gradient descent.

This script studies how strongly the finite-sample behavior of the OGD
logistic-regression estimator depends on the initial coefficient vector beta_0.

The experiment uses a paired Monte Carlo design:

1. generate one logistic-regression dataset in each Monte Carlo replication;
2. reuse exactly the same dataset and observation order for every initialization;
3. run OGD separately from each initial value;
4. compare estimation error across initializations;
5. compute the maximum initialization-induced separation

       Delta_{r,n}
       = max_{k,l} ||beta_{r,n}^{(k)} - beta_{r,n}^{(l)}||_2;

6. compute the separation of each initialization from the oracle trajectory

       D_{r,n}^{(k)}
       = ||beta_{r,n}^{(k)} - beta_{r,n}^{(oracle)}||_2;

7. run one additional long common-stream experiment to investigate whether
   the trajectories continue to approach each other over a much longer horizon.

The script does not perform inference or compute V_n. The purpose of this
experiment is exclusively to study sensitivity to beta_0.

Pilot outputs are saved in

    results/initialization_sensitivity/pilot/

while final outputs are saved directly in

    results/initialization_sensitivity/

Run from the repository root with

    python -m experiments.run_initialization_sensitivity
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.ogd import run_ogd
from src.simulation import (
    STANDARD_UNIFORM_BOUND,
    generate_logistic_dataset,
)


# =====================================================================
# Repository paths
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_RESULTS_DIR = (
    ROOT
    / "results"
    / "initialization_sensitivity"
)


# =====================================================================
# Pilot / final configuration
# =====================================================================

# Set to True only for small diagnostic runs.
PILOT_MODE = False

PILOT_N_REPLICATIONS = 100
FINAL_N_REPLICATIONS = 2_000

PILOT_N_LONG = 100_000
FINAL_N_LONG = 1_000_000

if PILOT_MODE:
    RESULTS_DIR = (
        BASE_RESULTS_DIR
        / "pilot"
    )

    N_REPLICATIONS = (
        PILOT_N_REPLICATIONS
    )

    N_LONG = PILOT_N_LONG

    PROGRESS_EVERY = 10

else:
    RESULTS_DIR = BASE_RESULTS_DIR

    N_REPLICATIONS = (
        FINAL_N_REPLICATIONS
    )

    N_LONG = FINAL_N_LONG

    PROGRESS_EVERY = 50


RAW_RESULTS_FILE = (
    RESULTS_DIR
    / "monte_carlo_raw.npz"
)

LONG_PATH_FILE = (
    RESULTS_DIR
    / "long_path.npz"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "summary.csv"
)

CONFIG_FILE = (
    RESULTS_DIR
    / "config.json"
)


# =====================================================================
# Main experiment configuration
# =====================================================================

# True logistic-regression parameter.
BETA_STAR = np.array(
    [0.0, 1.0],
    dtype=float,
)

DIMENSION = BETA_STAR.size

COEFFICIENT_NAMES = [
    "intercept",
    "slope",
]

if len(COEFFICIENT_NAMES) != DIMENSION:
    raise ValueError(
        "COEFFICIENT_NAMES must have one entry "
        "for each coefficient."
    )


# ---------------------------------------------------------------------
# Initialization grid
# ---------------------------------------------------------------------
#
# The grid is intentionally structured.
#
# The final four adverse initializations are all exactly distance 2
# from beta_star. This allows us to investigate whether the direction
# of the initialization error matters, rather than simply its magnitude.
#
# beta_star = (0, 1)
#
# wrong_intercept:
#     (2, 1) - (0, 1) = (2, 0)
#
# large_slope:
#     (0, 3) - (0, 1) = (0, 2)
#
# wrong_sign_slope:
#     (0, -1) - (0, 1) = (0, -2)
#
# joint_error:
#     (1.2, -0.6) - (0, 1) = (1.2, -1.6)
#     sqrt(1.2^2 + 1.6^2) = 2

INITIALIZATION_KEYS = np.array(
    [
        "oracle",
        "near",
        "zero",
        "wrong_intercept",
        "large_slope",
        "wrong_sign_slope",
        "joint_error",
    ],
    dtype=str,
)

INITIALIZATION_LABELS = np.array(
    [
        "Oracle",
        "Near",
        "Zero",
        "Wrong intercept",
        "Large slope",
        "Wrong-sign slope",
        "Joint error",
    ],
    dtype=str,
)

INITIALIZATION_VALUES = np.array(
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

N_INITIALIZATIONS = (
    INITIALIZATION_VALUES.shape[0]
)

INITIALIZATION_DISTANCES = (
    np.linalg.norm(
        INITIALIZATION_VALUES
        - BETA_STAR[None, :],
        axis=1,
    )
)

# Locate the oracle initialization explicitly rather than assuming
# that it always remains at position zero in the grid.
ORACLE_MATCHES = np.flatnonzero(
    INITIALIZATION_KEYS == "oracle"
)

if ORACLE_MATCHES.size != 1:
    raise ValueError(
        "Exactly one initialization must have key 'oracle'."
    )

ORACLE_INDEX = int(
    ORACLE_MATCHES[0]
)


# ---------------------------------------------------------------------
# Sample sizes
# ---------------------------------------------------------------------

# Main Monte Carlo horizon.
N_MAX = 10_000

# Number of logarithmically spaced checkpoints used for smooth figures.
N_PLOT_CHECKPOINTS = 40

# Sample sizes that will later be candidates for thesis tables.
TABLE_CHECKPOINTS = np.array(
    [
        50,
        100,
        250,
        500,
        1_000,
        2_000,
        5_000,
        10_000,
    ],
    dtype=np.int64,
)

# Number of checkpoints stored for the separate long-path experiment.
N_LONG_CHECKPOINTS = 120


# ---------------------------------------------------------------------
# Random-number generation
# ---------------------------------------------------------------------

# One master seed controls the entire experiment.
BASE_SEED = 2_025


# =====================================================================
# Validation of initialization design
# =====================================================================

def validate_initialization_grid() -> None:
    """Check that the initialization grid matches the intended design."""

    if INITIALIZATION_VALUES.ndim != 2:
        raise ValueError(
            "INITIALIZATION_VALUES must be two-dimensional."
        )

    if (
        INITIALIZATION_VALUES.shape[1]
        != DIMENSION
    ):
        raise ValueError(
            "Every initialization must have the same "
            "dimension as BETA_STAR."
        )

    if (
        INITIALIZATION_KEYS.size
        != N_INITIALIZATIONS
    ):
        raise ValueError(
            "INITIALIZATION_KEYS must contain one entry "
            "per initialization."
        )

    if (
        INITIALIZATION_LABELS.size
        != N_INITIALIZATIONS
    ):
        raise ValueError(
            "INITIALIZATION_LABELS must contain one entry "
            "per initialization."
        )

    if (
        len(set(INITIALIZATION_KEYS))
        != N_INITIALIZATIONS
    ):
        raise ValueError(
            "Initialization keys must be unique."
        )

    if not np.all(
        np.isfinite(
            INITIALIZATION_VALUES
        )
    ):
        raise ValueError(
            "All initialization values must be finite."
        )

    expected_distances = np.array(
        [
            0.0,
            np.sqrt(0.125),
            1.0,
            2.0,
            2.0,
            2.0,
            2.0,
        ],
        dtype=float,
    )

    if not np.allclose(
        INITIALIZATION_DISTANCES,
        expected_distances,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise RuntimeError(
            "The initialization grid does not have "
            "the intended distances from beta_star."
        )

    if not np.allclose(
        INITIALIZATION_VALUES[
            ORACLE_INDEX
        ],
        BETA_STAR,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError(
            "The oracle initialization must coincide "
            "exactly with BETA_STAR."
        )


# =====================================================================
# Checkpoints
# =====================================================================

def build_monte_carlo_checkpoints() -> np.ndarray:
    """Construct checkpoints for the paired Monte Carlo experiment."""

    plot_checkpoints = np.unique(
        np.rint(
            np.geomspace(
                1,
                N_MAX,
                num=N_PLOT_CHECKPOINTS,
            )
        ).astype(np.int64)
    )

    checkpoints = np.unique(
        np.concatenate(
            (
                plot_checkpoints,
                TABLE_CHECKPOINTS,
            )
        )
    )

    if checkpoints[0] != 1:
        checkpoints = np.insert(
            checkpoints,
            0,
            1,
        )

    if checkpoints[-1] != N_MAX:
        checkpoints = np.append(
            checkpoints,
            N_MAX,
        )

    return checkpoints


def build_long_checkpoints() -> np.ndarray:
    """Construct logarithmic checkpoints for the long-path experiment."""

    checkpoints = np.unique(
        np.rint(
            np.geomspace(
                1,
                N_LONG,
                num=N_LONG_CHECKPOINTS,
            )
        ).astype(np.int64)
    )

    common_checkpoints = TABLE_CHECKPOINTS[
        TABLE_CHECKPOINTS <= N_LONG
    ]

    checkpoints = np.unique(
        np.concatenate(
            (
                checkpoints,
                common_checkpoints,
            )
        )
    )

    if checkpoints[0] != 1:
        checkpoints = np.insert(
            checkpoints,
            0,
            1,
        )

    if checkpoints[-1] != N_LONG:
        checkpoints = np.append(
            checkpoints,
            N_LONG,
        )

    return checkpoints


MONTE_CARLO_CHECKPOINTS = (
    build_monte_carlo_checkpoints()
)

LONG_CHECKPOINTS = (
    build_long_checkpoints()
)

N_MONTE_CARLO_CHECKPOINTS = (
    MONTE_CARLO_CHECKPOINTS.size
)

N_LONG_STORED_CHECKPOINTS = (
    LONG_CHECKPOINTS.size
)


# =====================================================================
# Seed generation
# =====================================================================

def generate_experiment_seeds() -> tuple[
    np.ndarray,
    int,
]:
    """Generate reproducible seeds for Monte Carlo and long-path runs."""

    master_rng = np.random.default_rng(
        BASE_SEED
    )

    replication_seeds = master_rng.integers(
        low=0,
        high=2**32,
        size=N_REPLICATIONS,
        dtype=np.uint64,
    )

    long_path_seed = int(
        master_rng.integers(
            low=0,
            high=2**32,
            dtype=np.uint64,
        )
    )

    return (
        replication_seeds,
        long_path_seed,
    )


# =====================================================================
# Initialization-sensitivity calculations
# =====================================================================

def compute_initialization_diameter(
    beta_by_initialization: np.ndarray,
) -> np.ndarray:
    """Compute maximum pairwise separation across initializations.

    Parameters
    ----------
    beta_by_initialization
        Array with shape

            (K, C, d),

        where K is the number of initializations, C the number of
        checkpoints, and d the parameter dimension.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(C,)``. At checkpoint n,

            Delta_n
            = max_{k,l}
              ||beta_n^(k) - beta_n^(l)||_2.
    """

    beta_array = np.asarray(
        beta_by_initialization,
        dtype=float,
    )

    if beta_array.ndim != 3:
        raise ValueError(
            "beta_by_initialization must be three-dimensional."
        )

    if (
        beta_array.shape[0]
        != N_INITIALIZATIONS
    ):
        raise ValueError(
            "The first dimension of beta_by_initialization "
            "must equal N_INITIALIZATIONS."
        )

    if (
        beta_array.shape[2]
        != DIMENSION
    ):
        raise ValueError(
            "The final dimension of beta_by_initialization "
            "must equal DIMENSION."
        )

    pairwise_differences = (
        beta_array[:, None, :, :]
        - beta_array[None, :, :, :]
    )

    pairwise_distances = np.linalg.norm(
        pairwise_differences,
        axis=-1,
    )

    diameter = np.max(
        pairwise_distances,
        axis=(0, 1),
    )

    return diameter


def compute_oracle_separation(
    beta_by_initialization: np.ndarray,
) -> np.ndarray:
    """Compute separation of every trajectory from the oracle trajectory.

    At checkpoint n, for initialization k,

        D_n^(k)
        =
        ||beta_n^(k) - beta_n^(oracle)||_2.

    Since every initialization is run on the same dataset, this quantity
    measures how much the current OGD solution differs solely because the
    recursion was started from a different beta_0.

    Parameters
    ----------
    beta_by_initialization
        Array with shape ``(K, C, d)``.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(K, C)``.
    """

    beta_array = np.asarray(
        beta_by_initialization,
        dtype=float,
    )

    if beta_array.ndim != 3:
        raise ValueError(
            "beta_by_initialization must be three-dimensional."
        )

    if (
        beta_array.shape[0]
        != N_INITIALIZATIONS
    ):
        raise ValueError(
            "The first dimension must equal N_INITIALIZATIONS."
        )

    if (
        beta_array.shape[2]
        != DIMENSION
    ):
        raise ValueError(
            "The final dimension must equal DIMENSION."
        )

    oracle_path = beta_array[
        ORACLE_INDEX
    ]

    differences = (
        beta_array
        - oracle_path[
            None,
            :,
            :,
        ]
    )

    separation = np.linalg.norm(
        differences,
        axis=-1,
    )

    return separation


def build_unique_initialization_pairs() -> list[
    tuple[int, int]
]:
    """Return every unordered pair of distinct initializations."""

    pairs: list[
        tuple[int, int]
    ] = []

    for first_index in range(
        N_INITIALIZATIONS
    ):
        for second_index in range(
            first_index + 1,
            N_INITIALIZATIONS,
        ):
            pairs.append(
                (
                    first_index,
                    second_index,
                )
            )

    return pairs


UNIQUE_INITIALIZATION_PAIRS = (
    build_unique_initialization_pairs()
)


# =====================================================================
# Monte Carlo storage
# =====================================================================

def allocate_monte_carlo_arrays() -> dict[str, np.ndarray]:
    """Allocate arrays for the paired Monte Carlo experiment."""

    beta_shape = (
        N_REPLICATIONS,
        N_INITIALIZATIONS,
        N_MONTE_CARLO_CHECKPOINTS,
        DIMENSION,
    )

    error_shape = (
        N_REPLICATIONS,
        N_INITIALIZATIONS,
        N_MONTE_CARLO_CHECKPOINTS,
    )

    diameter_shape = (
        N_REPLICATIONS,
        N_MONTE_CARLO_CHECKPOINTS,
    )

    return {
        "ogd_beta": np.full(
            beta_shape,
            np.nan,
            dtype=float,
        ),

        "coefficient_error": np.full(
            beta_shape,
            np.nan,
            dtype=float,
        ),

        "euclidean_error": np.full(
            error_shape,
            np.nan,
            dtype=float,
        ),

        "squared_euclidean_error": np.full(
            error_shape,
            np.nan,
            dtype=float,
        ),

        "oracle_separation": np.full(
            error_shape,
            np.nan,
            dtype=float,
        ),

        "initialization_diameter": np.full(
            diameter_shape,
            np.nan,
            dtype=float,
        ),
    }


# =====================================================================
# Paired Monte Carlo experiment
# =====================================================================

def run_monte_carlo(
    replication_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run the paired initialization-sensitivity Monte Carlo experiment."""

    arrays = allocate_monte_carlo_arrays()

    start_time = time.perf_counter()

    for replication in range(
        N_REPLICATIONS
    ):
        rng = np.random.default_rng(
            int(
                replication_seeds[
                    replication
                ]
            )
        )

        # -------------------------------------------------------------
        # Generate ONE dataset for the whole replication.
        #
        # Every initialization below sees this exact same X, y and
        # observation order.
        # -------------------------------------------------------------

        X, y, _ = generate_logistic_dataset(
            n=N_MAX,
            beta_star=BETA_STAR,
            rng=rng,
        )

        beta_by_initialization = np.full(
            (
                N_INITIALIZATIONS,
                N_MONTE_CARLO_CHECKPOINTS,
                DIMENSION,
            ),
            np.nan,
            dtype=float,
        )

        # -------------------------------------------------------------
        # Run OGD from every initial condition on the SAME data stream.
        # -------------------------------------------------------------

        for initialization_index in range(
            N_INITIALIZATIONS
        ):
            beta_init = (
                INITIALIZATION_VALUES[
                    initialization_index
                ]
            )

            beta_history = run_ogd(
                X=X,
                y=y,
                beta_init=beta_init,
            )

            beta_at_checkpoints = (
                beta_history[
                    MONTE_CARLO_CHECKPOINTS
                ]
            )

            beta_by_initialization[
                initialization_index
            ] = beta_at_checkpoints

        # -------------------------------------------------------------
        # Store coefficient estimates.
        # -------------------------------------------------------------

        arrays[
            "ogd_beta"
        ][replication] = (
            beta_by_initialization
        )

        # -------------------------------------------------------------
        # Estimation error relative to beta_star.
        # -------------------------------------------------------------

        coefficient_error = (
            beta_by_initialization
            - BETA_STAR[
                None,
                None,
                :,
            ]
        )

        squared_euclidean_error = np.sum(
            coefficient_error**2,
            axis=-1,
        )

        euclidean_error = np.sqrt(
            squared_euclidean_error
        )

        arrays[
            "coefficient_error"
        ][replication] = (
            coefficient_error
        )

        arrays[
            "squared_euclidean_error"
        ][replication] = (
            squared_euclidean_error
        )

        arrays[
            "euclidean_error"
        ][replication] = (
            euclidean_error
        )

        # -------------------------------------------------------------
        # Separation from oracle trajectory.
        # -------------------------------------------------------------

        arrays[
            "oracle_separation"
        ][replication] = (
            compute_oracle_separation(
                beta_by_initialization
            )
        )

        # -------------------------------------------------------------
        # Initialization diameter.
        # -------------------------------------------------------------

        arrays[
            "initialization_diameter"
        ][replication] = (
            compute_initialization_diameter(
                beta_by_initialization
            )
        )

        # -------------------------------------------------------------
        # Progress report.
        # -------------------------------------------------------------

        completed = replication + 1

        if (
            completed % PROGRESS_EVERY == 0
            or completed == N_REPLICATIONS
        ):
            elapsed = (
                time.perf_counter()
                - start_time
            )

            seconds_per_replication = (
                elapsed / completed
            )

            remaining = (
                N_REPLICATIONS
                - completed
            ) * seconds_per_replication

            print(
                f"[{completed:5d}/{N_REPLICATIONS}] "
                f"elapsed={elapsed / 60:.1f} min | "
                f"estimated remaining="
                f"{remaining / 60:.1f} min"
            )

    return arrays


# =====================================================================
# Summary statistics
# =====================================================================

def build_summary(
    arrays: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Create a human-readable Monte Carlo summary.

    There is one row for each combination of checkpoint and initialization.

    The quantity ``parameter_rmse`` is defined as

        sqrt(
            mean_r [
                ||beta_{r,n} - beta_star||_2^2
            ]
        ).

    Coordinate-specific bias and RMSE are also reported.

    For every initialization we additionally summarize

        ||beta_{r,n}^{(k)} - beta_{r,n}^{(oracle)}||_2,

    which directly measures separation from the oracle trajectory on the same
    data stream.

    Initialization-diameter summaries are repeated for all initializations
    at a given checkpoint so that all main quantities are available in one
    tidy CSV file.
    """

    beta = arrays[
        "ogd_beta"
    ]

    euclidean_error = arrays[
        "euclidean_error"
    ]

    squared_euclidean_error = arrays[
        "squared_euclidean_error"
    ]

    oracle_separation = arrays[
        "oracle_separation"
    ]

    diameter = arrays[
        "initialization_diameter"
    ]

    rows: list[
        dict[str, float | int | str]
    ] = []

    for checkpoint_index, n in enumerate(
        MONTE_CARLO_CHECKPOINTS
    ):
        diameter_values = diameter[
            :,
            checkpoint_index,
        ]

        diameter_mean = float(
            np.mean(
                diameter_values
            )
        )

        diameter_median = float(
            np.median(
                diameter_values
            )
        )

        diameter_p10 = float(
            np.quantile(
                diameter_values,
                0.10,
            )
        )

        diameter_p90 = float(
            np.quantile(
                diameter_values,
                0.90,
            )
        )

        for initialization_index in range(
            N_INITIALIZATIONS
        ):
            estimates = beta[
                :,
                initialization_index,
                checkpoint_index,
                :,
            ]

            coefficient_errors = (
                estimates
                - BETA_STAR[
                    None,
                    :,
                ]
            )

            euclidean_values = (
                euclidean_error[
                    :,
                    initialization_index,
                    checkpoint_index,
                ]
            )

            squared_values = (
                squared_euclidean_error[
                    :,
                    initialization_index,
                    checkpoint_index,
                ]
            )

            oracle_separation_values = (
                oracle_separation[
                    :,
                    initialization_index,
                    checkpoint_index,
                ]
            )

            parameter_rmse = float(
                np.sqrt(
                    np.mean(
                        squared_values
                    )
                )
            )

            row: dict[
                str,
                float | int | str,
            ] = {
                "n": int(n),

                "initialization_key": str(
                    INITIALIZATION_KEYS[
                        initialization_index
                    ]
                ),

                "initialization_label": str(
                    INITIALIZATION_LABELS[
                        initialization_index
                    ]
                ),

                "beta0_intercept": float(
                    INITIALIZATION_VALUES[
                        initialization_index,
                        0,
                    ]
                ),

                "beta0_slope": float(
                    INITIALIZATION_VALUES[
                        initialization_index,
                        1,
                    ]
                ),

                "initial_distance": float(
                    INITIALIZATION_DISTANCES[
                        initialization_index
                    ]
                ),

                # -----------------------------------------------------
                # Accuracy relative to beta_star.
                # -----------------------------------------------------

                "parameter_rmse": (
                    parameter_rmse
                ),

                "euclidean_error_mean": float(
                    np.mean(
                        euclidean_values
                    )
                ),

                "euclidean_error_median": float(
                    np.median(
                        euclidean_values
                    )
                ),

                "euclidean_error_p10": float(
                    np.quantile(
                        euclidean_values,
                        0.10,
                    )
                ),

                "euclidean_error_p90": float(
                    np.quantile(
                        euclidean_values,
                        0.90,
                    )
                ),

                # -----------------------------------------------------
                # Separation from oracle trajectory.
                # -----------------------------------------------------

                "oracle_separation_mean": float(
                    np.mean(
                        oracle_separation_values
                    )
                ),

                "oracle_separation_median": float(
                    np.median(
                        oracle_separation_values
                    )
                ),

                "oracle_separation_p10": float(
                    np.quantile(
                        oracle_separation_values,
                        0.10,
                    )
                ),

                "oracle_separation_p90": float(
                    np.quantile(
                        oracle_separation_values,
                        0.90,
                    )
                ),

                # -----------------------------------------------------
                # Overall initialization sensitivity.
                # -----------------------------------------------------

                "diameter_mean": (
                    diameter_mean
                ),

                "diameter_median": (
                    diameter_median
                ),

                "diameter_p10": (
                    diameter_p10
                ),

                "diameter_p90": (
                    diameter_p90
                ),
            }

            # ---------------------------------------------------------
            # Coordinate-specific statistics.
            # ---------------------------------------------------------

            for coefficient_index, name in enumerate(
                COEFFICIENT_NAMES
            ):
                coordinate_errors = (
                    coefficient_errors[
                        :,
                        coefficient_index,
                    ]
                )

                row[
                    f"{name}_bias"
                ] = float(
                    np.mean(
                        coordinate_errors
                    )
                )

                row[
                    f"{name}_rmse"
                ] = float(
                    np.sqrt(
                        np.mean(
                            coordinate_errors**2
                        )
                    )
                )

                row[
                    f"{name}_error_median"
                ] = float(
                    np.median(
                        coordinate_errors
                    )
                )

            rows.append(row)

    return pd.DataFrame(
        rows
    )


# =====================================================================
# Long common-stream experiment
# =====================================================================

def run_long_path(
    long_path_seed: int,
) -> dict[str, np.ndarray]:
    """Run all initializations on one long common data stream."""

    rng = np.random.default_rng(
        long_path_seed
    )

    print(
        "\nGenerating long common data stream..."
    )

    X, y, _ = generate_logistic_dataset(
        n=N_LONG,
        beta_star=BETA_STAR,
        rng=rng,
    )

    beta_at_checkpoints = np.full(
        (
            N_INITIALIZATIONS,
            N_LONG_STORED_CHECKPOINTS,
            DIMENSION,
        ),
        np.nan,
        dtype=float,
    )

    start_time = (
        time.perf_counter()
    )

    for initialization_index in range(
        N_INITIALIZATIONS
    ):
        label = (
            INITIALIZATION_LABELS[
                initialization_index
            ]
        )

        print(
            "Running long path: "
            f"{label} "
            f"({initialization_index + 1}/"
            f"{N_INITIALIZATIONS})"
        )

        beta_history = run_ogd(
            X=X,
            y=y,
            beta_init=(
                INITIALIZATION_VALUES[
                    initialization_index
                ]
            ),
        )

        beta_at_checkpoints[
            initialization_index
        ] = beta_history[
            LONG_CHECKPOINTS
        ]

    coefficient_error = (
        beta_at_checkpoints
        - BETA_STAR[
            None,
            None,
            :,
        ]
    )

    squared_euclidean_error = np.sum(
        coefficient_error**2,
        axis=-1,
    )

    euclidean_error = np.sqrt(
        squared_euclidean_error
    )

    oracle_separation = (
        compute_oracle_separation(
            beta_at_checkpoints
        )
    )

    diameter = (
        compute_initialization_diameter(
            beta_at_checkpoints
        )
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print(
        "Long-path experiment completed in "
        f"{elapsed / 60:.1f} min."
    )

    return {
        "ogd_beta": (
            beta_at_checkpoints
        ),

        "coefficient_error": (
            coefficient_error
        ),

        "euclidean_error": (
            euclidean_error
        ),

        "squared_euclidean_error": (
            squared_euclidean_error
        ),

        "oracle_separation": (
            oracle_separation
        ),

        "initialization_diameter": (
            diameter
        ),
    }


# =====================================================================
# Validation checks
# =====================================================================

def validate_monte_carlo_results(
    arrays: dict[str, np.ndarray],
) -> None:
    """Validate the main Monte Carlo outputs before saving."""

    required_finite_arrays = [
        "ogd_beta",
        "coefficient_error",
        "euclidean_error",
        "squared_euclidean_error",
        "oracle_separation",
        "initialization_diameter",
    ]

    for name in required_finite_arrays:
        if not np.all(
            np.isfinite(
                arrays[name]
            )
        ):
            raise RuntimeError(
                f"Nonfinite values found in {name}."
            )

    if np.any(
        arrays[
            "euclidean_error"
        ] < 0.0
    ):
        raise RuntimeError(
            "Negative Euclidean errors were found."
        )

    if np.any(
        arrays[
            "oracle_separation"
        ] < 0.0
    ):
        raise RuntimeError(
            "Negative oracle separations were found."
        )

    if np.any(
        arrays[
            "initialization_diameter"
        ] < 0.0
    ):
        raise RuntimeError(
            "Negative initialization diameters were found."
        )

    oracle_self_separation = (
        arrays[
            "oracle_separation"
        ][
            :,
            ORACLE_INDEX,
            :,
        ]
    )

    if not np.allclose(
        oracle_self_separation,
        0.0,
        rtol=0.0,
        atol=1e-14,
    ):
        raise RuntimeError(
            "The oracle trajectory does not have zero "
            "separation from itself."
        )

    if (
        MONTE_CARLO_CHECKPOINTS[0]
        != 1
    ):
        raise RuntimeError(
            "The first Monte Carlo checkpoint "
            "must be n=1."
        )

    if (
        MONTE_CARLO_CHECKPOINTS[-1]
        != N_MAX
    ):
        raise RuntimeError(
            "The final Monte Carlo checkpoint "
            "must equal N_MAX."
        )

    print()
    print("Monte Carlo validation checks")
    print("-" * 70)

    print(
        "[PASS] All OGD estimates are finite."
    )

    print(
        "[PASS] All estimation errors are finite."
    )

    print(
        "[PASS] All oracle separations are finite."
    )

    print(
        "[PASS] Oracle self-separation is zero."
    )

    print(
        "[PASS] All initialization diameters are finite."
    )

    print(
        "[PASS] Initialization grid has the intended distances."
    )


def validate_long_path_results(
    arrays: dict[str, np.ndarray],
) -> None:
    """Validate the separate long-path outputs."""

    for name, values in arrays.items():
        if not np.all(
            np.isfinite(
                values
            )
        ):
            raise RuntimeError(
                "Nonfinite values found in "
                f"long-path output {name}."
            )

    oracle_self_separation = (
        arrays[
            "oracle_separation"
        ][
            ORACLE_INDEX,
            :,
        ]
    )

    if not np.allclose(
        oracle_self_separation,
        0.0,
        rtol=0.0,
        atol=1e-14,
    ):
        raise RuntimeError(
            "The long-path oracle trajectory does not "
            "have zero separation from itself."
        )

    if (
        LONG_CHECKPOINTS[-1]
        != N_LONG
    ):
        raise RuntimeError(
            "The final long-path checkpoint "
            "must equal N_LONG."
        )

    print(
        "[PASS] Long-path results are finite."
    )

    print(
        "[PASS] Long-path oracle self-separation is zero."
    )


# =====================================================================
# Saving
# =====================================================================

def save_monte_carlo_results(
    arrays: dict[str, np.ndarray],
    replication_seeds: np.ndarray,
) -> None:
    """Save raw paired Monte Carlo outputs."""

    np.savez_compressed(
        RAW_RESULTS_FILE,

        # Experiment configuration
        beta_star=(
            BETA_STAR
        ),

        initialization_keys=(
            INITIALIZATION_KEYS
        ),

        initialization_labels=(
            INITIALIZATION_LABELS
        ),

        initialization_values=(
            INITIALIZATION_VALUES
        ),

        initialization_distances=(
            INITIALIZATION_DISTANCES
        ),

        oracle_index=np.array(
            ORACLE_INDEX
        ),

        checkpoints=(
            MONTE_CARLO_CHECKPOINTS
        ),

        table_checkpoints=(
            TABLE_CHECKPOINTS
        ),

        replication_seeds=(
            replication_seeds
        ),

        n_replications=np.array(
            N_REPLICATIONS
        ),

        n_max=np.array(
            N_MAX
        ),

        # OGD estimates and errors
        ogd_beta=arrays[
            "ogd_beta"
        ],

        coefficient_error=arrays[
            "coefficient_error"
        ],

        euclidean_error=arrays[
            "euclidean_error"
        ],

        squared_euclidean_error=arrays[
            "squared_euclidean_error"
        ],

        # Separation from oracle trajectory
        oracle_separation=arrays[
            "oracle_separation"
        ],

        # Overall initialization sensitivity
        initialization_diameter=arrays[
            "initialization_diameter"
        ],
    )


def save_long_path_results(
    arrays: dict[str, np.ndarray],
    long_path_seed: int,
) -> None:
    """Save the long common-stream experiment."""

    np.savez_compressed(
        LONG_PATH_FILE,

        beta_star=(
            BETA_STAR
        ),

        initialization_keys=(
            INITIALIZATION_KEYS
        ),

        initialization_labels=(
            INITIALIZATION_LABELS
        ),

        initialization_values=(
            INITIALIZATION_VALUES
        ),

        initialization_distances=(
            INITIALIZATION_DISTANCES
        ),

        oracle_index=np.array(
            ORACLE_INDEX
        ),

        checkpoints=(
            LONG_CHECKPOINTS
        ),

        long_path_seed=np.array(
            long_path_seed
        ),

        n_long=np.array(
            N_LONG
        ),

        ogd_beta=arrays[
            "ogd_beta"
        ],

        coefficient_error=arrays[
            "coefficient_error"
        ],

        euclidean_error=arrays[
            "euclidean_error"
        ],

        squared_euclidean_error=arrays[
            "squared_euclidean_error"
        ],

        oracle_separation=arrays[
            "oracle_separation"
        ],

        initialization_diameter=arrays[
            "initialization_diameter"
        ],
    )


def save_config(
    replication_seeds: np.ndarray,
    long_path_seed: int,
    monte_carlo_runtime_seconds: float,
    long_path_runtime_seconds: float,
) -> None:
    """Save a human-readable description of the experiment."""

    initialization_config = []

    for index in range(
        N_INITIALIZATIONS
    ):
        initialization_config.append(
            {
                "key": str(
                    INITIALIZATION_KEYS[
                        index
                    ]
                ),

                "label": str(
                    INITIALIZATION_LABELS[
                        index
                    ]
                ),

                "beta_0": (
                    INITIALIZATION_VALUES[
                        index
                    ].tolist()
                ),

                "distance_from_beta_star": float(
                    INITIALIZATION_DISTANCES[
                        index
                    ]
                ),
            }
        )

    config = {
        "experiment": (
            "ogd_initialization_sensitivity"
        ),

        "pilot_mode": (
            PILOT_MODE
        ),

        "beta_star": (
            BETA_STAR.tolist()
        ),

        "dimension": (
            DIMENSION
        ),

        "coefficient_names": (
            COEFFICIENT_NAMES
        ),

        "initializations": (
            initialization_config
        ),

        "oracle_initialization": {
            "index": int(
                ORACLE_INDEX
            ),

            "key": str(
                INITIALIZATION_KEYS[
                    ORACLE_INDEX
                ]
            ),

            "beta_0": (
                INITIALIZATION_VALUES[
                    ORACLE_INDEX
                ].tolist()
            ),
        },

        "design": {
            "paired_monte_carlo": True,

            "same_dataset_within_replication": True,

            "same_observation_order_within_replication": True,

            "only_initialization_changes_within_replication": True,
        },

        "monte_carlo": {
            "n_max": (
                N_MAX
            ),

            "n_replications": (
                N_REPLICATIONS
            ),

            "n_plot_checkpoints_requested": (
                N_PLOT_CHECKPOINTS
            ),

            "checkpoints": (
                MONTE_CARLO_CHECKPOINTS.tolist()
            ),

            "table_checkpoints": (
                TABLE_CHECKPOINTS.tolist()
            ),
        },

        "long_path": {
            "n_long": (
                N_LONG
            ),

            "n_checkpoints_requested": (
                N_LONG_CHECKPOINTS
            ),

            "checkpoints": (
                LONG_CHECKPOINTS.tolist()
            ),

            "seed": int(
                long_path_seed
            ),
        },

        "learning_rate": (
            "1 / (n * log(2))"
        ),

        "covariate_distribution": {
            "name": (
                "standardized_uniform"
            ),

            "lower_bound": (
                -float(
                    STANDARD_UNIFORM_BOUND
                )
            ),

            "upper_bound": (
                float(
                    STANDARD_UNIFORM_BOUND
                )
            ),

            "mean": (
                0.0
            ),

            "variance": (
                1.0
            ),
        },

        "intercept_included": True,

        "initialization_diameter": {
            "definition": (
                "max_{k,l} ||beta_n^(k) - beta_n^(l)||_2"
            ),

            "purpose": (
                "maximum separation induced by different "
                "initializations on the same data stream"
            ),
        },

        "oracle_separation": {
            "definition": (
                "||beta_n^(k) - beta_n^(oracle)||_2"
            ),

            "purpose": (
                "initialization-specific separation from the "
                "oracle trajectory on the same data stream"
            ),
        },

        "parameter_rmse": {
            "definition": (
                "sqrt(mean_r ||beta_{r,n} - beta_star||_2^2)"
            ),
        },

        "randomness": {
            "base_seed": (
                BASE_SEED
            ),

            "first_five_replication_seeds": (
                replication_seeds[
                    :5
                ].tolist()
            ),

            "long_path_seed": int(
                long_path_seed
            ),
        },

        "runtime_seconds": {
            "monte_carlo": float(
                monte_carlo_runtime_seconds
            ),

            "long_path": float(
                long_path_runtime_seconds
            ),

            "total": float(
                monte_carlo_runtime_seconds
                + long_path_runtime_seconds
            ),
        },

        "software": {
            "python": (
                platform.python_version()
            ),

            "numpy": (
                np.__version__
            ),

            "pandas": (
                pd.__version__
            ),

            "scipy": (
                scipy.__version__
            ),
        },
    }

    with CONFIG_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            indent=4,
        )


# =====================================================================
# Console summaries
# =====================================================================

def print_initialization_grid() -> None:
    """Print the initialization grid used in the experiment."""

    print(
        "\nInitialization grid"
    )

    print(
        "-" * 70
    )

    for index in range(
        N_INITIALIZATIONS
    ):
        print(
            f"{INITIALIZATION_LABELS[index]:18s} "
            f"beta_0={INITIALIZATION_VALUES[index]} | "
            f"distance="
            f"{INITIALIZATION_DISTANCES[index]:.6f}"
        )


def print_diameter_driver_diagnostics(
    arrays: dict[str, np.ndarray],
) -> None:
    """Identify which pair most frequently determines the final diameter.

    For each Monte Carlo replication at n=N_MAX, compute all pairwise
    distances between initialization-specific OGD estimates. The pair with
    the largest distance is the pair responsible for Delta_{r,N_MAX}.

    We then count how frequently each pair is the diameter-driving pair.
    """

    final_beta = arrays[
        "ogd_beta"
    ][
        :,
        :,
        -1,
        :,
    ]

    n_pairs = len(
        UNIQUE_INITIALIZATION_PAIRS
    )

    pairwise_distances = np.empty(
        (
            N_REPLICATIONS,
            n_pairs,
        ),
        dtype=float,
    )

    for pair_index, (
        first_index,
        second_index,
    ) in enumerate(
        UNIQUE_INITIALIZATION_PAIRS
    ):
        differences = (
            final_beta[
                :,
                first_index,
                :,
            ]
            - final_beta[
                :,
                second_index,
                :,
            ]
        )

        pairwise_distances[
            :,
            pair_index,
        ] = np.linalg.norm(
            differences,
            axis=1,
        )

    driver_pair_index = np.argmax(
        pairwise_distances,
        axis=1,
    )

    driver_counts = np.bincount(
        driver_pair_index,
        minlength=n_pairs,
    )

    ranking = np.argsort(
        driver_counts
    )[::-1]

    print()
    print(
        "Most frequent diameter-driving pairs "
        f"at n={N_MAX}"
    )

    print(
        "-" * 70
    )

    # Print the five most common pairs, or all pairs if fewer than five.
    n_to_print = min(
        5,
        n_pairs,
    )

    for rank_index in ranking[
        :n_to_print
    ]:
        first_index, second_index = (
            UNIQUE_INITIALIZATION_PAIRS[
                rank_index
            ]
        )

        count = int(
            driver_counts[
                rank_index
            ]
        )

        percentage = (
            100.0
            * count
            / N_REPLICATIONS
        )

        distances_for_pair = (
            pairwise_distances[
                :,
                rank_index,
            ]
        )

        median_pair_distance = float(
            np.median(
                distances_for_pair
            )
        )

        if count > 0:
            driver_specific_distances = (
                distances_for_pair[
                    driver_pair_index
                    == rank_index
                ]
            )

            median_distance_when_driver = float(
                np.median(
                    driver_specific_distances
                )
            )
        else:
            median_distance_when_driver = (
                np.nan
            )

        print(
            f"{INITIALIZATION_LABELS[first_index]:18s}"
            f" vs "
            f"{INITIALIZATION_LABELS[second_index]:18s}"
            f" | driver in {count:4d} replications "
            f"({percentage:6.2f}%)"
            f" | median pair distance="
            f"{median_pair_distance:.6f}"
            f" | median when driver="
            f"{median_distance_when_driver:.6f}"
        )


def print_long_path_diameter_driver(
    long_arrays: dict[str, np.ndarray],
) -> None:
    """Print the pair driving the diameter at the final long-path checkpoint."""

    final_beta = (
        long_arrays[
            "ogd_beta"
        ][
            :,
            -1,
            :,
        ]
    )

    largest_distance = -np.inf

    largest_pair: tuple[
        int,
        int,
    ] | None = None

    for (
        first_index,
        second_index,
    ) in UNIQUE_INITIALIZATION_PAIRS:
        distance = float(
            np.linalg.norm(
                final_beta[
                    first_index
                ]
                - final_beta[
                    second_index
                ]
            )
        )

        if distance > largest_distance:
            largest_distance = (
                distance
            )

            largest_pair = (
                first_index,
                second_index,
            )

    if largest_pair is None:
        raise RuntimeError(
            "Could not determine the long-path diameter-driving pair."
        )

    first_index, second_index = (
        largest_pair
    )

    print()
    print(
        f"Long-path diameter-driving pair at n={N_LONG}:"
    )

    print(
        "  "
        f"{INITIALIZATION_LABELS[first_index]}"
        " vs "
        f"{INITIALIZATION_LABELS[second_index]}"
        f" | distance={largest_distance:.6f}"
    )


def print_final_diagnostics(
    arrays: dict[str, np.ndarray],
    long_arrays: dict[str, np.ndarray],
) -> None:
    """Print diagnostics for the final Monte Carlo checkpoint."""

    final_checkpoint_index = -1

    print()
    print(
        "=" * 70
    )

    print(
        "FINAL CHECKPOINT DIAGNOSTICS"
    )

    print(
        "=" * 70
    )

    # -----------------------------------------------------------------
    # Accuracy relative to beta_star.
    # -----------------------------------------------------------------

    print(
        f"\nMonte Carlo checkpoint n = {N_MAX}"
    )

    print(
        "-" * 70
    )

    for initialization_index in range(
        N_INITIALIZATIONS
    ):
        final_errors = arrays[
            "euclidean_error"
        ][
            :,
            initialization_index,
            final_checkpoint_index,
        ]

        parameter_rmse = float(
            np.sqrt(
                np.mean(
                    final_errors**2
                )
            )
        )

        median_error = float(
            np.median(
                final_errors
            )
        )

        print(
            f"{INITIALIZATION_LABELS[initialization_index]:18s} "
            f"RMSE={parameter_rmse:.6f} | "
            f"median error={median_error:.6f}"
        )

    # -----------------------------------------------------------------
    # Separation from oracle trajectory.
    # -----------------------------------------------------------------

    print()
    print(
        f"Separation from oracle trajectory at n={N_MAX}"
    )

    print(
        "-" * 70
    )

    for initialization_index in range(
        N_INITIALIZATIONS
    ):
        separation_values = arrays[
            "oracle_separation"
        ][
            :,
            initialization_index,
            final_checkpoint_index,
        ]

        print(
            f"{INITIALIZATION_LABELS[initialization_index]:18s} "
            f"median={np.median(separation_values):.6f} | "
            f"p10={np.quantile(separation_values, 0.10):.6f} | "
            f"p90={np.quantile(separation_values, 0.90):.6f}"
        )

    # -----------------------------------------------------------------
    # Overall diameter.
    # -----------------------------------------------------------------

    final_diameter = arrays[
        "initialization_diameter"
    ][
        :,
        final_checkpoint_index,
    ]

    print()
    print(
        "Initialization diameter at "
        f"n={N_MAX}:"
    )

    print(
        "  median = "
        f"{np.median(final_diameter):.6f}"
    )

    print(
        "  p10    = "
        f"{np.quantile(final_diameter, 0.10):.6f}"
    )

    print(
        "  p90    = "
        f"{np.quantile(final_diameter, 0.90):.6f}"
    )

    # -----------------------------------------------------------------
    # Which pairs actually drive the diameter?
    # -----------------------------------------------------------------

    print_diameter_driver_diagnostics(
        arrays
    )

    # -----------------------------------------------------------------
    # Long-path diagnostics.
    # -----------------------------------------------------------------

    print()
    print(
        "Long-path final separations from oracle"
    )

    print(
        "-" * 70
    )

    for initialization_index in range(
        N_INITIALIZATIONS
    ):
        final_long_separation = float(
            long_arrays[
                "oracle_separation"
            ][
                initialization_index,
                -1,
            ]
        )

        print(
            f"{INITIALIZATION_LABELS[initialization_index]:18s} "
            f"separation="
            f"{final_long_separation:.6f}"
        )

    print()
    print(
        "Long-path diameter at "
        f"n={N_LONG}: "
        f"{long_arrays['initialization_diameter'][-1]:.6f}"
    )

    print_long_path_diameter_driver(
        long_arrays
    )


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    """Run the initialization-sensitivity experiment."""

    validate_initialization_grid()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        replication_seeds,
        long_path_seed,
    ) = generate_experiment_seeds()

    print()
    print(
        "=" * 70
    )

    print(
        "OGD INITIALIZATION SENSITIVITY EXPERIMENT"
    )

    print(
        "=" * 70
    )

    print(
        "\nMode: "
        + (
            "PILOT"
            if PILOT_MODE
            else "FINAL"
        )
    )

    print(
        f"beta_star: {BETA_STAR}"
    )

    print(
        f"Monte Carlo replications: "
        f"{N_REPLICATIONS}"
    )

    print(
        f"Monte Carlo maximum n: "
        f"{N_MAX}"
    )

    print(
        f"Long-path maximum n: "
        f"{N_LONG}"
    )

    print(
        "Number of Monte Carlo checkpoints: "
        f"{N_MONTE_CARLO_CHECKPOINTS}"
    )

    print(
        "Monte Carlo checkpoints:"
    )

    print(
        MONTE_CARLO_CHECKPOINTS
    )

    print(
        f"\nResults directory:\n"
        f"{RESULTS_DIR}"
    )

    print_initialization_grid()

    # -----------------------------------------------------------------
    # Paired Monte Carlo experiment
    # -----------------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "PAIRED MONTE CARLO"
    )

    print(
        "=" * 70
    )

    monte_carlo_start = (
        time.perf_counter()
    )

    arrays = run_monte_carlo(
        replication_seeds=(
            replication_seeds
        ),
    )

    monte_carlo_runtime = (
        time.perf_counter()
        - monte_carlo_start
    )

    validate_monte_carlo_results(
        arrays
    )

    # -----------------------------------------------------------------
    # Save raw Monte Carlo results immediately after validation.
    # -----------------------------------------------------------------

    save_monte_carlo_results(
        arrays=arrays,
        replication_seeds=(
            replication_seeds
        ),
    )

    summary = build_summary(
        arrays
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # Separate long-path experiment
    # -----------------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "LONG COMMON-STREAM EXPERIMENT"
    )

    print(
        "=" * 70
    )

    long_path_start = (
        time.perf_counter()
    )

    long_arrays = run_long_path(
        long_path_seed=(
            long_path_seed
        ),
    )

    long_path_runtime = (
        time.perf_counter()
        - long_path_start
    )

    validate_long_path_results(
        long_arrays
    )

    save_long_path_results(
        arrays=long_arrays,
        long_path_seed=(
            long_path_seed
        ),
    )

    # -----------------------------------------------------------------
    # Human-readable configuration
    # -----------------------------------------------------------------

    save_config(
        replication_seeds=(
            replication_seeds
        ),
        long_path_seed=(
            long_path_seed
        ),
        monte_carlo_runtime_seconds=(
            monte_carlo_runtime
        ),
        long_path_runtime_seconds=(
            long_path_runtime
        ),
    )

    # -----------------------------------------------------------------
    # Final diagnostics
    # -----------------------------------------------------------------

    print_final_diagnostics(
        arrays=arrays,
        long_arrays=long_arrays,
    )

    # -----------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------

    total_runtime = (
        monte_carlo_runtime
        + long_path_runtime
    )

    print()
    print(
        "=" * 70
    )

    print(
        "EXPERIMENT COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"Monte Carlo runtime: "
        f"{monte_carlo_runtime / 60:.2f} min"
    )

    print(
        f"Long-path runtime: "
        f"{long_path_runtime / 60:.2f} min"
    )

    print(
        f"Total runtime: "
        f"{total_runtime / 60:.2f} min"
    )

    print(
        "\nSaved files:"
    )

    print(
        f"  {RAW_RESULTS_FILE}"
    )

    print(
        f"  {LONG_PATH_FILE}"
    )

    print(
        f"  {SUMMARY_FILE}"
    )

    print(
        f"  {CONFIG_FILE}"
    )

    if PILOT_MODE:
        print()
        print(
            "Pilot mode is active. "
            "Inspect these results before changing "
            "PILOT_MODE to False."
        )


if __name__ == "__main__":
    main()