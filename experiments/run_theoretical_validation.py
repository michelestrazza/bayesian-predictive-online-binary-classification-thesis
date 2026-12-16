"""Monte Carlo validation of the theoretical OGD results.

This script performs the final theoretical-validation experiment used in
Chapter 4 of the thesis.

For each Monte Carlo replication, the script:

1. generates one logistic-regression dataset;
2. runs online gradient descent up to N_MAX;
3. records the OGD estimate at several sample-size checkpoints;
4. computes V_n at those checkpoints;
5. compares V_n with the numerical reference matrix U;
6. constructs marginal credible intervals;
7. computes marginal coverage indicators and interval widths;
8. computes standardized marginal errors;
9. computes the joint Mahalanobis statistic;
10. computes joint credible-set coverage;
11. fits the batch logistic MLE at selected table checkpoints.

After all replications, the script saves:

    results/theoretical_validation/
        monte_carlo_raw.npz
        estimation_summary.csv
        inference_summary.csv
        config.json

The raw NPZ file contains everything required to construct the final
thesis figures without rerunning the simulations.

Run from the repository root with:

    python -m experiments.run_theoretical_validation
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2, norm

from src.batch import fit_batch_logistic_path
from src.inference import (
    compute_u_numerically,
    compute_v_path,
)
from src.ogd import run_ogd
from src.simulation import (
    STANDARD_UNIFORM_BOUND,
    generate_logistic_dataset,
)


# =====================================================================
# Repository paths
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "theoretical_validation"

RAW_RESULTS_FILE = RESULTS_DIR / "monte_carlo_raw.npz"
ESTIMATION_SUMMARY_FILE = RESULTS_DIR / "estimation_summary.csv"
INFERENCE_SUMMARY_FILE = RESULTS_DIR / "inference_summary.csv"
CONFIG_FILE = RESULTS_DIR / "config.json"


# =====================================================================
# Main experiment configuration
# =====================================================================

# True logistic-regression parameter.
BETA_STAR = np.array(
    [0.0, 1.0],
    dtype=float,
)

# OGD initial value.
BETA_INIT = np.zeros_like(BETA_STAR)

# Maximum sample size in each Monte Carlo replication.
N_MAX = 10_000

# Final number of Monte Carlo replications.
N_REPLICATIONS = 5_000

# Master seed. Each replication receives its own independent seed.
BASE_SEED = 2_025

# Nominal credible level = 1 - ALPHA.
ALPHA = 0.05

# Numerical approximation of U.
U_QUADRATURE_NODES = 500

# Number of logarithmically spaced checkpoints used for figures.
N_PLOT_CHECKPOINTS = 30

# Selected sample sizes that will appear explicitly in thesis tables.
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

# Print progress every this many Monte Carlo replications.
PROGRESS_EVERY = 100


# =====================================================================
# Derived configuration
# =====================================================================

DIMENSION = BETA_STAR.size

COEFFICIENT_NAMES = [
    "intercept",
    "slope",
]

if len(COEFFICIENT_NAMES) != DIMENSION:
    raise ValueError(
        "COEFFICIENT_NAMES must have one entry for each coefficient."
    )


def build_inference_checkpoints() -> np.ndarray:
    """Construct checkpoints used for V_n and inference diagnostics.

    A logarithmic grid gives enough resolution for smooth figures while
    avoiding the need to evaluate every sample size.

    The table checkpoints are explicitly included in the final grid.
    """
    plot_checkpoints = np.unique(
        np.rint(
            np.geomspace(
                50,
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

    if checkpoints[-1] != N_MAX:
        checkpoints = np.append(
            checkpoints,
            N_MAX,
        )

    return checkpoints


INFERENCE_CHECKPOINTS = build_inference_checkpoints()

N_INFERENCE_CHECKPOINTS = INFERENCE_CHECKPOINTS.size
N_TABLE_CHECKPOINTS = TABLE_CHECKPOINTS.size

# Indices mapping TABLE_CHECKPOINTS into INFERENCE_CHECKPOINTS.
TABLE_INDICES = np.searchsorted(
    INFERENCE_CHECKPOINTS,
    TABLE_CHECKPOINTS,
)

if not np.array_equal(
    INFERENCE_CHECKPOINTS[TABLE_INDICES],
    TABLE_CHECKPOINTS,
):
    raise RuntimeError(
        "Every table checkpoint must also be an inference checkpoint."
    )


# =====================================================================
# Small helper functions
# =====================================================================

def compute_monte_carlo_se(probability: float, n_replications: int) -> float:
    """Monte Carlo standard error of an estimated probability."""
    return float(
        np.sqrt(
            probability
            * (1.0 - probability)
            / n_replications
        )
    )


def compute_mahalanobis_statistics(
    beta_estimates: np.ndarray,
    v_matrices: np.ndarray,
    checkpoints: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute Mahalanobis statistics and V_n numerical diagnostics.

    For each sample size n, the statistic is

        Q_n =
            n (beta_n - beta_star)^T
              V_n^{-1}
              (beta_n - beta_star).

    If V_n is numerically singular, a Moore-Penrose pseudoinverse is used.

    Returns
    -------
    q_statistics
        Mahalanobis statistics for all checkpoints.
    eigenvalues
        Eigenvalues of V_n at all checkpoints.
    condition_numbers
        Numerical condition number of V_n.
    """
    n_checkpoints = checkpoints.size

    q_statistics = np.full(
        n_checkpoints,
        np.nan,
        dtype=float,
    )

    eigenvalues = np.full(
        (n_checkpoints, DIMENSION),
        np.nan,
        dtype=float,
    )

    condition_numbers = np.full(
        n_checkpoints,
        np.nan,
        dtype=float,
    )

    for index, n in enumerate(checkpoints):
        v_n = v_matrices[index]

        eigvals = np.linalg.eigvalsh(v_n)
        eigenvalues[index] = eigvals

        largest_eigenvalue = float(
            np.max(eigvals)
        )

        smallest_eigenvalue = float(
            np.min(eigvals)
        )

        tolerance = max(
            1e-12,
            1e-10 * largest_eigenvalue,
        )

        if smallest_eigenvalue > tolerance:
            condition_numbers[index] = (
                largest_eigenvalue
                / smallest_eigenvalue
            )

            inverse_v = np.linalg.inv(v_n)

        else:
            condition_numbers[index] = np.inf

            inverse_v = np.linalg.pinv(
                v_n,
                hermitian=True,
            )

        difference = (
            beta_estimates[index]
            - BETA_STAR
        )

        q_statistics[index] = float(
            n
            * difference.T
            @ inverse_v
            @ difference
        )

    return (
        q_statistics,
        eigenvalues,
        condition_numbers,
    )


def compute_interval_quantities(
    beta_estimates: np.ndarray,
    v_matrices: np.ndarray,
    checkpoints: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute marginal interval quantities for one replication.

    Returns
    -------
    lower
        Lower credible-interval bounds.
    upper
        Upper credible-interval bounds.
    widths
        Credible-interval widths.
    coverage
        Indicator of whether beta_star is covered.
    standardized_errors
        Standardized errors

            (beta_n - beta_star) /
            sqrt(V_n[j,j] / n).
    """
    critical_value = float(
        norm.ppf(
            1.0 - ALPHA / 2.0
        )
    )

    marginal_variances = (
        np.diagonal(
            v_matrices,
            axis1=1,
            axis2=2,
        )
        / checkpoints[:, None]
    )

    # Numerical protection against extremely small negative values.
    marginal_variances = np.maximum(
        marginal_variances,
        0.0,
    )

    standard_errors = np.sqrt(
        marginal_variances
    )

    lower = (
        beta_estimates
        - critical_value * standard_errors
    )

    upper = (
        beta_estimates
        + critical_value * standard_errors
    )

    widths = upper - lower

    coverage = (
        (lower <= BETA_STAR)
        & (BETA_STAR <= upper)
    )

    errors = (
        beta_estimates
        - BETA_STAR
    )

    standardized_errors = np.full_like(
        errors,
        np.nan,
        dtype=float,
    )

    np.divide(
        errors,
        standard_errors,
        out=standardized_errors,
        where=standard_errors > 0.0,
    )

    return (
        lower,
        upper,
        widths,
        coverage,
        standardized_errors,
    )


# =====================================================================
# Output arrays
# =====================================================================

def allocate_output_arrays() -> dict[str, np.ndarray]:
    """Allocate arrays holding all Monte Carlo raw results."""

    shape_rcd = (
        N_REPLICATIONS,
        N_INFERENCE_CHECKPOINTS,
        DIMENSION,
    )

    shape_rcdd = (
        N_REPLICATIONS,
        N_INFERENCE_CHECKPOINTS,
        DIMENSION,
        DIMENSION,
    )

    shape_rc = (
        N_REPLICATIONS,
        N_INFERENCE_CHECKPOINTS,
    )

    shape_rtd = (
        N_REPLICATIONS,
        N_TABLE_CHECKPOINTS,
        DIMENSION,
    )

    shape_rt = (
        N_REPLICATIONS,
        N_TABLE_CHECKPOINTS,
    )

    return {
        # OGD
        "ogd_beta": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),

        # V_n
        "v_matrices": np.full(
            shape_rcdd,
            np.nan,
            dtype=float,
        ),
        "v_absolute_error": np.full(
            shape_rc,
            np.nan,
            dtype=float,
        ),
        "v_relative_error": np.full(
            shape_rc,
            np.nan,
            dtype=float,
        ),
        "v_eigenvalues": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),
        "v_condition_number": np.full(
            shape_rc,
            np.nan,
            dtype=float,
        ),

        # Marginal credible intervals
        "ci_lower": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),
        "ci_upper": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),
        "ci_width": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),
        "marginal_coverage": np.zeros(
            shape_rcd,
            dtype=bool,
        ),
        "standardized_errors": np.full(
            shape_rcd,
            np.nan,
            dtype=float,
        ),

        # Joint Gaussian approximation
        "mahalanobis_q": np.full(
            shape_rc,
            np.nan,
            dtype=float,
        ),
        "joint_coverage": np.zeros(
            shape_rc,
            dtype=bool,
        ),

        # Batch estimator
        "batch_beta": np.full(
            shape_rtd,
            np.nan,
            dtype=float,
        ),
        "batch_success": np.zeros(
            shape_rt,
            dtype=bool,
        ),
        "batch_n_iterations": np.zeros(
            shape_rt,
            dtype=np.int64,
        ),
        "batch_objective": np.full(
            shape_rt,
            np.nan,
            dtype=float,
        ),
        "batch_gradient_norm": np.full(
            shape_rt,
            np.nan,
            dtype=float,
        ),
    }


# =====================================================================
# Monte Carlo experiment
# =====================================================================

def run_monte_carlo(
    u_reference: np.ndarray,
    replication_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run all Monte Carlo replications."""
    arrays = allocate_output_arrays()

    u_norm = float(
        np.linalg.norm(
            u_reference,
            ord="fro",
        )
    )

    joint_critical_value = float(
        chi2.ppf(
            1.0 - ALPHA,
            df=DIMENSION,
        )
    )

    start_time = time.perf_counter()

    for replication in range(N_REPLICATIONS):
        rng = np.random.default_rng(
            int(replication_seeds[replication])
        )

        # -------------------------------------------------------------
        # Generate one complete dataset
        # -------------------------------------------------------------

        X, y, _ = generate_logistic_dataset(
            n=N_MAX,
            beta_star=BETA_STAR,
            rng=rng,
        )

        # -------------------------------------------------------------
        # Run OGD once up to N_MAX
        # -------------------------------------------------------------

        beta_history = run_ogd(
            X=X,
            y=y,
            beta_init=BETA_INIT,
        )

        beta_at_checkpoints = beta_history[
            INFERENCE_CHECKPOINTS
        ]

        arrays["ogd_beta"][replication] = (
            beta_at_checkpoints
        )

        # -------------------------------------------------------------
        # Compute V_n along the trajectory
        # -------------------------------------------------------------

        v_path = compute_v_path(
            beta_history=beta_history,
            checkpoints=INFERENCE_CHECKPOINTS,
        )

        arrays["v_matrices"][replication] = v_path

        differences_from_u = (
            v_path
            - u_reference[None, :, :]
        )

        absolute_v_errors = np.linalg.norm(
            differences_from_u,
            axis=(1, 2),
        )

        relative_v_errors = (
            absolute_v_errors
            / u_norm
        )

        arrays[
            "v_absolute_error"
        ][replication] = absolute_v_errors

        arrays[
            "v_relative_error"
        ][replication] = relative_v_errors

        # -------------------------------------------------------------
        # Marginal credible intervals
        # -------------------------------------------------------------

        (
            lower,
            upper,
            widths,
            marginal_coverage,
            standardized_errors,
        ) = compute_interval_quantities(
            beta_estimates=beta_at_checkpoints,
            v_matrices=v_path,
            checkpoints=INFERENCE_CHECKPOINTS,
        )

        arrays["ci_lower"][replication] = lower
        arrays["ci_upper"][replication] = upper
        arrays["ci_width"][replication] = widths

        arrays[
            "marginal_coverage"
        ][replication] = marginal_coverage

        arrays[
            "standardized_errors"
        ][replication] = standardized_errors

        # -------------------------------------------------------------
        # Joint Mahalanobis statistic
        # -------------------------------------------------------------

        (
            q_statistics,
            eigenvalues,
            condition_numbers,
        ) = compute_mahalanobis_statistics(
            beta_estimates=beta_at_checkpoints,
            v_matrices=v_path,
            checkpoints=INFERENCE_CHECKPOINTS,
        )

        arrays[
            "mahalanobis_q"
        ][replication] = q_statistics

        arrays[
            "v_eigenvalues"
        ][replication] = eigenvalues

        arrays[
            "v_condition_number"
        ][replication] = condition_numbers

        arrays[
            "joint_coverage"
        ][replication] = (
            q_statistics
            <= joint_critical_value
        )

        # -------------------------------------------------------------
        # Batch logistic-regression benchmark
        # -------------------------------------------------------------

        batch_result = fit_batch_logistic_path(
            X=X,
            y=y,
            checkpoints=TABLE_CHECKPOINTS,
            beta_init=BETA_INIT,
        )

        arrays[
            "batch_beta"
        ][replication] = batch_result.beta_hats

        arrays[
            "batch_success"
        ][replication] = batch_result.success

        arrays[
            "batch_n_iterations"
        ][replication] = batch_result.n_iterations

        arrays[
            "batch_objective"
        ][replication] = batch_result.objective_values

        arrays[
            "batch_gradient_norm"
        ][replication] = batch_result.gradient_norms

        # -------------------------------------------------------------
        # Progress report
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
                N_REPLICATIONS - completed
            ) * seconds_per_replication

            print(
                f"[{completed:5d}/{N_REPLICATIONS}] "
                f"elapsed={elapsed / 60:.1f} min | "
                f"estimated remaining={remaining / 60:.1f} min"
            )

    return arrays


# =====================================================================
# Estimation summary: OGD versus batch MLE
# =====================================================================

def build_estimation_summary(
    arrays: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Create the thesis table comparing OGD and batch estimation."""

    ogd_at_table = arrays[
        "ogd_beta"
    ][:, TABLE_INDICES, :]

    batch_beta = arrays["batch_beta"]
    batch_success = arrays["batch_success"]

    rows: list[dict[str, float | int | str]] = []

    for checkpoint_index, n in enumerate(
        TABLE_CHECKPOINTS
    ):
        successful_batch = (
            batch_success[:, checkpoint_index]
        )

        batch_success_rate = float(
            np.mean(successful_batch)
        )

        for coefficient_index in range(DIMENSION):
            true_value = float(
                BETA_STAR[coefficient_index]
            )

            # ---------------------------------------------------------
            # OGD
            # ---------------------------------------------------------

            ogd_estimates = ogd_at_table[
                :,
                checkpoint_index,
                coefficient_index,
            ]

            ogd_errors = (
                ogd_estimates
                - true_value
            )

            ogd_bias = float(
                np.mean(ogd_errors)
            )

            ogd_rmse = float(
                np.sqrt(
                    np.mean(
                        ogd_errors**2
                    )
                )
            )

            # ---------------------------------------------------------
            # Batch MLE
            # ---------------------------------------------------------

            valid_batch_estimates = batch_beta[
                successful_batch,
                checkpoint_index,
                coefficient_index,
            ]

            if valid_batch_estimates.size > 0:
                batch_errors = (
                    valid_batch_estimates
                    - true_value
                )

                batch_bias = float(
                    np.mean(batch_errors)
                )

                batch_rmse = float(
                    np.sqrt(
                        np.mean(
                            batch_errors**2
                        )
                    )
                )
            else:
                batch_bias = np.nan
                batch_rmse = np.nan

            if (
                np.isfinite(batch_rmse)
                and batch_rmse > 0.0
            ):
                rmse_ratio = (
                    ogd_rmse / batch_rmse
                )
            else:
                rmse_ratio = np.nan

            rows.append(
                {
                    "n": int(n),
                    "coefficient": (
                        COEFFICIENT_NAMES[
                            coefficient_index
                        ]
                    ),
                    "beta_star": true_value,
                    "ogd_bias": ogd_bias,
                    "ogd_rmse": ogd_rmse,
                    "batch_bias": batch_bias,
                    "batch_rmse": batch_rmse,
                    "ogd_to_batch_rmse_ratio": (
                        rmse_ratio
                    ),
                    "batch_success_rate": (
                        batch_success_rate
                    ),
                    "n_batch_successful": int(
                        np.sum(successful_batch)
                    ),
                }
            )

    return pd.DataFrame(rows)


# =====================================================================
# Inference summary
# =====================================================================

def build_inference_summary(
    arrays: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Create summary statistics for V_n and credible intervals."""

    rows: list[dict[str, float | int]] = []

    for checkpoint_index, n in enumerate(
        INFERENCE_CHECKPOINTS
    ):
        relative_errors = arrays[
            "v_relative_error"
        ][:, checkpoint_index]

        absolute_errors = arrays[
            "v_absolute_error"
        ][:, checkpoint_index]

        q_values = arrays[
            "mahalanobis_q"
        ][:, checkpoint_index]

        joint_indicators = arrays[
            "joint_coverage"
        ][:, checkpoint_index]

        joint_coverage = float(
            np.mean(joint_indicators)
        )

        joint_mcse = compute_monte_carlo_se(
            joint_coverage,
            N_REPLICATIONS,
        )

        condition_numbers = arrays[
            "v_condition_number"
        ][:, checkpoint_index]

        finite_condition_numbers = np.where(
            np.isfinite(condition_numbers),
            condition_numbers,
            np.nan,
        )

        row: dict[str, float | int] = {
            "n": int(n),

            # V_n versus U
            "v_relative_error_mean": float(
                np.mean(relative_errors)
            ),
            "v_relative_error_median": float(
                np.median(relative_errors)
            ),
            "v_relative_error_p10": float(
                np.quantile(
                    relative_errors,
                    0.10,
                )
            ),
            "v_relative_error_p90": float(
                np.quantile(
                    relative_errors,
                    0.90,
                )
            ),
            "v_absolute_error_median": float(
                np.median(absolute_errors)
            ),

            # Joint Gaussian diagnostic
            "mahalanobis_q_mean": float(
                np.mean(q_values)
            ),
            "mahalanobis_q_median": float(
                np.median(q_values)
            ),

            # Joint coverage
            "joint_coverage": joint_coverage,
            "joint_coverage_mcse": joint_mcse,

            # Numerical diagnostic for V_n
            "v_condition_number_median": float(
                np.nanmedian(
                    finite_condition_numbers
                )
            ),
            "v_singular_fraction": float(
                np.mean(
                    ~np.isfinite(
                        condition_numbers
                    )
                )
            ),
        }

        # -------------------------------------------------------------
        # Marginal credible intervals
        # -------------------------------------------------------------

        for coefficient_index, name in enumerate(
            COEFFICIENT_NAMES
        ):
            coverage_indicators = arrays[
                "marginal_coverage"
            ][
                :,
                checkpoint_index,
                coefficient_index,
            ]

            coverage = float(
                np.mean(
                    coverage_indicators
                )
            )

            coverage_mcse = (
                compute_monte_carlo_se(
                    coverage,
                    N_REPLICATIONS,
                )
            )

            widths = arrays[
                "ci_width"
            ][
                :,
                checkpoint_index,
                coefficient_index,
            ]

            row[
                f"coverage_{name}"
            ] = coverage

            row[
                f"coverage_mcse_{name}"
            ] = coverage_mcse

            row[
                f"mean_width_{name}"
            ] = float(
                np.mean(widths)
            )

            row[
                f"median_width_{name}"
            ] = float(
                np.median(widths)
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =====================================================================
# Validation checks
# =====================================================================

def validate_monte_carlo_results(
    arrays: dict[str, np.ndarray],
    u_reference: np.ndarray,
) -> None:
    """Check the main raw outputs before saving thesis results."""

    if not np.all(
        np.isfinite(
            arrays["ogd_beta"]
        )
    ):
        raise RuntimeError(
            "Nonfinite OGD estimates were found."
        )

    if not np.all(
        np.isfinite(
            arrays["v_matrices"]
        )
    ):
        raise RuntimeError(
            "Nonfinite V_n matrices were found."
        )

    if not np.all(
        np.isfinite(
            arrays["v_relative_error"]
        )
    ):
        raise RuntimeError(
            "Nonfinite relative V_n errors were found."
        )

    if not np.all(
        np.isfinite(
            arrays["ci_lower"]
        )
    ):
        raise RuntimeError(
            "Nonfinite credible-interval lower bounds were found."
        )

    if not np.all(
        np.isfinite(
            arrays["ci_upper"]
        )
    ):
        raise RuntimeError(
            "Nonfinite credible-interval upper bounds were found."
        )

    if not np.all(
        np.isfinite(
            arrays["mahalanobis_q"]
        )
    ):
        raise RuntimeError(
            "Nonfinite Mahalanobis statistics were found."
        )

    if not np.allclose(
        u_reference,
        u_reference.T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise RuntimeError(
            "The numerical U matrix is not symmetric."
        )

    u_eigenvalues = np.linalg.eigvalsh(
        u_reference
    )

    if not np.all(
        u_eigenvalues > 0.0
    ):
        raise RuntimeError(
            "The numerical U matrix is not positive definite."
        )

    final_batch_success_rate = float(
        np.mean(
            arrays["batch_success"][:, -1]
        )
    )

    print()
    print("Monte Carlo validation checks")
    print("-" * 60)
    print("[PASS] All OGD estimates are finite.")
    print("[PASS] All V_n matrices are finite.")
    print("[PASS] All V_n relative errors are finite.")
    print("[PASS] All credible intervals are finite.")
    print("[PASS] All Mahalanobis statistics are finite.")
    print("[PASS] U is symmetric and positive definite.")
    print(
        "Batch success rate at n = "
        f"{TABLE_CHECKPOINTS[-1]}: "
        f"{100 * final_batch_success_rate:.2f}%"
    )


# =====================================================================
# Saving
# =====================================================================

def save_raw_results(
    arrays: dict[str, np.ndarray],
    replication_seeds: np.ndarray,
    u_reference: np.ndarray,
) -> None:
    """Save all raw simulation quantities required for later figures."""

    np.savez_compressed(
        RAW_RESULTS_FILE,

        # Configuration
        beta_star=BETA_STAR,
        beta_init=BETA_INIT,
        inference_checkpoints=(
            INFERENCE_CHECKPOINTS
        ),
        table_checkpoints=TABLE_CHECKPOINTS,
        replication_seeds=replication_seeds,
        n_replications=np.array(
            N_REPLICATIONS
        ),
        n_max=np.array(N_MAX),
        alpha=np.array(ALPHA),

        # Theoretical reference matrix
        U_reference=u_reference,

        # OGD estimation
        ogd_beta=arrays["ogd_beta"],

        # V_n
        V_n=arrays["v_matrices"],
        V_absolute_error=(
            arrays["v_absolute_error"]
        ),
        V_relative_error=(
            arrays["v_relative_error"]
        ),
        V_eigenvalues=(
            arrays["v_eigenvalues"]
        ),
        V_condition_number=(
            arrays["v_condition_number"]
        ),

        # Marginal credible intervals
        ci_lower=arrays["ci_lower"],
        ci_upper=arrays["ci_upper"],
        ci_width=arrays["ci_width"],
        marginal_coverage=(
            arrays["marginal_coverage"]
        ),
        standardized_errors=(
            arrays["standardized_errors"]
        ),

        # Joint Gaussian approximation
        mahalanobis_q=(
            arrays["mahalanobis_q"]
        ),
        joint_coverage=(
            arrays["joint_coverage"]
        ),

        # Batch logistic benchmark
        batch_beta=arrays["batch_beta"],
        batch_success=(
            arrays["batch_success"]
        ),
        batch_n_iterations=(
            arrays["batch_n_iterations"]
        ),
        batch_objective=(
            arrays["batch_objective"]
        ),
        batch_gradient_norm=(
            arrays["batch_gradient_norm"]
        ),
    )


def save_config(
    replication_seeds: np.ndarray,
) -> None:
    """Save a human-readable description of the final experiment."""

    config = {
        "experiment": (
            "theoretical_validation_monte_carlo"
        ),
        "beta_star": BETA_STAR.tolist(),
        "beta_init": BETA_INIT.tolist(),
        "dimension": DIMENSION,
        "coefficient_names": COEFFICIENT_NAMES,

        "n_max": N_MAX,
        "n_replications": N_REPLICATIONS,
        "base_seed": BASE_SEED,

        "alpha": ALPHA,
        "credible_level": 1.0 - ALPHA,

        "learning_rate": (
            "1 / (n * log(2))"
        ),

        "covariate_distribution": {
            "name": "standardized_uniform",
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
            "mean": 0.0,
            "variance": 1.0,
        },

        "intercept_included": True,

        "u_computation": {
            "method": "gauss_legendre",
            "n_nodes": U_QUADRATURE_NODES,
            "evaluated_at": "beta_star",
        },

        "table_checkpoints": (
            TABLE_CHECKPOINTS.tolist()
        ),

        "inference_checkpoints": (
            INFERENCE_CHECKPOINTS.tolist()
        ),

        "n_plot_checkpoints_requested": (
            N_PLOT_CHECKPOINTS
        ),

        "batch_estimator": {
            "method": (
                "logistic maximum likelihood"
            ),
            "optimizer": "L-BFGS-B",
            "warm_start": True,
        },

        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },

        # Store enough information to verify that seeds were generated.
        "first_five_replication_seeds": (
            replication_seeds[:5].tolist()
        ),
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
# Main
# =====================================================================

def main() -> None:
    """Run the full thesis-quality Monte Carlo experiment."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 70)
    print("THEORETICAL VALIDATION: MONTE CARLO EXPERIMENT")
    print("=" * 70)

    print("\nConfiguration")
    print("-" * 70)
    print(f"beta_star: {BETA_STAR}")
    print(f"beta_init: {BETA_INIT}")
    print(f"Maximum sample size: {N_MAX}")
    print(
        f"Monte Carlo replications: "
        f"{N_REPLICATIONS}"
    )
    print(
        "Table checkpoints: "
        f"{TABLE_CHECKPOINTS}"
    )
    print(
        "Number of inference checkpoints: "
        f"{N_INFERENCE_CHECKPOINTS}"
    )
    print(
        "Inference checkpoints: "
        f"{INFERENCE_CHECKPOINTS}"
    )

    # -----------------------------------------------------------------
    # Compute the numerical reference U only once.
    # -----------------------------------------------------------------

    print("\nComputing numerical reference matrix U...")

    u_reference = compute_u_numerically(
        beta=BETA_STAR,
        method="gauss_legendre",
        uniform_bound=STANDARD_UNIFORM_BOUND,
        n_nodes=U_QUADRATURE_NODES,
    )

    print("U =")
    print(u_reference)

    print(
        "\nEigenvalues of U: "
        f"{np.linalg.eigvalsh(u_reference)}"
    )

    # -----------------------------------------------------------------
    # Reproducible independent replication seeds.
    # -----------------------------------------------------------------

    master_rng = np.random.default_rng(
        BASE_SEED
    )

    replication_seeds = master_rng.integers(
        low=0,
        high=np.iinfo(np.int64).max,
        size=N_REPLICATIONS,
        dtype=np.int64,
    )

    # -----------------------------------------------------------------
    # Run the experiment.
    # -----------------------------------------------------------------

    print()
    print(
        "Starting Monte Carlo experiment. "
        "This is the final large simulation."
    )
    print()

    total_start = time.perf_counter()

    arrays = run_monte_carlo(
        u_reference=u_reference,
        replication_seeds=replication_seeds,
    )

    total_elapsed = (
        time.perf_counter()
        - total_start
    )

    # -----------------------------------------------------------------
    # Validate raw outputs.
    # -----------------------------------------------------------------

    validate_monte_carlo_results(
        arrays=arrays,
        u_reference=u_reference,
    )

    # -----------------------------------------------------------------
    # Build thesis-ready tables.
    # -----------------------------------------------------------------

    estimation_summary = (
        build_estimation_summary(
            arrays=arrays,
        )
    )

    inference_summary = (
        build_inference_summary(
            arrays=arrays,
        )
    )

    # -----------------------------------------------------------------
    # Save everything.
    # -----------------------------------------------------------------

    print("\nSaving raw Monte Carlo results...")

    save_raw_results(
        arrays=arrays,
        replication_seeds=replication_seeds,
        u_reference=u_reference,
    )

    estimation_summary.to_csv(
        ESTIMATION_SUMMARY_FILE,
        index=False,
    )

    inference_summary.to_csv(
        INFERENCE_SUMMARY_FILE,
        index=False,
    )

    save_config(
        replication_seeds=replication_seeds,
    )

    # -----------------------------------------------------------------
    # Print the most important final results.
    # -----------------------------------------------------------------

    print()
    print("=" * 70)
    print("ESTIMATION SUMMARY")
    print("=" * 70)

    print(
        estimation_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print()
    print("=" * 70)
    print("INFERENCE SUMMARY AT TABLE CHECKPOINTS")
    print("=" * 70)

    inference_table = inference_summary[
        inference_summary["n"].isin(
            TABLE_CHECKPOINTS
        )
    ]

    display_columns = [
        "n",
        "v_relative_error_median",
        "coverage_intercept",
        "coverage_slope",
        "joint_coverage",
        "mean_width_intercept",
        "mean_width_slope",
    ]

    print(
        inference_table[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    final_index = -1

    print()
    print("=" * 70)
    print("FINAL CHECKPOINT")
    print("=" * 70)

    print(
        "n = "
        f"{INFERENCE_CHECKPOINTS[final_index]}"
    )

    print(
        "Median relative Frobenius error of V_n: "
        f"{np.median(arrays['v_relative_error'][:, final_index]):.6f}"
    )

    for coefficient_index, name in enumerate(
        COEFFICIENT_NAMES
    ):
        coverage = np.mean(
            arrays[
                "marginal_coverage"
            ][
                :,
                final_index,
                coefficient_index,
            ]
        )

        print(
            f"Coverage ({name}): "
            f"{100 * coverage:.2f}%"
        )

    joint_coverage = np.mean(
        arrays[
            "joint_coverage"
        ][:, final_index]
    )

    print(
        "Joint coverage: "
        f"{100 * joint_coverage:.2f}%"
    )

    print(
        "Mean Mahalanobis Q: "
        f"{np.mean(arrays['mahalanobis_q'][:, final_index]):.6f}"
    )

    print(
        "Theoretical mean of chi-square("
        f"{DIMENSION}): {DIMENSION:.6f}"
    )

    print()
    print("=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(
        RAW_RESULTS_FILE.relative_to(ROOT)
    )
    print(
        ESTIMATION_SUMMARY_FILE.relative_to(ROOT)
    )
    print(
        INFERENCE_SUMMARY_FILE.relative_to(ROOT)
    )
    print(
        CONFIG_FILE.relative_to(ROOT)
    )

    print()
    print(
        "Total runtime: "
        f"{total_elapsed / 60:.1f} minutes"
    )

    print()
    print(
        "Monte Carlo experiment completed successfully."
    )
    print()


if __name__ == "__main__":
    main()