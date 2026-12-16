"""Inference utilities for the OGD simulation.

This module contains functions to:

1. compute the empirical covariance estimator V_n;
2. construct marginal asymptotic credible intervals;
3. evaluate whether beta_star belongs to each marginal interval;
4. compute the reference matrix U numerically;
5. assess the finite-sample convergence of V_n towards U.

For the logistic OGD recursion with learning rate

    gamma_n = 1 / (n * log(2)),

the matrices are

    V_n = (1 / n) * sum_{k=1}^n
          k^2 (beta_k - beta_{k-1})(beta_k - beta_{k-1})^T

and

    U(beta) = (log(2))^(-2)
              E[
                  X X^T
                  g(X, beta)
                  (1 - g(X, beta))
              ].

The asymptotic covariance used for credible intervals is V_n / n.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from .ogd import sigmoid


STANDARD_UNIFORM_BOUND = np.sqrt(3.0)


def _validate_beta_history(
    beta_history: ArrayLike,
) -> NDArray[np.float64]:
    """Validate and convert a parameter trajectory."""
    history = np.asarray(beta_history, dtype=float)

    if history.ndim != 2:
        raise ValueError(
            "beta_history must be a two-dimensional array."
        )

    if history.shape[0] < 2:
        raise ValueError(
            "beta_history must contain beta_0 and at least beta_1."
        )

    if history.shape[1] < 1:
        raise ValueError(
            "beta_history must contain at least one coefficient."
        )

    if not np.all(np.isfinite(history)):
        raise ValueError(
            "beta_history must contain only finite values."
        )

    return history


def _validate_checkpoints(
    checkpoints: ArrayLike,
    n_updates: int,
) -> NDArray[np.int64]:
    """Validate sample-size checkpoints."""
    checkpoint_array = np.asarray(checkpoints)

    if checkpoint_array.ndim != 1:
        raise ValueError(
            "checkpoints must be a one-dimensional array."
        )

    if checkpoint_array.size == 0:
        raise ValueError(
            "checkpoints must contain at least one value."
        )

    if not np.all(np.isfinite(checkpoint_array)):
        raise ValueError(
            "checkpoints must contain only finite values."
        )

    if not np.all(
        checkpoint_array == np.floor(checkpoint_array)
    ):
        raise ValueError(
            "Every checkpoint must be an integer."
        )

    checkpoint_array = checkpoint_array.astype(np.int64)

    if np.any(checkpoint_array < 1):
        raise ValueError(
            "Every checkpoint must be at least 1."
        )

    if np.any(checkpoint_array > n_updates):
        raise ValueError(
            "A checkpoint cannot exceed the number of OGD updates. "
            f"The maximum allowed value is {n_updates}."
        )

    if np.any(np.diff(checkpoint_array) <= 0):
        raise ValueError(
            "checkpoints must be strictly increasing."
        )

    return checkpoint_array


def compute_v_n(
    beta_history: ArrayLike,
) -> NDArray[np.float64]:
    """Compute the empirical covariance estimator V_n.

    Given the parameter trajectory

        beta_0, beta_1, ..., beta_n,

    this function computes

        V_n = (1 / n) * sum_{k=1}^n
              k^2
              (beta_k - beta_{k-1})
              (beta_k - beta_{k-1})^T.

    Parameters
    ----------
    beta_history
        Array with shape ``(n + 1, d)``. Row zero contains beta_0
        and row k contains beta_k.

    Returns
    -------
    numpy.ndarray
        The matrix V_n with shape ``(d, d)``.
    """
    history = _validate_beta_history(beta_history)

    updates = np.diff(history, axis=0)
    n = updates.shape[0]

    iteration_numbers = np.arange(
        1,
        n + 1,
        dtype=float,
    )[:, None]

    scaled_updates = iteration_numbers * updates

    v_n = scaled_updates.T @ scaled_updates / n

    return v_n


def compute_v_path(
    beta_history: ArrayLike,
    checkpoints: ArrayLike,
) -> NDArray[np.float64]:
    """Compute V_n at several sample-size checkpoints.

    This function computes the sequence of matrices efficiently, without
    repeatedly recalculating the whole sum from the beginning.

    Parameters
    ----------
    beta_history
        Array with shape ``(N + 1, d)``.
    checkpoints
        Strictly increasing sample sizes at which V_n is required.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(K, d, d)``, where K is the number of
        checkpoints.
    """
    history = _validate_beta_history(beta_history)

    n_updates = history.shape[0] - 1

    checkpoint_array = _validate_checkpoints(
        checkpoints=checkpoints,
        n_updates=n_updates,
    )

    updates = np.diff(history, axis=0)

    iteration_numbers = np.arange(
        1,
        n_updates + 1,
        dtype=float,
    )[:, None]

    scaled_updates = iteration_numbers * updates

    outer_products = np.einsum(
        "ni,nj->nij",
        scaled_updates,
        scaled_updates,
    )

    cumulative_outer_products = np.cumsum(
        outer_products,
        axis=0,
    )

    selected_sums = cumulative_outer_products[
        checkpoint_array - 1
    ]

    v_path = (
        selected_sums
        / checkpoint_array[:, None, None]
    )

    return v_path


def marginal_credible_intervals(
    beta_n: ArrayLike,
    v_n: ArrayLike,
    n: int,
    alpha: float = 0.05,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Construct marginal asymptotic credible intervals.

    The Gaussian approximation is

        beta | data approximately Normal(beta_n, V_n / n).

    Therefore, the marginal interval for coefficient j is

        beta_{n,j}
        +/- z_{1-alpha/2} sqrt(V_{n,jj} / n).

    Parameters
    ----------
    beta_n
        Current coefficient vector with shape ``(d,)``.
    v_n
        Matrix V_n with shape ``(d, d)``.
    n
        Number of observations used to compute beta_n and V_n.
    alpha
        Tail probability. The default ``alpha=0.05`` gives 95 percent
        credible intervals.

    Returns
    -------
    lower
        Lower marginal bounds.
    upper
        Upper marginal bounds.
    standard_errors
        Marginal posterior standard deviations based on V_n / n.
    """
    beta_array = np.asarray(beta_n, dtype=float)
    v_array = np.asarray(v_n, dtype=float)

    if beta_array.ndim != 1 or beta_array.size == 0:
        raise ValueError(
            "beta_n must be a nonempty one-dimensional array."
        )

    dimension = beta_array.size

    if v_array.shape != (dimension, dimension):
        raise ValueError(
            "v_n must be a square matrix compatible with beta_n."
        )

    if not np.all(np.isfinite(beta_array)):
        raise ValueError(
            "beta_n must contain only finite values."
        )

    if not np.all(np.isfinite(v_array)):
        raise ValueError(
            "v_n must contain only finite values."
        )

    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(
            "n must be a positive integer."
        )

    if not 0.0 < alpha < 1.0:
        raise ValueError(
            "alpha must lie strictly between 0 and 1."
        )

    if not np.allclose(
        v_array,
        v_array.T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError(
            "v_n must be symmetric."
        )

    posterior_covariance = v_array / n
    marginal_variances = np.diag(posterior_covariance)

    numerical_tolerance = 1e-12

    if np.any(
        marginal_variances < -numerical_tolerance
    ):
        raise ValueError(
            "v_n contains a negative marginal variance."
        )

    marginal_variances = np.clip(
        marginal_variances,
        a_min=0.0,
        a_max=None,
    )

    standard_errors = np.sqrt(marginal_variances)

    critical_value = float(
        norm.ppf(1.0 - alpha / 2.0)
    )

    lower = (
        beta_array
        - critical_value * standard_errors
    )

    upper = (
        beta_array
        + critical_value * standard_errors
    )

    return lower, upper, standard_errors


def marginal_coverage(
    beta_star: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
) -> NDArray[np.bool_]:
    """Check whether beta_star lies in the marginal intervals.

    The result is computed separately for every coefficient.

    Parameters
    ----------
    beta_star
        True parameter vector.
    lower
        Lower interval bounds.
    upper
        Upper interval bounds.

    Returns
    -------
    numpy.ndarray
        Boolean vector. Entry j is ``True`` when beta_star[j] lies
        inside its marginal credible interval.
    """
    beta_star_array = np.asarray(beta_star, dtype=float)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)

    if beta_star_array.ndim != 1:
        raise ValueError(
            "beta_star must be one-dimensional."
        )

    if lower_array.ndim != 1:
        raise ValueError(
            "lower must be one-dimensional."
        )

    if upper_array.ndim != 1:
        raise ValueError(
            "upper must be one-dimensional."
        )

    if not (
        beta_star_array.shape
        == lower_array.shape
        == upper_array.shape
    ):
        raise ValueError(
            "beta_star, lower, and upper must have the same shape."
        )

    if not np.all(np.isfinite(beta_star_array)):
        raise ValueError(
            "beta_star must contain only finite values."
        )

    if not np.all(np.isfinite(lower_array)):
        raise ValueError(
            "lower must contain only finite values."
        )

    if not np.all(np.isfinite(upper_array)):
        raise ValueError(
            "upper must contain only finite values."
        )

    if np.any(lower_array > upper_array):
        raise ValueError(
            "Every lower bound must be smaller than or equal to "
            "its corresponding upper bound."
        )

    coverage = (
        (lower_array <= beta_star_array)
        & (beta_star_array <= upper_array)
    )

    return coverage


def compute_u_numerically(
    beta: ArrayLike,
    *,
    method: str = "gauss_legendre",
    uniform_bound: float = STANDARD_UNIFORM_BOUND,
    n_nodes: int = 200,
    n_samples: int = 1_000_000,
    rng: np.random.Generator | None = None,
    batch_size: int = 100_000,
) -> NDArray[np.float64]:
    """Compute the matrix U numerically.

    The matrix is

        U(beta) = (log(2))^(-2)
                  E[
                      X X^T
                      g(X, beta)
                      (1 - g(X, beta))
                  ].

    The first component of X is assumed to be the intercept. The other
    covariates are assumed independent and distributed as

        Uniform(-uniform_bound, uniform_bound).

    Two numerical methods are available.

    ``gauss_legendre``
        Deterministic Gauss-Legendre quadrature. This method is currently
        implemented for two coefficients: one intercept and one covariate.

    ``monte_carlo``
        Monte Carlo integration. This method supports any parameter
        dimension.

    Parameters
    ----------
    beta
        Parameter value at which U is evaluated. For the theoretical
        validation experiment, pass ``beta_star``.
    method
        Either ``"gauss_legendre"`` or ``"monte_carlo"``.
    uniform_bound
        Absolute bound of the uniform covariate distribution. The default
        is sqrt(3), which gives variance one.
    n_nodes
        Number of Gauss-Legendre quadrature nodes.
    n_samples
        Number of Monte Carlo draws.
    rng
        NumPy random-number generator required for Monte Carlo integration.
    batch_size
        Number of Monte Carlo observations generated at once.

    Returns
    -------
    numpy.ndarray
        Numerical approximation of U.
    """
    beta_array = np.asarray(beta, dtype=float)

    if beta_array.ndim != 1 or beta_array.size == 0:
        raise ValueError(
            "beta must be a nonempty one-dimensional array."
        )

    if not np.all(np.isfinite(beta_array)):
        raise ValueError(
            "beta must contain only finite values."
        )

    if (
        not np.isfinite(uniform_bound)
        or uniform_bound <= 0.0
    ):
        raise ValueError(
            "uniform_bound must be positive and finite."
        )

    normalized_method = (
        method.lower()
        .strip()
        .replace("-", "_")
    )

    learning_rate_factor = 1.0 / np.log(2.0) ** 2

    if normalized_method == "gauss_legendre":
        if beta_array.size != 2:
            raise ValueError(
                "Gauss-Legendre quadrature currently supports exactly "
                "two coefficients: one intercept and one covariate. "
                "Use method='monte_carlo' for higher dimensions."
            )

        if (
            not isinstance(n_nodes, (int, np.integer))
            or n_nodes < 2
        ):
            raise ValueError(
                "n_nodes must be an integer greater than or equal to 2."
            )

        nodes, weights = leggauss(n_nodes)

        covariate_values = uniform_bound * nodes

        X = np.column_stack(
            (
                np.ones(n_nodes, dtype=float),
                covariate_values,
            )
        )

        probabilities = np.asarray(
            sigmoid(X @ beta_array),
            dtype=float,
        )

        bernoulli_variances = (
            probabilities
            * (1.0 - probabilities)
        )

        # If Z ~ Uniform(-a, a), then
        #
        # E[f(Z)] = (1 / 2) integral_{-1}^{1} f(a t) dt.
        expectation_weights = weights / 2.0

        weighted_variances = (
            expectation_weights
            * bernoulli_variances
        )

        u_matrix = learning_rate_factor * np.einsum(
            "n,ni,nj->ij",
            weighted_variances,
            X,
            X,
        )

        return u_matrix

    if normalized_method == "monte_carlo":
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be supplied when method='monte_carlo'."
            )

        if (
            not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError(
                "n_samples must be a positive integer."
            )

        if (
            not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError(
                "batch_size must be a positive integer."
            )

        dimension = beta_array.size
        n_covariates = dimension - 1

        accumulated_matrix = np.zeros(
            shape=(dimension, dimension),
            dtype=float,
        )

        generated_samples = 0

        while generated_samples < n_samples:
            current_batch_size = min(
                batch_size,
                n_samples - generated_samples,
            )

            X = np.ones(
                shape=(current_batch_size, dimension),
                dtype=float,
            )

            if n_covariates > 0:
                X[:, 1:] = rng.uniform(
                    low=-uniform_bound,
                    high=uniform_bound,
                    size=(
                        current_batch_size,
                        n_covariates,
                    ),
                )

            probabilities = np.asarray(
                sigmoid(X @ beta_array),
                dtype=float,
            )

            bernoulli_variances = (
                probabilities
                * (1.0 - probabilities)
            )

            accumulated_matrix += np.einsum(
                "n,ni,nj->ij",
                bernoulli_variances,
                X,
                X,
            )

            generated_samples += current_batch_size

        u_matrix = (
            learning_rate_factor
            * accumulated_matrix
            / n_samples
        )

        return u_matrix

    raise ValueError(
        "method must be either 'gauss_legendre' or 'monte_carlo'."
    )


def frobenius_error(
    matrix: ArrayLike,
    reference: ArrayLike,
    *,
    relative: bool = False,
) -> float:
    """Compute the Frobenius distance from a reference matrix.

    Parameters
    ----------
    matrix
        Matrix being evaluated.
    reference
        Reference matrix.
    relative
        If ``True``, divide the Frobenius distance by the Frobenius
        norm of the reference matrix.

    Returns
    -------
    float
        Absolute or relative Frobenius error.
    """
    matrix_array = np.asarray(matrix, dtype=float)
    reference_array = np.asarray(reference, dtype=float)

    if (
        matrix_array.ndim != 2
        or matrix_array.shape[0] != matrix_array.shape[1]
    ):
        raise ValueError(
            "matrix must be square."
        )

    if reference_array.shape != matrix_array.shape:
        raise ValueError(
            "matrix and reference must have the same shape."
        )

    if not np.all(np.isfinite(matrix_array)):
        raise ValueError(
            "matrix must contain only finite values."
        )

    if not np.all(np.isfinite(reference_array)):
        raise ValueError(
            "reference must contain only finite values."
        )

    error = float(
        np.linalg.norm(
            matrix_array - reference_array,
            ord="fro",
        )
    )

    if not relative:
        return error

    reference_norm = float(
        np.linalg.norm(
            reference_array,
            ord="fro",
        )
    )

    if reference_norm == 0.0:
        raise ValueError(
            "Relative error is undefined when the reference matrix "
            "has Frobenius norm zero."
        )

    return error / reference_norm


def assess_v_convergence(
    beta_history: ArrayLike,
    u_reference: ArrayLike,
    *,
    checkpoints: ArrayLike | None = None,
    relative_tolerance: float = 0.10,
    n_default_checkpoints: int = 50,
    tail_fraction: float = 0.50,
) -> dict[str, Any]:
    """Assess whether the numerical behavior of V_n is consistent with convergence.

    The function compares V_n with a numerical reference matrix U at several
    sample sizes. It computes

        ||V_n - U||_F

    and the relative error

        ||V_n - U||_F / ||U||_F.

    A log-log slope is fitted to the relative errors over the final part of
    the sequence. The diagnostic is declared successful when:

    1. the estimated tail slope is negative;
    2. the final relative error is below ``relative_tolerance``.

    This is a finite-sample numerical diagnostic, not a mathematical proof of
    convergence.

    Parameters
    ----------
    beta_history
        Complete OGD trajectory with shape ``(N + 1, d)``.
    u_reference
        Numerical reference matrix U with shape ``(d, d)``.
    checkpoints
        Sample sizes at which V_n is compared with U. If ``None``,
        logarithmically spaced checkpoints are generated automatically.
    relative_tolerance
        Maximum accepted final relative Frobenius error.
    n_default_checkpoints
        Approximate number of automatically generated checkpoints.
    tail_fraction
        Fraction of the checkpoints used to estimate the tail slope.

    Returns
    -------
    dict
        Dictionary containing the checkpoints, matrices, errors, estimated
        slope, and Boolean convergence diagnostic.
    """
    history = _validate_beta_history(beta_history)
    reference = np.asarray(u_reference, dtype=float)

    dimension = history.shape[1]
    n_updates = history.shape[0] - 1

    if reference.shape != (dimension, dimension):
        raise ValueError(
            "u_reference must be compatible with beta_history."
        )

    if not np.all(np.isfinite(reference)):
        raise ValueError(
            "u_reference must contain only finite values."
        )

    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance <= 0.0
    ):
        raise ValueError(
            "relative_tolerance must be positive and finite."
        )

    if (
        not isinstance(
            n_default_checkpoints,
            (int, np.integer),
        )
        or n_default_checkpoints < 2
    ):
        raise ValueError(
            "n_default_checkpoints must be at least 2."
        )

    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError(
            "tail_fraction must lie in the interval (0, 1]."
        )

    if checkpoints is None:
        number_of_checkpoints = min(
            n_default_checkpoints,
            n_updates,
        )

        checkpoint_array = np.unique(
            np.rint(
                np.geomspace(
                    1,
                    n_updates,
                    num=number_of_checkpoints,
                )
            ).astype(np.int64)
        )

        if checkpoint_array[-1] != n_updates:
            checkpoint_array = np.append(
                checkpoint_array,
                n_updates,
            )
    else:
        checkpoint_array = _validate_checkpoints(
            checkpoints=checkpoints,
            n_updates=n_updates,
        )

    v_matrices = compute_v_path(
        beta_history=history,
        checkpoints=checkpoint_array,
    )

    absolute_errors = np.array(
        [
            frobenius_error(
                matrix=v_matrix,
                reference=reference,
            )
            for v_matrix in v_matrices
        ],
        dtype=float,
    )

    relative_errors = np.array(
        [
            frobenius_error(
                matrix=v_matrix,
                reference=reference,
                relative=True,
            )
            for v_matrix in v_matrices
        ],
        dtype=float,
    )

    n_tail = max(
        2,
        int(
            np.ceil(
                tail_fraction
                * checkpoint_array.size
            )
        ),
    )

    tail_checkpoints = checkpoint_array[
        -n_tail:
    ].astype(float)

    tail_errors = np.maximum(
        relative_errors[-n_tail:],
        np.finfo(float).tiny,
    )

    tail_log_log_slope = float(
        np.polyfit(
            np.log(tail_checkpoints),
            np.log(tail_errors),
            deg=1,
        )[0]
    )

    tail_error_decreasing = bool(
        tail_log_log_slope < 0.0
    )

    final_absolute_error = float(
        absolute_errors[-1]
    )

    final_relative_error = float(
        relative_errors[-1]
    )

    within_relative_tolerance = bool(
        final_relative_error
        <= relative_tolerance
    )

    convergence_diagnostic = bool(
        tail_error_decreasing
        and within_relative_tolerance
    )

    return {
        "checkpoints": checkpoint_array,
        "v_matrices": v_matrices,
        "absolute_errors": absolute_errors,
        "relative_errors": relative_errors,
        "final_absolute_error": final_absolute_error,
        "final_relative_error": final_relative_error,
        "tail_log_log_slope": tail_log_log_slope,
        "tail_error_decreasing": tail_error_decreasing,
        "within_relative_tolerance": (
            within_relative_tolerance
        ),
        "convergence_diagnostic": (
            convergence_diagnostic
        ),
        "relative_tolerance": float(
            relative_tolerance
        ),
    }


__all__ = [
    "STANDARD_UNIFORM_BOUND",
    "compute_v_n",
    "compute_v_path",
    "marginal_credible_intervals",
    "marginal_coverage",
    "compute_u_numerically",
    "frobenius_error",
    "assess_v_convergence",
]