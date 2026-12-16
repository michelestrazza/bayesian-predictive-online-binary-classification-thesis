"""Batch logistic-regression estimation.

This module provides the full-data maximum-likelihood estimator used as a
benchmark for the online gradient descent estimator.

Unlike OGD, which processes observations sequentially, the batch estimator
minimizes the logistic negative log-likelihood using all available observations
simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from .ogd import sigmoid


@dataclass(frozen=True)
class BatchLogisticResult:
    """Result of one batch logistic-regression fit."""

    beta_hat: NDArray[np.float64]
    success: bool
    n_iterations: int
    objective_value: float
    gradient_norm: float
    message: str


@dataclass(frozen=True)
class BatchPathResult:
    """Batch logistic-regression estimates at several sample sizes."""

    checkpoints: NDArray[np.int64]
    beta_hats: NDArray[np.float64]
    success: NDArray[np.bool_]
    n_iterations: NDArray[np.int64]
    objective_values: NDArray[np.float64]
    gradient_norms: NDArray[np.float64]


def _validate_data(
    X: ArrayLike,
    y: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Validate the logistic-regression data."""
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)

    if X_array.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if y_array.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")

    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError(
            "X and y must contain the same number of observations."
        )

    if X_array.shape[0] == 0:
        raise ValueError(
            "X and y must contain at least one observation."
        )

    if X_array.shape[1] == 0:
        raise ValueError(
            "X must contain at least one covariate column."
        )

    if not np.all(np.isfinite(X_array)):
        raise ValueError(
            "X must contain only finite values."
        )

    if not np.all(np.isfinite(y_array)):
        raise ValueError(
            "y must contain only finite values."
        )

    if not np.all(np.isin(y_array, (0.0, 1.0))):
        raise ValueError(
            "Every response in y must be either 0 or 1."
        )

    return X_array, y_array


def _objective_and_gradient(
    beta: NDArray[np.float64],
    X: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[
    float,
    NDArray[np.float64],
]:
    """Compute average logistic loss and its gradient.

    For observation i,

        l_i(beta)
        = log(1 + exp(x_i^T beta))
          - y_i x_i^T beta.

    ``numpy.logaddexp`` is used for numerical stability.
    """
    linear_predictor = X @ beta

    losses = (
        np.logaddexp(0.0, linear_predictor)
        - y * linear_predictor
    )

    objective_value = float(
        np.mean(losses)
    )

    probabilities = np.asarray(
        sigmoid(linear_predictor),
        dtype=float,
    )

    gradient = (
        X.T @ (probabilities - y)
        / X.shape[0]
    )

    return objective_value, gradient


def fit_batch_logistic(
    X: ArrayLike,
    y: ArrayLike,
    beta_init: ArrayLike | None = None,
    *,
    max_iter: int = 1_000,
    gradient_tolerance: float = 1e-9,
    function_tolerance: float = 1e-12,
) -> BatchLogisticResult:
    """Fit logistic regression by maximum likelihood.

    The function minimizes the average binary cross-entropy loss using
    L-BFGS-B.

    Parameters
    ----------
    X
        Design matrix with shape ``(n, d)``.
    y
        Binary response vector with shape ``(n,)``.
    beta_init
        Initial value supplied to the numerical optimizer. If ``None``,
        the zero vector is used.
    max_iter
        Maximum number of optimizer iterations.
    gradient_tolerance
        Gradient convergence tolerance.
    function_tolerance
        Objective-function convergence tolerance.

    Returns
    -------
    BatchLogisticResult
        Estimated coefficients and optimizer diagnostics.
    """
    X_array, y_array = _validate_data(X, y)

    dimension = X_array.shape[1]

    if beta_init is None:
        initial_value = np.zeros(
            dimension,
            dtype=float,
        )
    else:
        initial_value = np.asarray(
            beta_init,
            dtype=float,
        )

        if initial_value.shape != (dimension,):
            raise ValueError(
                "beta_init must have one entry for each column of X."
            )

        if not np.all(np.isfinite(initial_value)):
            raise ValueError(
                "beta_init must contain only finite values."
            )

        initial_value = initial_value.copy()

    optimization_result = minimize(
        fun=_objective_and_gradient,
        x0=initial_value,
        args=(X_array, y_array),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": max_iter,
            "gtol": gradient_tolerance,
            "ftol": function_tolerance,
        },
    )

    beta_hat = np.asarray(
        optimization_result.x,
        dtype=float,
    )

    gradient = np.asarray(
        optimization_result.jac,
        dtype=float,
    )

    gradient_norm = float(
        np.linalg.norm(
            gradient,
            ord=np.inf,
        )
    )

    success = bool(
        optimization_result.success
        and np.all(np.isfinite(beta_hat))
        and np.isfinite(
            optimization_result.fun
        )
    )

    return BatchLogisticResult(
        beta_hat=beta_hat,
        success=success,
        n_iterations=int(
            optimization_result.nit
        ),
        objective_value=float(
            optimization_result.fun
        ),
        gradient_norm=gradient_norm,
        message=str(
            optimization_result.message
        ),
    )


def fit_batch_logistic_path(
    X: ArrayLike,
    y: ArrayLike,
    checkpoints: ArrayLike,
    beta_init: ArrayLike | None = None,
) -> BatchPathResult:
    """Fit batch logistic regression at several sample sizes.

    At checkpoint n, the estimator is computed using

        X[:n], y[:n].

    The estimate from one checkpoint is used as the optimizer's initial
    value at the next checkpoint. This warm start substantially reduces
    computation when many nested sample sizes are considered.

    Parameters
    ----------
    X
        Complete design matrix.
    y
        Complete binary response vector.
    checkpoints
        Increasing sample sizes at which batch estimates are required.
    beta_init
        Initial optimizer value for the first checkpoint.

    Returns
    -------
    BatchPathResult
        Batch estimates and optimizer diagnostics for every checkpoint.
    """
    X_array, y_array = _validate_data(X, y)

    checkpoint_array = np.asarray(
        checkpoints
    )

    if checkpoint_array.ndim != 1:
        raise ValueError(
            "checkpoints must be one-dimensional."
        )

    if checkpoint_array.size == 0:
        raise ValueError(
            "checkpoints must contain at least one value."
        )

    if not np.all(
        checkpoint_array
        == np.floor(checkpoint_array)
    ):
        raise ValueError(
            "Every checkpoint must be an integer."
        )

    checkpoint_array = checkpoint_array.astype(
        np.int64
    )

    if np.any(checkpoint_array < 1):
        raise ValueError(
            "Every checkpoint must be positive."
        )

    if np.any(
        checkpoint_array > X_array.shape[0]
    ):
        raise ValueError(
            "A checkpoint cannot exceed the available sample size."
        )

    if np.any(
        np.diff(checkpoint_array) <= 0
    ):
        raise ValueError(
            "checkpoints must be strictly increasing."
        )

    dimension = X_array.shape[1]
    n_checkpoints = checkpoint_array.size

    beta_hats = np.full(
        (n_checkpoints, dimension),
        np.nan,
        dtype=float,
    )

    success = np.zeros(
        n_checkpoints,
        dtype=bool,
    )

    n_iterations = np.zeros(
        n_checkpoints,
        dtype=np.int64,
    )

    objective_values = np.full(
        n_checkpoints,
        np.nan,
        dtype=float,
    )

    gradient_norms = np.full(
        n_checkpoints,
        np.nan,
        dtype=float,
    )

    if beta_init is None:
        current_initial_value = np.zeros(
            dimension,
            dtype=float,
        )
    else:
        current_initial_value = np.asarray(
            beta_init,
            dtype=float,
        ).copy()

    for index, n in enumerate(
        checkpoint_array
    ):
        result = fit_batch_logistic(
            X=X_array[:n],
            y=y_array[:n],
            beta_init=current_initial_value,
        )

        beta_hats[index] = result.beta_hat
        success[index] = result.success
        n_iterations[index] = (
            result.n_iterations
        )
        objective_values[index] = (
            result.objective_value
        )
        gradient_norms[index] = (
            result.gradient_norm
        )

        # Warm-start the next fit only from a successful fit.
        if result.success:
            current_initial_value = (
                result.beta_hat.copy()
            )

    return BatchPathResult(
        checkpoints=checkpoint_array,
        beta_hats=beta_hats,
        success=success,
        n_iterations=n_iterations,
        objective_values=objective_values,
        gradient_norms=gradient_norms,
    )


__all__ = [
    "BatchLogisticResult",
    "BatchPathResult",
    "fit_batch_logistic",
    "fit_batch_logistic_path",
]