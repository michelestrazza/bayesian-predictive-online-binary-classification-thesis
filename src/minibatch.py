"""Block mini-batch gradient descent for logistic regression.

This module implements the reusable block recursion used in the mini-batch
utility experiments. Observations are divided into consecutive, non-overlapping
blocks of a fixed size. All gradients in a block are evaluated at the same
pre-update parameter, averaged, and used to perform one parameter update.

For block ``k`` with observation indices ``(k - 1) * B, ..., k * B - 1``,
the update is

    theta_k = theta_{k-1}
              + gamma_k
                * (1 / B)
                * sum_i [y_i - sigmoid(x_i.T @ theta_{k-1})] x_i,

where the default learning rate is

    gamma_k = 1 / (k * log(2)).

Equivalently, the sum of the block gradients is multiplied by
``1 / (k * B * log(2))``. When ``B = 1``, the recursion is exactly the OGD
recursion implemented in :mod:`src.ogd`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ogd import default_learning_rate, run_ogd, sigmoid


LearningRateFunction = Callable[[int], float]


def block_sample_sizes(
    n_observations: int,
    batch_size: int,
) -> NDArray[np.int64]:
    """Return observation counts corresponding to block-history rows.

    If ``N`` observations are divided into blocks of size ``B``, the returned
    values are

        0, B, 2B, ..., N.

    The first value corresponds to the initial parameter and value ``k * B``
    corresponds to the parameter after block ``k``.

    Parameters
    ----------
    n_observations
        Total number of observations. It must be a positive integer.
    batch_size
        Number of consecutive observations in each block. It must be a
        positive integer no larger than ``n_observations`` and must divide
        ``n_observations`` exactly.

    Returns
    -------
    numpy.ndarray
        One-dimensional integer array with ``N / B + 1`` entries.

    Raises
    ------
    ValueError
        If the arguments are invalid or if the observations cannot be divided
        into complete blocks.
    """
    if (
        not isinstance(n_observations, (int, np.integer))
        or n_observations < 1
    ):
        raise ValueError("n_observations must be a positive integer.")

    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    if batch_size > n_observations:
        raise ValueError(
            "batch_size cannot exceed the number of observations."
        )

    if n_observations % batch_size != 0:
        raise ValueError(
            "n_observations must be exactly divisible by batch_size. "
            "The block recursion does not process an incomplete final block."
        )

    n_blocks = n_observations // batch_size

    return (
        np.arange(n_blocks + 1, dtype=np.int64)
        * np.int64(batch_size)
    )


def run_minibatch_ogd(
    X: ArrayLike,
    y: ArrayLike,
    batch_size: int,
    beta_init: ArrayLike | None = None,
    learning_rate_fn: LearningRateFunction = default_learning_rate,
) -> NDArray[np.float64]:
    """Run block mini-batch gradient descent for logistic regression.

    The observations are processed in consecutive, non-overlapping blocks of
    size ``batch_size``. The parameter is held fixed while all gradients in a
    block are evaluated. Their average is then used for one update:

        theta_k = theta_{k-1}
                  + gamma_k
                    * (1 / B)
                    * sum_{i in block k}
                      [y_i - sigmoid(x_i.T @ theta_{k-1})] x_i.

    The default learning rate is ``gamma_k = 1 / (k * log(2))``, where ``k``
    is the block number rather than the number of individual observations.
    Therefore, the equivalent coefficient multiplying the sum of the block
    gradients is ``1 / (k * B * log(2))``.

    Parameters
    ----------
    X
        Design matrix with shape ``(N, d)``, where ``N`` is the number of
        observations and ``d`` is the number of coefficients. If an intercept
        is included, the first column should contain ones.
    y
        Binary response vector with shape ``(N,)``. Every entry must be either
        zero or one.
    batch_size
        Number ``B`` of consecutive observations in each block. It must divide
        ``N`` exactly. The case ``B = 1`` is exactly ordinary OGD.
    beta_init
        Initial parameter vector with shape ``(d,)``. If ``None``, the
        recursion starts from the zero vector.
    learning_rate_fn
        Function mapping the block number ``k`` to the learning rate
        ``gamma_k``. By default, ``gamma_k = 1 / (k * log(2))``.

    Returns
    -------
    numpy.ndarray
        Parameter history with shape ``(N / B + 1, d)``. Row zero contains
        the initial value ``theta_0`` and row ``k`` contains the parameter
        after processing ``k`` complete blocks, corresponding to ``k * B``
        observations.

    Raises
    ------
    ValueError
        If the inputs have incompatible shapes, contain invalid values, if
        ``batch_size`` is invalid, or if the learning-rate function returns a
        nonpositive or nonfinite value.
    FloatingPointError
        If a block update produces a nonfinite coefficient.

    Notes
    -----
    The function intentionally requires complete blocks. In the planned
    experiments, every sample-size checkpoint is divisible by every selected
    batch size. Rejecting an incomplete final block avoids silently changing
    the normalization for the last update.
    """
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    # Delegating B = 1 to the original implementation guarantees exact
    # numerical equivalence, in addition to mathematical equivalence.
    if batch_size == 1:
        return run_ogd(
            X=X,
            y=y,
            beta_init=beta_init,
            learning_rate_fn=learning_rate_fn,
        )

    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)

    if X_array.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if y_array.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")

    n_observations, n_parameters = X_array.shape

    if n_observations == 0:
        raise ValueError("X and y must contain at least one observation.")

    if n_parameters == 0:
        raise ValueError("X must contain at least one covariate column.")

    if y_array.shape[0] != n_observations:
        raise ValueError(
            "X and y must contain the same number of observations."
        )

    if not np.all(np.isfinite(X_array)):
        raise ValueError("X must contain only finite values.")

    if not np.all(np.isfinite(y_array)):
        raise ValueError("y must contain only finite values.")

    if not np.all(np.isin(y_array, (0.0, 1.0))):
        raise ValueError("Every response in y must be either 0 or 1.")

    if not callable(learning_rate_fn):
        raise ValueError("learning_rate_fn must be callable.")

    observation_counts = block_sample_sizes(
        n_observations=n_observations,
        batch_size=batch_size,
    )
    n_blocks = observation_counts.size - 1

    if beta_init is None:
        beta = np.zeros(n_parameters, dtype=float)
    else:
        beta = np.asarray(beta_init, dtype=float)

        if beta.ndim != 1:
            raise ValueError("beta_init must be a one-dimensional array.")

        if beta.shape[0] != n_parameters:
            raise ValueError(
                "beta_init must contain one value for each column of X."
            )

        if not np.all(np.isfinite(beta)):
            raise ValueError("beta_init must contain only finite values.")

        # Avoid modifying the array supplied by the caller.
        beta = beta.copy()

    beta_history = np.empty(
        shape=(n_blocks + 1, n_parameters),
        dtype=float,
    )
    beta_history[0] = beta

    for block_index in range(n_blocks):
        k = block_index + 1
        block_start = block_index * batch_size
        block_stop = block_start + batch_size

        X_block = X_array[block_start:block_stop]
        y_block = y_array[block_start:block_stop]

        # Every probability and score in the block is evaluated at the same
        # pre-update parameter. This makes the block update invariant to the
        # ordering of observations within the block.
        linear_predictors = X_block @ beta
        predicted_probabilities = np.asarray(
            sigmoid(linear_predictors),
            dtype=float,
        )

        prediction_errors = y_block - predicted_probabilities
        average_score = (
            X_block.T @ prediction_errors
            / batch_size
        )

        learning_rate = float(learning_rate_fn(k))

        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(
                "learning_rate_fn must return a positive finite value "
                f"at every block. Invalid value at k={k}: "
                f"{learning_rate}."
            )

        beta = beta + learning_rate * average_score

        if not np.all(np.isfinite(beta)):
            raise FloatingPointError(
                "The mini-batch update produced nonfinite coefficients "
                f"at block k={k}, after {block_stop} observations."
            )

        beta_history[k] = beta

    return beta_history


__all__ = [
    "LearningRateFunction",
    "block_sample_sizes",
    "run_minibatch_ogd",
]
