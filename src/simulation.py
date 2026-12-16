"""Data-generating functions for the logistic-regression simulations.

The functions in this module generate datasets independently of the OGD
algorithm. In particular, the response is generated from a logistic model with
a fixed parameter vector beta_star.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ogd import sigmoid


STANDARD_UNIFORM_BOUND = np.sqrt(3.0)


def generate_logistic_dataset(
    n: int,
    beta_star: ArrayLike,
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
]:
    """Generate a binary logistic-regression dataset.

    The first component of every covariate vector is equal to one and
    represents the intercept. The remaining covariates are independently
    generated from the standardized uniform distribution

        Uniform(-sqrt(3), sqrt(3)),

    which has mean zero and variance one.

    Given a covariate vector x_i, the binary response is generated according to

        Y_i | X_i = x_i
            ~ Bernoulli(sigmoid(x_i.T @ beta_star)).

    Parameters
    ----------
    n
        Number of observations to generate. It must be a positive integer.
    beta_star
        Fixed parameter vector used in the data-generating process. Its first
        component is the intercept coefficient. If ``beta_star`` contains
        ``d`` elements, the generated design matrix has ``d`` columns.
    rng
        NumPy random-number generator. It should be created with
        ``numpy.random.default_rng``.

    Returns
    -------
    X
        Design matrix with shape ``(n, d)``. The first column contains ones,
        while the remaining columns contain standardized uniform covariates.
    y
        Binary response vector with shape ``(n,)``.
    probabilities
        True success probabilities with shape ``(n,)``, computed using
        ``beta_star``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer, if ``beta_star`` is invalid, or if
        the generated quantities contain nonfinite values.
    TypeError
        If ``rng`` is not a NumPy ``Generator``.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator created with "
            "numpy.random.default_rng()."
        )

    beta_star_array = np.asarray(beta_star, dtype=float)

    if beta_star_array.ndim != 1:
        raise ValueError("beta_star must be a one-dimensional array.")

    if beta_star_array.size == 0:
        raise ValueError("beta_star must contain at least one coefficient.")

    if not np.all(np.isfinite(beta_star_array)):
        raise ValueError("beta_star must contain only finite values.")

    n_parameters = beta_star_array.size
    n_covariates = n_parameters - 1

    # The first column represents the intercept.
    X = np.ones((n, n_parameters), dtype=float)

    if n_covariates > 0:
        X[:, 1:] = rng.uniform(
            low=-STANDARD_UNIFORM_BOUND,
            high=STANDARD_UNIFORM_BOUND,
            size=(n, n_covariates),
        )

    linear_predictors = X @ beta_star_array
    probabilities = np.asarray(
        sigmoid(linear_predictors),
        dtype=float,
    )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "The generated success probabilities contain nonfinite values."
        )

    y = rng.binomial(
        n=1,
        p=probabilities,
        size=n,
    ).astype(np.int64)

    return X, y, probabilities


__all__ = [
    "STANDARD_UNIFORM_BOUND",
    "generate_logistic_dataset",
]