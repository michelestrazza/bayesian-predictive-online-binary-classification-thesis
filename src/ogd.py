"""Online gradient descent for logistic regression.

This module contains the reusable functions defining the OGD recursion used
throughout the simulation experiments. It also provides the polynomial
learning-rate schedules and iterate averaging needed for Polyak--Ruppert
experiments.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit


LearningRateFunction = Callable[[int], float]


def sigmoid(values: ArrayLike) -> np.ndarray | np.float64:
    """Evaluate the logistic sigmoid function.

    The sigmoid function is

        sigmoid(z) = 1 / (1 + exp(-z)).

    ``scipy.special.expit`` is used instead of the direct exponential formula
    because it is numerically stable for large positive or negative inputs.

    Parameters
    ----------
    values
        A scalar or array of real-valued linear predictors.

    Returns
    -------
    numpy.ndarray or numpy.float64
        The sigmoid evaluated elementwise.
    """
    return expit(values)


def default_learning_rate(n: int) -> float:
    """Return the default learning rate used in the current simulation.

    The learning-rate sequence is

        gamma_n = 1 / (n * log(2)).

    Parameters
    ----------
    n
        Iteration number. It must be a positive integer.

    Returns
    -------
    float
        The learning rate at iteration ``n``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")

    return 1.0 / (n * np.log(2.0))


def make_polynomial_learning_rate(
    coefficient: float,
    exponent: float,
    offset: float = 0.0,
) -> LearningRateFunction:
    """Construct a polynomially decreasing learning-rate function.

    The returned function implements

        gamma_n = coefficient / (n + offset) ** exponent.

    For a standard Polyak--Ruppert experiment, ``exponent`` is usually chosen
    strictly between ``0.5`` and ``1.0``. The function does not impose this
    restriction because polynomial schedules outside that range can be useful
    as benchmarks and robustness checks.

    Parameters
    ----------
    coefficient
        Positive multiplicative constant in the learning-rate schedule.
    exponent
        Positive polynomial-decay exponent.
    offset
        Nonnegative shift applied to the iteration number. The default is
        zero, giving ``gamma_n = coefficient / n**exponent``.

    Returns
    -------
    collections.abc.Callable
        Function mapping a positive integer iteration number ``n`` to
        ``gamma_n``.

    Raises
    ------
    ValueError
        If ``coefficient`` or ``exponent`` is not positive and finite, or if
        ``offset`` is negative or nonfinite.
    """
    coefficient_value = float(coefficient)
    exponent_value = float(exponent)
    offset_value = float(offset)

    if (
        not np.isfinite(coefficient_value)
        or coefficient_value <= 0.0
    ):
        raise ValueError("coefficient must be positive and finite.")

    if not np.isfinite(exponent_value) or exponent_value <= 0.0:
        raise ValueError("exponent must be positive and finite.")

    if not np.isfinite(offset_value) or offset_value < 0.0:
        raise ValueError("offset must be nonnegative and finite.")

    def learning_rate(n: int) -> float:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer.")

        return coefficient_value / (
            float(n) + offset_value
        ) ** exponent_value

    return learning_rate


def run_ogd(
    X: ArrayLike,
    y: ArrayLike,
    beta_init: ArrayLike | None = None,
    learning_rate_fn: LearningRateFunction = default_learning_rate,
) -> NDArray[np.float64]:
    """Run online gradient descent for logistic regression.

    The observations are processed sequentially. At iteration ``n``, the
    parameter is updated according to

        beta_n = beta_{n-1}
                 + gamma_n
                   * (y_n - sigmoid(x_n.T @ beta_{n-1}))
                   * x_n.

    Parameters
    ----------
    X
        Design matrix with shape ``(N, d)``, where ``N`` is the number of
        observations and ``d`` is the number of coefficients. If an intercept
        is included, the first column should contain ones.
    y
        Binary response vector with shape ``(N,)``. Every entry must be either
        zero or one.
    beta_init
        Initial parameter vector with shape ``(d,)``. If ``None``, the
        recursion starts from the zero vector.
    learning_rate_fn
        Function mapping the iteration number ``n`` to the learning rate
        ``gamma_n``. By default, ``gamma_n = 1 / (n * log(2))``.

    Returns
    -------
    numpy.ndarray
        Parameter history with shape ``(N + 1, d)``. The first row is the
        initial value ``beta_0`` and row ``n`` contains ``beta_n``.

    Raises
    ------
    ValueError
        If the inputs have incompatible shapes, contain invalid values, or if
        the learning-rate function returns a nonpositive or nonfinite value.
    FloatingPointError
        If the parameter update produces a nonfinite coefficient.
    """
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
        shape=(n_observations + 1, n_parameters),
        dtype=float,
    )
    beta_history[0] = beta

    for index in range(n_observations):
        n = index + 1
        x_n = X_array[index]
        y_n = y_array[index]

        linear_predictor = float(x_n @ beta)
        predicted_probability = float(sigmoid(linear_predictor))

        learning_rate = float(learning_rate_fn(n))

        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(
                "learning_rate_fn must return a positive finite value "
                f"at every iteration. Invalid value at n={n}: "
                f"{learning_rate}."
            )

        prediction_error = y_n - predicted_probability

        beta = (
            beta
            + learning_rate
            * prediction_error
            * x_n
        )

        if not np.all(np.isfinite(beta)):
            raise FloatingPointError(
                f"The OGD update produced nonfinite coefficients at n={n}."
            )

        beta_history[n] = beta

    return beta_history


def compute_iterate_average(
    beta_history: ArrayLike,
    averaging_start: int = 1,
) -> NDArray[np.float64]:
    """Compute the running average of an OGD parameter trajectory.

    For every ``n >= averaging_start``, the function computes

        average_beta_n
            = 1 / (n - averaging_start + 1)
              * sum_{k=averaging_start}^n beta_k.

    With the default ``averaging_start=1``, this is the usual running average
    of ``beta_1, ..., beta_n`` and excludes the initial value ``beta_0``.
    Choosing a larger value produces a delayed or tail average.

    Parameters
    ----------
    beta_history
        Two-dimensional array with shape ``(N + 1, d)``. Row zero contains
        ``beta_0`` and row ``n`` contains ``beta_n``.
    averaging_start
        Index of the first iterate included in the average. It must be an
        integer between zero and ``N``. Passing zero includes ``beta_0``.

    Returns
    -------
    numpy.ndarray
        Array with the same shape as ``beta_history``. Rows before
        ``averaging_start`` contain ``NaN`` because the requested average is
        not yet defined. Row ``n`` contains the running average through
        ``beta_n`` for every ``n >= averaging_start``.

    Raises
    ------
    ValueError
        If ``beta_history`` is not a nonempty, finite, two-dimensional array,
        or if ``averaging_start`` is outside its permitted range.
    """
    history = np.asarray(beta_history, dtype=float)

    if history.ndim != 2:
        raise ValueError("beta_history must be a two-dimensional array.")

    if history.shape[0] == 0:
        raise ValueError("beta_history must contain at least one iterate.")

    if history.shape[1] == 0:
        raise ValueError("beta_history must contain at least one coefficient.")

    if not np.all(np.isfinite(history)):
        raise ValueError("beta_history must contain only finite values.")

    if not isinstance(averaging_start, (int, np.integer)):
        raise ValueError("averaging_start must be an integer.")

    final_index = history.shape[0] - 1

    if averaging_start < 0 or averaging_start > final_index:
        raise ValueError(
            "averaging_start must lie between zero and the final iterate "
            f"index {final_index}."
        )

    average_history = np.full(
        shape=history.shape,
        fill_value=np.nan,
        dtype=float,
    )

    included_history = history[averaging_start:]
    cumulative_sums = np.cumsum(included_history, axis=0)
    counts = np.arange(
        1,
        included_history.shape[0] + 1,
        dtype=float,
    )[:, np.newaxis]

    average_history[averaging_start:] = cumulative_sums / counts

    return average_history


__all__ = [
    "LearningRateFunction",
    "sigmoid",
    "default_learning_rate",
    "make_polynomial_learning_rate",
    "run_ogd",
    "compute_iterate_average",
]
