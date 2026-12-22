"""Public minimization interface and synchronous swarm bookkeeping."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

from ._step import advance

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Result:
    """Best point, value, completed steps, candidate count, best trace and seed."""

    x: Array
    fun: float
    nit: int
    nfev: int
    history: Array
    seed: int


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _costs(objective, x, vectorized):
    # A user callback cannot change the coordinates used to store a best.
    data = x.copy()
    if vectorized:
        values = np.asarray(objective(data))
    else:
        values = np.asarray([objective(row) for row in data])
    if values.shape != (len(x),) or values.dtype.kind not in "iuf":
        raise ValueError("expected one real scalar per point (shape (particles,) in vectorized mode)")
    values = values.astype(float, copy=True)
    if not np.all(np.isfinite(values)):
        raise ValueError("objective returned a nonfinite value")
    return values


def minimize(
    objective: Callable,
    bounds: Sequence[tuple[float, float]] | Array,
    *,
    particles: int = 100,
    max_iters: int = 100,
    dt: float = 3.6,
    c_c: float = 2.05,
    c_s: float = 2.05,
    mu_max: float = 0.9,
    mu_min: float = 0.4,
    seed: int = 42,
    vectorized: bool = False,
) -> Result:
    """Minimize a real-valued objective over a finite box.

    Supply one (lower, upper) pair per dimension. By default the objective
    receives a 1-D array and returns a scalar. With vectorized=True it must
    map a (particles, dimensions) matrix to a (particles,) array.
    The fixed budget includes one initial population plus max_iters updates.
    dt is the duration of one analytic step. c_c and c_s are the cognitive
    and social coefficients. Inertia decreases from mu_max to mu_min.
    A local MT19937 stream uses the unsigned 32-bit seed.

    >>> r = minimize(lambda x: x @ x, [(-1., 1.)], particles=5, max_iters=2)
    >>> r.nfev
    15
    """
    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(vectorized, bool):
        raise TypeError("vectorized must be a bool")
    box = np.asarray(bounds)
    if box.ndim != 2 or box.shape[1] != 2 or not len(box) or box.dtype.kind not in "iuf":
        raise ValueError("bounds must be a nonempty D by 2 numeric array")
    lo, hi = box.astype(float).T
    with np.errstate(over="ignore", invalid="ignore"):
        span = hi - lo
    if not (np.all(np.isfinite(span)) and np.all(span > 0)):
        raise ValueError("each bound must have finite, strictly positive width")
    N_p = _integer("particles", particles, 1)
    N = _integer("max_iters", max_iters, 0)
    seed = _integer("seed", seed, 0)
    if seed > 2**32 - 1:
        raise ValueError("seed must fit in an unsigned 32-bit integer")
    dt = _real("dt", dt)
    c_c, c_s = _real("c_c", c_c), _real("c_s", c_s)
    mu_max, mu_min = _real("mu_max", mu_max), _real("mu_min", mu_min)
    if dt <= 0 or min(c_c, c_s) < 0 or not np.isfinite(c_c + c_s):
        raise ValueError("require dt > 0 and nonnegative coefficients with finite sum")
    if not 0 <= mu_min <= mu_max <= 1:
        raise ValueError("require 0 <= mu_min <= mu_max <= 1")

    rng = np.random.RandomState(seed or 5489)
    n = len(lo)
    p_k = lo + span * rng.random_sample((N_p, n))
    p_dot_k = (0.2 * rng.random_sample(p_k.shape) - 0.1) * span
    values = _costs(objective, p_k, vectorized)
    p_ib = p_k.copy()
    winner = int(np.argmin(values))
    p_gb, cost = p_ib[winner].copy(), float(values[winner])
    trace = np.empty(N + 1)
    trace[0] = cost
    for k in range(N):
        mu_k = mu_max - (mu_max - mu_min) * (k / max(1, N - 1))
        r_1 = rng.random_sample(N_p)
        r_2 = rng.random_sample(N_p)
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            p_k, p_dot_k = advance(p_k, p_dot_k, p_ib, p_gb, c_c, c_s, r_1, r_2, mu_k, dt)
        if not (np.isfinite(p_k).all() and np.isfinite(p_dot_k).all()):
            raise FloatingPointError("nonfinite CPSO state")
        np.clip(p_k, lo, hi, out=p_k)
        current = _costs(objective, p_k, vectorized)
        better = current < values
        p_ib[better] = p_k[better]
        values[better] = current[better]
        winner = int(np.argmin(values))
        if values[winner] < cost:
            p_gb, cost = p_ib[winner].copy(), float(values[winner])
        trace[k + 1] = cost
    return Result(p_gb, cost, N, N_p * (N + 1), trace, seed)
