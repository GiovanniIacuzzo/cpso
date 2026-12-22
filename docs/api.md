# API reference

[Manual](index.md) · [Installation](start.md) · [Mathematical conventions](method.md)

## Objective and domain

Here $D=n$ counts variables and $P=N_p$ counts particles in the paper’s notation. Each bound
must have finite, strictly positive width. All state arithmetic uses double precision.
Scale extreme coordinates before use. Remove fixed variables from the input and
reconstruct them inside the objective.

| Interface | Bounds | Default objective | Optional batch |
|---|---|---|---|
| [Python](../python/src/cpso/_solver.py) | `minimize(f, bounds, **options)`, D pairs | Array `(D,)` to scalar | `(P,D)` to `(P,)` |
| [MATLAB](../matlab/+cpso/minimize.m) | `cpso.minimize(f, lo, hi, options)`, two vectors of length D | Row to scalar | P by D to P by 1 |
| [C++17](../cpp/include/cpso/cpso.hpp) | `cpso::minimize(f, bounds, options)`, vector of pairs | `const cpso::Point&` to double | Scalar interface only |

Python accepts keyword options. MATLAB accepts an optional scalar struct.
C++ accepts an optional `cpso::Options`. All interfaces minimize a single
real objective. Exceptions from the objective propagate. Malformed or nonfinite
values stop the run. For maximization, minimize the negative value and negate
the returned cost and trace when reporting.

## Options

| Field | Default | Meaning |
|---|---:|---|
| `particles` | 100 | Positive integer P |
| `max_iters` | 100 | Nonnegative integer N. Zero evaluates the initial swarm only. |
| `dt` | 3.6 | Finite positive duration of each interval |
| `c_c` | 2.05 | Nonnegative personal attraction |
| `c_s` | 2.05 | Nonnegative social attraction |
| `mu_max` | 0.9 | Initial inertia |
| `mu_min` | 0.4 | Final inertia, with $0\leq\mu_{min}\leq\mu_{max}\leq1$ |
| `seed` | 42 | Unsigned 32-bit integer. Seed 0 maps to 5489. |
| `vectorized` | false | Python and MATLAB only. Evaluate one population per call. |

The cognitive and social constants follow section 3. The duration follows the
comparison in section 4. Inertia limits and the default budget are software
conventions. A larger duration does not imply better optimization. Report the
values you actually use. C++ counts are `std::size_t` and the seed is
`std::uint32_t`. Validate signed inputs before converting them.

## Result

| Field | Interpretation |
|---|---|
| `x` | Best feasible point encountered, length D |
| `fun` | Stored objective value at that point |
| `nit` | Completed intervals, equal to N |
| `nfev` | Candidate evaluations, $P(N+1)$ even in batch mode |
| `history` | Best cost at initialization followed by N best costs, in chronological order |
| `seed` | Requested seed, before any mapping |

The history is nonincreasing. A tie keeps the earlier best. The first particle
wins simultaneous ties. An exhausted budget says nothing about global optimality.
The optimizer has no intrinsic stopping tolerance, restarts or gradient calls.
For a deterministic objective, recompute `f(result.x)` as a check. For a stochastic
model control its random stream separately and document the sampling protocol.
