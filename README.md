# CPSO

**Continuous Particle Swarm Optimization** · Python, MATLAB and C++17

[Manual](docs/index.md) · [Getting started](docs/start.md) · [Mathematics](docs/method.md) · [Examples](docs/examples.md) · [Citation](docs/citation.md) · [Italiano](README.it.md)

CPSO minimizes a real-valued function over a finite box without derivatives.
It advances each particle by solving a damped oscillator analytically on each time interval.
The algorithm comes from [Calogero Orlando and Angela Ricciardello, Optimization Letters (2021)](https://doi.org/10.1007/s11590-020-01671-3).
[Giovanni Giuseppe Iacuzzo](https://orcid.org/0009-0006-9560-1563) developed and maintains this independent serial implementation in Python, MATLAB and C++.

**Version 2.0.0** · [Release notes](RELEASE_NOTES.md) · Review [verification status](docs/verification.md) and
[migration from the earlier repository](docs/migration.md) before adopting this version.

## Choose a language

Start at the repository root. Each interface works independently.

| Language | First step | Example | Public entry point |
|---|---|---|---|
| Python 3.10+ | `python -m pip install .` | [Python example](examples/python/quickstart.py) | `cpso.minimize` |
| MATLAB | `addpath('matlab')` | [MATLAB example](examples/matlab/quickstart.m) | `cpso.minimize` |
| C++17 | Add `cpp/include` to the include path | [C++ example](examples/cpp/quickstart.cpp) | `cpso::minimize` |

## A first problem

Find the point closest to $(\pi,\pi)$ inside $[-10,10]^2$.
All three [quickstarts](docs/start.md) use the same domain and seed.

```python
import numpy as np
from cpso import minimize

result = minimize(lambda x: np.sum((x - np.pi)**2), [(-10, 10)] * 2, seed=42)
print(result.x, result.fun, result.nfev)
```

```matlab
r = cpso.minimize(@(x) sum((x-pi).^2), [-10 -10], [10 10], struct('seed',42));
disp(r.x)
```

```cpp
#include <cpso/cpso.hpp>
#include <cmath>

int main() {
    const auto loss = [](const cpso::Point& x) {
        double f = 0;
        for (double t : x) { double z = t - std::acos(-1.0); f += z*z; }
        return f;
    };
    const auto r = cpso::minimize(loss, {{-10, 10}, {-10, 10}});
    return r.fun < 1e-10 ? 0 : 1;
}
```

For the default budget the solver evaluates **10,100 candidates**.
The [API reference](docs/api.md) defines all options, array shapes and return values.

## Scientific use

The [equation guide](docs/method.md) maps the paper's notation to the three
sources. It covers distinct roots, repeated roots and the velocity formula in
each case. The [absolute-time tests](python/tests/test_paper.py) check the
initial and final states on several intervals.
The [validation guide](docs/verification.md) covers independent matrix-exponential
checks. The [experiment](docs/experiment.md) reports all 1,000 seeds, including failures.

When publishing, cite both the original method and the exact software version used.
See [CITATION.cff](CITATION.cff) and [BibTeX](CITATION.bib).

[Apache-2.0](LICENSE) · [Attribution](NOTICE) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Maintainer guide](docs/release.md)
