# Examples

[Manual](index.md) · [API](api.md) · [Benchmark protocol](experiment.md)

## Two problems, three languages

| Problem | Python | MATLAB | C++ |
|---|---|---|---|
| Translated sphere | [Script](../examples/python/quickstart.py) | [Script](../examples/matlab/quickstart.m) | [Program](../examples/cpp/quickstart.cpp) |
| Modified Rastrigin, Eq. (19) | [Script](../examples/python/rastrigin19.py) | [Script](../examples/matlab/rastrigin19.m) | [Program](../examples/cpp/rastrigin19.cpp) |

The sphere isolates a single smooth minimum away from zero. The second problem
adds oscillations. In both cases the exact optimizer is the vector with every
coordinate equal to $\pi$. A small change in cost alone does not establish success.

## Adapt the solver to measurements

Suppose a parameter vector $(m,b)$ predicts $y=mt+b$. The following three
objectives minimize the same residual sum of squares. Each uses a different
interval for the slope and the intercept. The exact solution for these synthetic
measurements is $m=2$, $b=1$.

### Python

```python
import numpy as np
from cpso import minimize

t = np.array([0., 1., 2., 3.])
y = np.array([1., 3., 5., 7.])

def residual(x):
    return np.sum((x[0] * t + x[1] - y)**2)

fit = minimize(residual, [(0, 4), (-2, 2)], seed=17)
print(fit.x, fit.fun)
```

### MATLAB

```matlab
t = [0 1 2 3];
y = [1 3 5 7];
loss = @(x) sum((x(1)*t + x(2) - y).^2);
fit = cpso.minimize(loss, [0 -2], [4 2], struct('seed',17));
disp(fit.x)
```

### C++17

```cpp
#include <cpso/cpso.hpp>
#include <iostream>

int main() {
    const auto loss = [](const cpso::Point& x) {
        const double y[] = {1, 3, 5, 7};
        double f = 0;
        for (int i = 0; i < 4; ++i) {
            double e = x[0]*i + x[1] - y[i];
            f += e*e;
        }
        return f;
    };
    cpso::Options opt;
    opt.seed = 17;
    const auto fit = cpso::minimize(loss, {{0, 4}, {-2, 2}}, opt);
    std::cout << fit.x[0] << " " << fit.x[1];
}
```

For an expensive simulation, decide the evaluation budget first. With 40
particles and 49 steps, the optimizer evaluates exactly 2,000 candidates.
Keep observed data outside the objective so each call only evaluates the model.
