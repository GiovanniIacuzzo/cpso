# CPSO for Python

Minimize a scalar function on a finite box with the analytic continuous particle
swarm method of [Orlando and Ricciardello](https://doi.org/10.1007/s11590-020-01671-3).
Python 3.10 or later and NumPy are required. Install with `python -m pip install .`
from the repository root or install the wheel from a verified release.

```python
import numpy as np
from cpso import minimize

result = minimize(lambda x: np.sum((x - np.pi)**2), [(-10, 10)] * 2, seed=42)
print(result.x, result.fun, result.nfev)
```

The distribution name is `myCPSO`. Version 2 uses the import name `cpso`.
The historical PyTorch class is outside this API. Use a fresh environment.
See the [repository](https://github.com/GiovanniIacuzzo/cpso) for the numerical
conventions, reproducibility tests, MATLAB and C++ interfaces and citation metadata.
