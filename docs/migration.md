# Migration from the earlier repository

[Manual](index.md) · [Getting started](start.md) · [Release guide](release.md)

Version 2 changes the public interface and the mathematical update. Save the
old environment, commit identifier and local edits if you need to repeat an
earlier study. Avoid extracting the new tree over an old checkout. Obsolete
files can still be imported or shadow the new MATLAB package.

| Earlier code | New code |
|---|---|
| `myCPSO.optimizer.CPSO` and the second `python/optimizer.py` | `from cpso import minimize` from a clean installation |
| Constructor with dimension and scalar bounds | One pair for each decision variable |
| PyTorch objective | NumPy scalar function or explicit `vectorized=True` |
| MATLAB `CPSO(...).run_local(N)` | `cpso.minimize(f, lo, hi, options)` with `options.max_iters=N` |
| `Cognitive_constant`, `Social_constant` | `c_c`, `c_s` |
| Tuple unpacking | Read `result.fun`, `result.x` and `result.history` |
| Implicit stopping and noise | Fixed interval budget, no additional perturbations |

The new release intentionally excludes parallel workers, GPU paths, application
datasets and cooperative variants. It implements finite box bounds only.
There is no compatibility shim for the former classes. Keep older experiments
with the revision that produced them and label any reruns with the new version.

## Numerical changes

The Python update previously treated a relative displacement as an absolute
equilibrium. The interval length also grew with the iteration index, and the
overdamped coefficients could cancel the time evolution. The new implementation
uses a [local analytic transition](method.md). The MATLAB package explicitly
stores both position and velocity before evaluation. The same [fixtures](verification.md)
exercise both languages and C++.

The earlier [GitHub revision](https://github.com/GiovanniIacuzzo/cpso/tree/d0cd1ecd8c47d0085b46e414b26a41fe142861df)
is a useful historical reference. Preserve uncommitted MATLAB edits separately.
