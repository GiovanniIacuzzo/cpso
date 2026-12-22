# CPSO 2.0.0

This release implements the serial Continuous Particle Swarm Optimization method of
[Calogero Orlando and Angela Ricciardello](https://doi.org/10.1007/s11590-020-01671-3)
in Python, MATLAB and C++17. The software is developed and maintained by
[Giovanni Giuseppe Iacuzzo](https://orcid.org/0009-0006-9560-1563).

## Getting started

- **Python** — Install the wheel with `python -m pip install mycpso-2.0.0-py3-none-any.whl`.
  Import `minimize` from `cpso`. Python 3.10+ and NumPy are required.
- **MATLAB** — Install `cpso-2.0.0.mltbx` or add the source directory `matlab` to the path.
  Remove any preview toolbox first so that only one copy of `cpso.minimize` is active.
- **C++17** — Include `cpp/include/cpso/cpso.hpp` from the source archive or use
  the installed CMake target `cpso::cpso`.

## Migration

Version 2 replaces the original Python and MATLAB classes with a fixed-budget
minimization interface. It supports finite box bounds. The legacy GPU, parallel
and cooperative implementations are outside the scope of this distribution.

## Numerical verification

All three implementations use the random factors of Eq. (5) and the two
characteristic-root cases of Eqs. (13)–(18). The manual documents initialization,
boundary handling and time origin. Independent tests compare positions and
velocities against a matrix exponential.

In the archived RC2 experiment, Python and C++ each achieved 985 successes
in 1,000 matched trials for the first CPSO configuration of Table 1. The paper
reports 1.00. The MATLAB tests cover individual examples and common references.
The same numerical code is used in 2.0.0.

## Citation and license

Cite the original method and the exact software release used in your study.
Archive of CPSO 2.0.0 on Zenodo · [10.5281/zenodo.25520287](https://doi.org/10.5281/zenodo.25520287).
See `CITATION.cff` and `CITATION.bib` in the source archive. Licensed under Apache-2.0.
