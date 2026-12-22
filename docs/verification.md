# Numerical verification

[Manual](index.md) · [Equations](method.md) · [Experiment](experiment.md)

## Independent reference

The [oracle](../tools/reference.py) uses SciPy's matrix exponential and imports
no implementation of CPSO. It advances the augmented state $(x,v,1)$ for one
frozen interval with

$$
\exp\left(h\begin{bmatrix}
0&1&0\\
-(a+b)&\mu-1&ap+bg\\
0&0&0
\end{bmatrix}\right).
$$

In the independent matrix reference, $a=c_c r_1$ and $b=c_s r_2$.
[Steps](../tests/reference/steps.csv) contains 12 input and output pairs.
They cover all damping regimes, the two sides of a repeated root, free motion,
nonzero equilibrium, weak attraction, and short and long intervals.
[Trajectory](../tests/reference/trajectory.csv) records every objective input for a
five-particle, two-dimensional run over six intervals including the five initial
points. Its 35 rows also give the global best for each generation.
The objective is $(x_1-1.25)^2+(x_2-4.5)^2$ over $[-3,4]\times[1,7]$.

Check each reference entry against an absolute tolerance of $2\times10^{-12}$
plus $2\times10^{-11}$ times its absolute magnitude. Test equality for counts.
These tolerances apply to the supplied cases. Long stochastic trajectories
can diverge after nearly tied costs are ordered differently.

## Direct checks against the paper

The [equation tests](../python/tests/test_paper.py) evaluate the absolute-time
expressions independently of the production routine at interval indices 0, 3 and 11.
They check both initial conditions and both endpoint values for a conjugate pair,
two real roots and a double root. The [method guide](method.md) explains the
time-origin conversion for Eq. (18). Another test runs all three configurations
and a zero-attraction particle in a single population.

## Random draws

Use a local MT19937 stream with 53-bit uniform doubles. Draw all positions,
then all velocities in particle-major order. Draw all personal multipliers
before all social multipliers each step. Python uses NumPy RandomState,
MATLAB uses mt19937ar, and C++ joins the upper 27 and 26 bits of two successive
words. Seed 0 aliases 5489. The shared trajectory tests the sequence as well
as the analytic update. Bitwise identity on arbitrary platforms is not promised.

## Run checks

Install the package first. The solver tests use only NumPy and the standard
library. SciPy is needed for checking or regenerating the oracle.

```bash
python -m unittest discover -s python/tests -v
python -m pip install scipy
python tools/reference.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

In MATLAB, run `assertSuccess(runtests('matlab/tests'))` from the root.
Use `python tools/reference.py --write` only when deliberately changing the
reference specification, then inspect the CSV diff before committing it.

## Verification record

All 14 jobs passed in [run 51011718050](https://github.com/GiovanniIacuzzo/cpso/actions/runs/51011718050)
on commit `305a814` of the release branch (RC2). The solver code is unchanged in 2.0.0.

| Component | Coverage in that run |
|---|---|
| Python | Tests and examples on Linux, macOS and Windows with 3.10, 3.12 and 3.14 |
| C++17 | CMake tests, installation and an external consumer on all three platforms |
| MATLAB | R2025b on Linux, solver tests, examples, toolbox build, installation and smoke test |
| Distribution | Wheel, source distribution, metadata, numerical references and manual |

For a specific release, verify the [workflow](../.github/workflows/ci.yml) on its tagged commit.
The MATLAB example is a single run. The [1,000-seed experiment](experiment.md) covers Python and C++ only.

[Python tests](../python/tests/test_solver.py) · [MATLAB tests](../matlab/tests/testCpso.m) · [C++ tests](../cpp/tests/test_cpso.cpp)
