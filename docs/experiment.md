# Modified Rastrigin experiment

[Manual](index.md) · [Method](method.md) · [Per-seed data](../benchmarks/data/table1.csv)

This diagnostic uses the first CPSO configuration of Table 1 in the
[original article](https://doi.org/10.1007/s11590-020-01671-3). It exercises a
nonzero optimum with local minima. It is a check of the candidate implementation,
with its explicit random stream, initialization and boundary conventions.

## Protocol

With $z_j=x_j-\pi$, Eq. (19) reads

$$
f(x)=\sum_{j=1}^2\left[z_j^2+A\{1-\cos(2\phi\pi z_j)\}\right].
$$

The objective evaluates the cosine in Eq. (19) directly. Very close to the
minimum its oscillatory contribution may round to zero. The success test is strictly
$\max_j |x_j-\pi|<10^{-6}$ on the best point, independently of its reported cost.

| Setting | Value |
|---|---|
| Dimension and bounds | 2, both coordinates in $[-100,100]$ |
| Amplitude and frequency | $A=500$, $\phi=2/25$ |
| Swarm, intervals, duration | 100 particles, 50 intervals, $dt=3.6$ |
| Attraction and inertia | $c_c=c_s=2.05$, inertia 0.9 to 0.4 |
| Budget | 5,100 points per run, including initialization |
| Seeds | Integers 1 through 1,000, in order, without selection |

## Observed results for 2.0.0-rc.2

| Implementation | Successes | Median maximum coordinate error | Largest error |
|---|---:|---:|---:|
| Python 3.12.16, NumPy 2.3.5 | 985 / 1,000 | $1.71\times10^{-12}$ | 12.305 |
| C++17, GCC 14.2.0, -O2 | 985 / 1,000 | $1.72\times10^{-12}$ | 12.305 |

Both runs used Linux x86-64. The same 15 seeds failed in both implementations.
The streams are paired, so these rows describe 1,000 matched trials.
The [CSV](../benchmarks/data/table1.csv) records both maximum errors and binary
outcomes. The MATLAB experiment has not yet been run.

Table 1 reports a success proportion of 1.00 for the corresponding CPSO row.
The observed 0.985 does not replicate that value. The publication does not
specify all initialization, boundary and random stream details. Their individual
effects have not been isolated. This diagnostic gives no general convergence
guarantee and makes no speed comparison.

## Repeat the experiment

Use the installed Python package and a C++17 compiler. The Python script
creates a fresh CSV and refuses to overwrite an existing one.

```bash
python benchmarks/table1.py --runs 1000 --output table1_python.csv
c++ -std=c++17 -O2 -Icpp/include benchmarks/table1.cpp -o /tmp/cpso-table1
/tmp/cpso-table1 > table1_cpp.csv
```

In MATLAB, run

```matlab
addpath('matlab','benchmarks')
table1_matlab('table1_matlab.csv')
```

[Python runner](../benchmarks/table1.py) · [C++ runner](../benchmarks/table1.cpp) · [MATLAB runner](../benchmarks/table1_matlab.m)
