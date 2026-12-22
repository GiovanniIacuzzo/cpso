# Changelog

[Overview](README.md) · [Migration](docs/migration.md) · [Release guide](docs/release.md)

## 2.0.0

- Provide the serial Python, MATLAB and C++17 interfaces described in the [release notes](RELEASE_NOTES.md).
- Package MATLAB using a numeric version and a separate identifier for preview installations.
- Preserve the numerical update and benchmark records from RC2. The release changes packaging, metadata and documentation.

## 2.0.0-rc.2 · Second candidate

- Express the analytic update in the notation of Eqs. (5)–(18), with one branch for distinct roots and one for the repeated root. Use the derivative of each position formula for velocity.
- Add an [equation-by-equation guide](docs/method.md) and [absolute-time tests](python/tests/test_paper.py) for the two branches. Keep both random factors in the forcing of Eq. (5).
- Evaluate the objective in Eq. (19) with the printed cosine. Repeat the matched experiment in Python and C++ and refresh the data. Both runs retained the same 985 successes as the first candidate.

## 2.0.0-rc.1 · Initial candidate

- Introduces a serial analytic solver in Python, MATLAB and C++17 with a common fixed-budget interface.
- Uses the forcing in Eq. (5), local time on every interval and a continuous velocity at interval boundaries before box handling. Covers double roots and vanishing attraction.
- Adds independent state and trajectory fixtures, the modified Rastrigin example, a reproducible 1,000-seed experiment, language packages and citation metadata.
- Replaces the historical PyTorch class and MATLAB classes. Older invocations require migration. The separate research project maintains the parallel work.

The original setup script declared version 1.0. This record makes no assertion about historical registry releases.
