# Citing CPSO

[Manual](index.md) · [Citation metadata](../CITATION.cff) · [BibTeX](../CITATION.bib)

## Credit the algorithm

Calogero Orlando and Angela Ricciardello. “Analytic solution of the continuous
particle swarm optimization problem.” *Optimization Letters* **15** (6),
2005–2015 (2021). [doi:10.1007/s11590-020-01671-3](https://doi.org/10.1007/s11590-020-01671-3).

The article appeared online in 2020 and in the 2021 journal volume. Its DOI
identifies the mathematical paper. The author-supplied offprint is excluded
from this distribution.

## Credit the software

[Giovanni Giuseppe Iacuzzo](https://orcid.org/0009-0006-9560-1563) developed and maintains this software.
The implementation grew out of his undergraduate thesis work on CPSO and
continued through his master's research. For studies using earlier code,
cite the revision actually used. This release has its own numerical conventions.

**Software citation** — Iacuzzo, Giovanni Giuseppe (2026).
*CPSO: Continuous Particle Swarm Optimization in Python, MATLAB and C++*
(version 2.0.0) [Computer software]. Zenodo. [10.5281/zenodo.25520287](https://doi.org/10.5281/zenodo.25520287).

The [GitHub release](https://github.com/GiovanniIacuzzo/cpso/releases/tag/v2.0.0) provides the installation packages and offline manual.
Zenodo archives the tagged source code.

For a paper using this release, cite both entries in [CITATION.bib](../CITATION.bib).

```latex
We used the continuous particle swarm optimization method of
Orlando and Ricciardello~\cite{orlando_ricciardello_2021}
as implemented in CPSO 2.0.0~\cite{iacuzzo_cpso_200}.
```

For an archived release, prefer the DOI of the specific Zenodo version.
For work based on an earlier candidate, record its tag or exact commit.
The example below retains the original version used for the experiment.

The root CFF record describes the software. Its references list the article.
The authors of the method and the authors of an implementation are distinct
roles. For a bibliography style without `@software` support, use a `@misc`
entry that retains the version and persistent identifier.

## What to report

A reproducible methods section states the version and language, objective,
search domain, particle count, time step, inertia endpoints, attraction
coefficients, boundary policy, seed set, evaluation count and success rule.

For instance, this sentence describes the included numerical experiment.

> We used the analytic continuous particle swarm method of Orlando and
> Ricciardello (2021), implemented in CPSO 2.0.0-rc.2 (Iacuzzo). Each run
> evaluated 100 initial candidates and 50 subsequent populations at a step
> duration of 3.6. We tested seeds 1 through 1,000 and required a maximum
> absolute coordinate error below 10⁻⁶.

Replace the software reference with the archived record of the version
actually used. See [the maintainer checklist](release.md) for the archival workflow.
