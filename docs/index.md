# CPSO manual

[Repository overview](../README.md) · [Italiano](../README.it.md)

CPSO solves continuous minimization problems with finite lower and upper bounds.
It needs function values only. An evaluation can be a numerical simulation, a
fit to measurements or a mathematical function. The objective must return
a finite real cost for every feasible point, including the boundary.

## Using the library

| Your goal | Read |
|---|---|
| Install one language and run a first problem | [Getting started](start.md) |
| Define an objective, choose options and inspect results | [API reference](api.md) |
| Adapt examples and check dimensions | [Examples](examples.md) |
| Replace the original research scripts | [Migration](migration.md) |

## Scientific reference

| Your goal | Read |
|---|---|
| Trace the update back to the paper | [Analytic step](method.md) |
| Check individual states against independent values | [Verification](verification.md) |
| Repeat the first CPSO configuration of Table 1 | [Experiment and data](experiment.md) |
| Cite the paper and the code | [Citation guide](citation.md) |

## Maintainers

[Release checklist](release.md) · [Guida pratica in italiano](release.it.md) · [Changes](../CHANGELOG.md) · [Contributing](../CONTRIBUTING.md)
