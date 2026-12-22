# CPSO in italiano

[![DOI 10.5281/zenodo.25520287](https://zenodo.org/badge/DOI/10.5281/zenodo.25520287.svg)](https://doi.org/10.5281/zenodo.25520287)
[![CPSO v2.0.0](https://img.shields.io/badge/release-v2.0.0-blue)](https://github.com/GiovanniIacuzzo/cpso/releases/tag/v2.0.0)
[![Verify CPSO](https://github.com/GiovanniIacuzzo/cpso/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GiovanniIacuzzo/cpso/actions/workflows/ci.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/GiovanniIacuzzo/cpso/blob/main/LICENSE)

[Scarica CPSO 2.0.0](https://github.com/GiovanniIacuzzo/cpso/releases/tag/v2.0.0) · [Manuale online](https://giovanniiacuzzo.github.io/cpso/)

[English](README.md) · [Manuale](docs/index.md) · [Guida alla release](docs/release.it.md)

Questa libreria implementa il metodo seriale di [Orlando e Ricciardello](https://doi.org/10.1007/s11590-020-01671-3)
in Python, MATLAB e C++17. Lo sviluppo e la manutenzione del software sono a cura di [Giovanni Giuseppe Iacuzzo](https://orcid.org/0009-0006-9560-1563).
La libreria minimizza una funzione reale su un dominio delimitato.
La posizione e la velocità di ogni particella si ottengono dalla soluzione analitica
del problema di Cauchy sul singolo intervallo.

## Come confrontare le formule con il PDF

Nella [guida alle equazioni](docs/method.md) trovi la corrispondenza tra ogni simbolo
e le variabili usate in [Python](python/src/cpso/_step.py),
[MATLAB](matlab/+cpso/+internal/advance.m) e [C++](cpp/include/cpso/cpso.hpp).
La forzante della (5) conserva entrambi i numeri casuali. Calcolate le radici
della (13), il codice segue due casi.

- **Radici distinte** — Le costanti della (15) determinano la posizione tramite la (14). La derivata della (14) fornisce la velocità. Le radici possono essere complesse coniugate.
- **Radice doppia** — Le costanti delle (17)–(18) determinano la posizione tramite la (16). Per la velocità si deriva il prodotto del polinomio di primo grado per l'esponenziale.

Il tempo locale parte da zero a ogni intervallo. Il [test in tempo assoluto](python/tests/test_paper.py)
mantiene i fattori con $k\,dt$ e mostra come si trasformano le costanti per rispettare
la (11). Il coseno compare nella funzione obiettivo della (19).

## Versione 2.0.0

[Note di rilascio](RELEASE_NOTES.md) · [Verifiche](docs/verification.md) · [Migrazione](docs/migration.md)

## Da dove iniziare

Apri il terminale nella cartella della repository. Per Python su macOS esegui

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/python/quickstart.py
python -m unittest discover -s python/tests -v
```

Per MATLAB apri la cartella della repository come cartella corrente ed esegui

```matlab
addpath(fullfile(pwd,'matlab'))
run('examples/matlab/quickstart.m')
assertSuccess(runtests('matlab/tests'))
```

Per C++ su macOS usa un compilatore C++17, ad esempio Apple Clang.

```bash
c++ -std=c++17 -O2 -Icpp/include examples/cpp/quickstart.cpp -o /tmp/cpso-example
/tmp/cpso-example
```

Gli esempi minimizzano la distanza quadratica da $(\pi,\pi)$.
Il risultato comprende posizione, costo, numero di passi, valutazioni e storico.
Consulta [opzioni e formati](docs/api.md) e [integrazione CMake](docs/start.md).

## Prima di pubblicare

Leggi le [scelte matematiche](docs/method.md) e i [risultati per seed](docs/experiment.md).
La configurazione del primo esperimento della Tabella 1 ha prodotto 985 successi
su 1.000 in Python e C++. La [guida alla citazione](docs/citation.md) distingue
il DOI dell'articolo dal DOI del software CPSO 2.0.0, [10.5281/zenodo.25520287](https://doi.org/10.5281/zenodo.25520287). Per aggiornare in sicurezza
una copia locale esistente segui la [procedura di migrazione](docs/release.it.md).
