"""Repeat the first CPSO configuration in Table 1, recording every seed."""
import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import cpso


def objective(x):
    z = x - np.pi
    return np.sum(z*z + 500 * (1 - np.cos(2 * (2 / 25) * np.pi * z)), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("table1.csv"))
    args = parser.parse_args()
    if not 1 <= args.runs <= 4294967295:
        parser.error("runs must be between 1 and 2**32-1")
    hits = 0
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "x1", "x2", "fun", "max_error", "success", "nfev",
                         "seconds", "version", "python", "numpy", "platform"])
        system = platform.platform()
        for seed in range(1, args.runs + 1):
            start = perf_counter()
            result = cpso.minimize(objective, [(-100, 100)]*2, seed=seed, particles=100,
                                   max_iters=50, dt=3.6, vectorized=True)
            seconds = perf_counter() - start
            error = float(np.max(np.abs(result.x - np.pi)))
            hit = int(error < 1e-6)
            hits += hit
            writer.writerow([seed, *result.x, result.fun, error, hit, result.nfev, seconds,
                             cpso.__version__, platform.python_version(), np.__version__, system])
    print(f"{hits}/{args.runs} successes ({hits/args.runs:.2%}) in {args.output}")


if __name__ == "__main__":
    main()
