"""Generate independent small oracles with scipy.linalg.expm. No solver imports."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm

DIRECTORY = Path(__file__).resolve().parents[1] / "tests/reference"


def step(x, v, p, g, a, b, mu, h):
    matrix = np.array([[0, 1, 0], [-a-b, mu-1, a*p+b*g], [0, 0, 0]])
    return (expm(h*matrix) @ [x, v, 1])[:2]


def cases():
    # equilibrium, overdamped motion, critical, both sides of the double
    # root, damped/free drift, undamped oscillation, weak and long steps
    for args in [
        (3, 0, 3, 3, .5, .5, .8, 1),
        (2, .4, 1, 3, .02, .02, .4, 1),
        (-1, 2, 4, .25, .03125, .03125, .5, 2),
        (-1, 2, 4, .25, .03125, .03125-1e-13, .5, 2),
        (-1, 2, 4, .25, .03125, .03125+1e-13, .5, 2),
        (3, -2, 0, 9, 0, 0, .4, .3),
        (3, -2, 0, 9, 0, 0, 1, 3.6),
        (.5, 5, 2, 10, .7, .125, 1, 3.6),
        (1, .1, 2, 4, .5, .4, .7, 1),
        (-2, -3, 7, 2, 0, .002, .1, 2000),
        (6, -1, 3, 9, 1e-14, 0, .9, .8),
        (1, 3, 0, -3, 1.4, .9, .6, 1e-8),
    ]:
        yield [*args, *step(*args)]


def trajectory():
    # Test the entire order of draws, box handling, immutable attractors,
    # inertia schedule and objective calls on an asymmetric finite domain.
    rng = np.random.RandomState(42)
    lo, hi = np.array([-3., 1.]), np.array([4., 7.])
    x = lo + (hi-lo)*rng.rand(5, 2)
    v = (.2*rng.rand(5, 2)-.1)*(hi-lo)
    best = np.full(5, np.inf)
    personal = x.copy()
    for k in range(7):
        values = np.sum((x-[1.25, 4.5])**2, axis=1)
        personal[values < best] = x[values < best]
        best = np.minimum(best, values)
        g = personal[best.argmin()].copy()
        for i in range(5):
            yield [k, i, *x[i], *g, best.min()]
        if k == 6:
            break
        a, b = 2.05*rng.rand(5), 2.05*rng.rand(5)
        for i, j in np.ndindex(x.shape):
            x[i,j], v[i,j] = step(x[i,j], v[i,j], personal[i,j], g[j],
                                  a[i], b[i], .9-.5*k/5, 3.6)
        x = np.clip(x, lo, hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace tracked reference data")
    args = parser.parse_args()
    for name, header, rows in [
        ("steps", "x,v,p,g,a,b,mu,dt,x_next,v_next", cases()),
        ("trajectory", "k,i,x1,x2,best1,best2,fun", trajectory()),
    ]:
        path = DIRECTORY / (name + ".csv")
        data = np.array(list(rows))
        if args.write:
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(header.split(","))
                writer.writerows(data)
        else:
            np.testing.assert_allclose(data, np.loadtxt(path, delimiter=",", skiprows=1),
                                       rtol=2e-11, atol=2e-12)
        print(f"{name}: {len(data)} rows")


if __name__ == "__main__":
    main()
