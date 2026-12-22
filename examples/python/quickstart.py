"""Minimize a translated sphere using a scalar objective."""
import numpy as np

from cpso import minimize


def sphere(x):
    return np.sum((x - np.pi) ** 2)


if __name__ == "__main__":
    result = minimize(sphere, [(-10, 10)] * 2, particles=100, max_iters=100, seed=42)
    print(f"x = {result.x}, f = {result.fun:.4g}, evaluations = {result.nfev}")
