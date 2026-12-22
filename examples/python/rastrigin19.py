"""First CPSO configuration of Table 1 with a vectorized Eq. (19)."""
import numpy as np

from cpso import minimize


def modified_rastrigin(x):
    z = x - np.pi
    return np.sum(z**2 + 500 * (1 - np.cos(2 * (2 / 25) * np.pi * z)), axis=1)


if __name__ == "__main__":
    r = minimize(modified_rastrigin, [(-100, 100)] * 2, particles=100,
                 max_iters=50, dt=3.6, seed=42, vectorized=True)
    error = np.max(np.abs(r.x - np.pi))
    print(f"Maximum coordinate error {error:.6g}, success {error < 1e-6}")
