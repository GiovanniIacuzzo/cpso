import numpy as np
import matplotlib.pyplot as plt
from python.optimizer import CPSO

# --- Funzione di test ---
def rastrigin(X):
    X = np.atleast_2d(X)
    n = X.shape[1]
    return 10 * n + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)

# --- Parametri ---
dim = 3
bounds = (-100, 100)
particle_sizes = np.linspace(100, 500, 10, dtype=int)  
dt_values = np.linspace(0.1, 6, 10)
max_iters = 200
n_runs = 500
tol = 1e-3

# --- Risultati ---
success_rates = {p: [] for p in particle_sizes}

# --- Analisi ---
for particles in particle_sizes:
    for dt in dt_values:
        successes = 0
        for run in range(n_runs):
            cps = CPSO(
                objective_fn=rastrigin,
                dim=dim,
                lb=bounds[0],
                ub=bounds[1],
                options={
                    "particles": particles,
                    "mu_max": 0.9,
                    "mu_min": 0.4,
                    "dt": dt,
                    "Cognitive_constant": 2.05,
                    "Social_constant": 2.05,
                    "epsilon": 1e-3,
                    "verbose": 0
                }
            )
            best_cost, _, _ = cps.run(max_iters=max_iters)
            if best_cost <= tol:
                successes += 1
        success_rate = successes / n_runs
        success_rates[particles].append(success_rate)
    print(f"Completed analysis for {particles} particles")

# --- Grafico probabilità di successo ---
plt.figure(figsize=(10,6))
for particles in particle_sizes:
    plt.plot(dt_values, success_rates[particles], marker='o', label=f"Particles={particles}")
plt.xlabel("dt")
plt.ylabel("Probabilità di successo")
plt.title("Probabilità di successo CPSO in funzione di dt (Rastrigin)")
plt.ylim(0,1.05)
plt.grid(True)
plt.legend()
plt.show()
