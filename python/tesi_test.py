import pyswarms as ps
from deap import base, creator, tools, algorithms
import numpy as np
import time
from python.optimizer import CPSO
import matplotlib.pyplot as plt

def rastrigin(X):
    X = np.atleast_2d(X)
    n = X.shape[1]
    return 10 * n + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)

def evaluate(ind):
    x = np.array(ind, dtype=float).reshape(1, -1)
    return (rastrigin(x)[0],)

dim = 3
bounds = (-100, 100)
particle_sizes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
n_runs = 500
tol = 1e-4

success_rates = {"CPSO": [], "PSO": [], "GA": []}
avg_times = {"CPSO": [], "PSO": [], "GA": []}

# -------------------- CPSO --------------------
for particles in particle_sizes:
    successes = 0
    times = []
    for run in range(n_runs):
        start = time.perf_counter()
        cps = CPSO(rastrigin, dim, lb=bounds[0], ub=bounds[1],
                   options={"particles": particles, "mu_max":0.9, "mu_min":0.4,
                            "dt":3.6, "Cognitive_constant":2.05, "Social_constant":2.05,
                            "epsilon":1e-3, "verbose":0})
        best_cost, _, _ = cps.run(max_iters=200)
        times.append(time.perf_counter() - start)
        if best_cost <= tol:
            successes += 1
    success_rates["CPSO"].append(successes / n_runs)
    avg_times["CPSO"].append(np.mean(times))
    print(f"CPSO with {particles} particles: success rate = {successes/n_runs:.2f}, time = {np.mean(times):.3f}s")

# -------------------- PSO --------------------
lower_bounds = -100 * np.ones(dim)
upper_bounds =  100 * np.ones(dim)
bounds = (lower_bounds, upper_bounds)

for particles in particle_sizes:
    successes = 0
    times = []
    options = {'c1': 2.05, 'c2': 2.05, 'w': 0.9}
    for run in range(n_runs):
        start = time.perf_counter()
        optimizer = ps.single.GlobalBestPSO(n_particles=particles, dimensions=dim,
                                            options=options, bounds=bounds)
        best_cost, best_pos = optimizer.optimize(lambda x: rastrigin(x), iters=200, verbose=False)
        times.append(time.perf_counter() - start)
        if best_cost <= tol:
            successes += 1
    success_rates["PSO"].append(successes / n_runs)
    avg_times["PSO"].append(np.mean(times))
    print(f"PSO with {particles} particles: success rate = {successes/n_runs:.2f}, time = {np.mean(times):.3f}s")

# -------------------- GA --------------------
ga_lb, ga_ub = -100, 100
for particles in particle_sizes:
    successes = 0
    times = []
    for run in range(n_runs):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)

        toolbox = base.Toolbox()
        toolbox.register("attr_float", np.random.uniform, ga_lb, ga_ub)
        toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=dim)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxBlend, alpha=0.5)
        toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)

        start = time.perf_counter()
        pop = toolbox.population(n=particles)
        hof = tools.HallOfFame(1)
        algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=200, halloffame=hof, verbose=False)
        times.append(time.perf_counter() - start)

        best_cost = hof[0].fitness.values[0]
        if best_cost <= tol:
            successes += 1

        del creator.FitnessMin
        del creator.Individual

    success_rates["GA"].append(successes / n_runs)
    avg_times["GA"].append(np.mean(times))
    print(f"GA with {particles} individuals: success rate = {successes/n_runs:.2f}, time = {np.mean(times):.3f}s")

# -------------------- Grafico probabilità di successo --------------------
plt.figure(figsize=(8,5))
colors = {"CPSO": "tab:blue", "PSO": "tab:orange", "GA": "tab:green"}

for algo in ["CPSO", "PSO", "GA"]:
    plt.plot(particle_sizes, success_rates[algo],
             marker='o', linewidth=2, markersize=7,
             label=algo, color=colors[algo])

plt.xlabel("Numero di particelle / individui", fontsize=12)
plt.ylabel(r"$\hat{p}$", fontsize=14)
plt.title("Probabilità di trovare il minimo globale (Rastrigin 3D)", fontsize=13)
plt.ylim(0, 1.05)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=11, loc="lower right", frameon=True, fancybox=True, shadow=True)
plt.tight_layout()
plt.show()

# -------------------- Grafico tempi computazionali --------------------
plt.figure(figsize=(8,5))
for algo in ["CPSO", "PSO", "GA"]:
    plt.plot(particle_sizes, avg_times[algo],
             marker='s', linewidth=2, markersize=7,
             label=algo, color=colors[algo])

plt.xlabel("Numero di particelle / individui", fontsize=12)
plt.ylabel("Tempo medio per run (s)", fontsize=14)
plt.title("Tempo computazionale medio (Rastrigin 3D)", fontsize=13)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=11, loc="upper left", frameon=True, fancybox=True, shadow=True)
plt.tight_layout()
plt.show()
