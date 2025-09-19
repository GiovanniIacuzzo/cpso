import torch
import torch.multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
from parallel.parallelCPSO import ParallelCPSO

# --- Benchmark functions ---
def sphere_fn(x):
    return (x**2).sum(dim=1)

def rastrigin_fn(x):
    A = 10
    return A * x.shape[1] + ((x**2 - A * torch.cos(2 * np.pi * x))).sum(dim=1)

def ackley_fn(x):
    a = 20
    b = 0.2
    c = 2 * np.pi
    n = x.shape[1]
    sum_sq = (x**2).sum(dim=1)
    sum_cos = torch.cos(c*x).sum(dim=1)
    return -a * torch.exp(-b * torch.sqrt(sum_sq/n)) - torch.exp(sum_cos/n) + a + np.e

benchmark_functions = {
    "Sphere": sphere_fn,
    "Rastrigin": rastrigin_fn,
    "Ackley": ackley_fn
}

# --- Test runner scientifico ---
def run_benchmark(fn_name, objective_fn, dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats=3):
    results = {}
    for n_jobs in n_jobs_list:
        best_costs = []
        times = []
        histories = []

        for repeat in range(n_repeats):
            options = {"particles": particles, "mu_max": 0.9, "mu_min": 0.4, "verbose":0, "seed": repeat}
            cpso = ParallelCPSO(objective_fn, dim, -5.12, 5.12, options,
                                n_jobs=n_jobs, sync_interval=sync_interval, migration_strategy="best")
            start = time.time()
            (best_cost, best_pos), history = cpso.run(max_iters=max_iters, return_history=True)
            end = time.time()

            best_costs.append(best_cost)
            times.append(end-start)
            histories.append(history)
            print(f"[{fn_name}] Jobs={n_jobs}, Run={repeat+1} -> Best={best_cost:.6f}, Time={end-start:.2f}s")

        results[n_jobs] = {
            "best_costs": best_costs,
            "times": times,
            "histories": histories,
            "best_cost_mean": np.mean(best_costs),
            "best_cost_std": np.std(best_costs),
            "time_mean": np.mean(times),
            "time_std": np.std(times)
        }
    return results

# --- Main scientific benchmark ---
def main():
    dim = 100
    particles = 500
    max_iters = 1000
    sync_interval = 50
    n_jobs_list = [1, 4]
    n_repeats = 3

    all_results = {}
    for name, fn in benchmark_functions.items():
        print(f"\n=== Benchmark: {name} ===")
        all_results[name] = run_benchmark(name, fn, dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats)

    # --- Plot convergence media ---
    plt.figure(figsize=(12, 7))
    for name, res in all_results.items():
        for n_jobs in n_jobs_list:
            # media sulle run
            min_len = min(len(h) for h in res[n_jobs]["histories"])
            avg_history = np.mean([h[:min_len] for h in res[n_jobs]["histories"]], axis=0)
            plt.plot(avg_history, label=f"{name} - {n_jobs} jobs")
    plt.xlabel("Iteration")
    plt.ylabel("Global best cost (log scale)")
    plt.yscale("log")
    plt.title("Convergenza media CPSO parallelo")
    plt.grid(True)
    plt.legend()
    plt.show()

    # --- Tabella riepilogo ---
    for name, res in all_results.items():
        print(f"\n=== {name} ===")
        for n_jobs in n_jobs_list:
            print(f"{n_jobs} jobs -> Best cost mean: {res[n_jobs]['best_cost_mean']:.6f} ± {res[n_jobs]['best_cost_std']:.6f}, "
                  f"Time mean: {res[n_jobs]['time_mean']:.2f}s ± {res[n_jobs]['time_std']:.2f}s")

if __name__ == "__main__":
    import time
    mp.set_start_method("spawn", force=True)
    main()
