import torch
import time
import random
import numpy as np
from sklearn.datasets import make_regression
from parallel.parallelCPSO_gpu import ParallelCPSO_GPU
import matplotlib.pyplot as plt

# ============================================================
# 1. Dataset sintetico
# ============================================================
def make_dataset(n_samples=200, n_features=10, noise=0.1):
    X, y = make_regression(n_samples=n_samples, n_features=n_features, noise=noise)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    return X, y

X_train, y_train = make_dataset(200, 10)

# ============================================================
# 2. MLP molto semplice
# ============================================================
class SimpleMLP(torch.nn.Module):
    def __init__(self, input_dim=10, hidden_dim=16, output_dim=1):
        super(SimpleMLP, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

# ============================================================
# 3. Funzione obiettivo GLOBALE
# ============================================================
def mlp_objective_fn(particles):
    costs = []
    for i in range(particles.shape[0]):
        particle = particles[i]
        model = SimpleMLP()
        offset = 0
        for param in model.parameters():
            numel = param.numel()
            param.data = particle[offset:offset+numel].view_as(param).clone()
            offset += numel
        y_pred = model(X_train)
        loss = torch.mean((y_pred - y_train) ** 2)
        costs.append(loss.item())
    return torch.tensor(costs)

# ============================================================
# 4. Funzione principale di ottimizzazione
# ============================================================
def run_mlp_optimization(dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats):
    all_results = {}
    for n_jobs in n_jobs_list:
        best_costs = []
        times = []
        for _ in range(n_repeats):
            options = {"c1": 2.05, "c2": 2.05, "mu_max": 0.9, "mu_max": 0.3, "particles": particles}
            cpso = ParallelCPSO_GPU(
                mlp_objective_fn,
                dim, -1.0, 1.0, options,
                n_jobs=n_jobs,
                sync_interval=sync_interval,
                migration_strategy="best",
                device="cpu"
            )
            (best_cost, best_pos), history, elapsed = cpso.run(
                max_iters=max_iters,
                return_history=True
            )
            best_costs.append(best_cost)
            times.append(elapsed)
        all_results[n_jobs] = {
            "mean_best": np.mean(best_costs),
            "std_best": np.std(best_costs),
            "mean_time": np.mean(times),
        }
    return all_results

# ============================================================
# 5. Entry point
# ============================================================
def main():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    dim = sum(p.numel() for p in SimpleMLP().parameters())
    particles = 5000
    max_iters = 1000
    sync_interval = 20
    n_jobs_list = [1, 2, 4, 8, 16]
    n_repeats = 1

    results = run_mlp_optimization(dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats)

    print("\n[FINAL RESULTS]")
    for n_jobs, res in results.items():
        print(f"Jobs={n_jobs}: best={res['mean_best']:.4f}±{res['std_best']:.4f}, time={res['mean_time']:.2f}s")

    # ===================== Grafici Speedup ed Efficiency =====================
    times = [results[n]["mean_time"] for n in n_jobs_list]
    T1 = times[0]
    speedup = [T1 / t for t in times]
    efficiency = [s / n for s, n in zip(speedup, n_jobs_list)]

    # --- Grafico Speedup ---
    plt.figure(figsize=(8,5))
    plt.plot(n_jobs_list, speedup, marker='o', linewidth=2, color='tab:blue')
    plt.xlabel("Number of jobs")
    plt.ylabel("Speedup (S_p)")
    plt.title("Speedup CPSO multi-job")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(n_jobs_list)
    plt.tight_layout()
    plt.show()

    # --- Grafico Efficiency ---
    plt.figure(figsize=(8,5))
    plt.plot(n_jobs_list, efficiency, marker='o', linewidth=2, color='tab:green')
    plt.xlabel("Number of jobs")
    plt.ylabel("Efficiency (E_p)")
    plt.title("Parallel Efficiency CPSO multi-job")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(n_jobs_list)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()


"""
ULTIMO OUTPUT OTTENUTO:
Running with 1 jobs and particles per island: 5000
Parallel CPSO (1 jobs) completed in 567.68 seconds
Running with 2 jobs and particles per island: 5000
Parallel CPSO (2 jobs) completed in 343.94 seconds
Running with 4 jobs and particles per island: 5000
Parallel CPSO (4 jobs) completed in 257.52 seconds
Running with 8 jobs and particles per island: 5000
Parallel CPSO (8 jobs) completed in 188.23 seconds
Running with 16 jobs and particles per island: 5000
Parallel CPSO (16 jobs) completed in 197.90 seconds

[FINAL RESULTS]
Jobs=1: best=19366.0918±0.0000, time=567.68s
Jobs=2: best=14035.6436±0.0000, time=343.94s
Jobs=4: best=19544.0469±0.0000, time=257.52s
Jobs=8: best=17982.9785±0.0000, time=188.23s
Jobs=16: best=15047.0059±0.0000, time=197.90s

RISULTATI OTTENUTI CON 5000 PARTICELLE E 1000 ITERAZIONI (2 RIPETIZIONI PER OGNI CONFIGURAZIONE)
(sono andato avanti fino a 2500 particelle, oltre non riesco a farlo girare sul mio portatile
    il mio portatile è un Mac Air con chip M1)
"""