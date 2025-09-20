import torch
import time
import random
import numpy as np
from sklearn.datasets import make_regression
from parallel.parallelCPSO_gpu import ParallelCPSO_GPU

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
# 3. Funzione obiettivo GLOBALE (picklable!)
# ============================================================
def mlp_objective_fn(particles):
    costs = []
    for i in range(particles.shape[0]):
        particle = particles[i]

        # ricostruzione modello dai pesi del particle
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
    particles = 1100
    max_iters = 1000
    sync_interval = 20
    n_jobs_list = [1, 4, 10, 20]
    n_repeats = 2

    results = run_mlp_optimization(dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats)
    print("\n[FINAL RESULTS]")
    for n_jobs, res in results.items():
        print(f"Jobs={n_jobs}: best={res['mean_best']:.4f}±{res['std_best']:.4f}, time={res['mean_time']:.2f}s")


if __name__ == "__main__":
    main()

"""
ULTIMO OUTPUT OTTENUTO:
Sto eseguendo con 1 job con particelle: 2500
Con n_job: 1, impiego un tempo di 278.60 secondi
Sto eseguendo con 1 job con particelle: 2500
Con n_job: 1, impiego un tempo di 285.25 secondi
Sto eseguendo con 4 job con particelle: 2500
Con n_job: 4, impiego un tempo di 111.92 secondi
Sto eseguendo con 4 job con particelle: 2500
Con n_job: 4, impiego un tempo di 164.45 secondi
Sto eseguendo con 10 job con particelle: 2500
Con n_job: 10, impiego un tempo di 106.85 secondi
Sto eseguendo con 10 job con particelle: 2500
Con n_job: 10, impiego un tempo di 105.18 secondi
Sto eseguendo con 20 job con particelle: 2500
Con n_job: 20, impiego un tempo di 119.40 secondi
Sto eseguendo con 20 job con particelle: 2500
Con n_job: 20, impiego un tempo di 114.77 secondi

[FINAL RESULTS]
Jobs=1: best=22240.4700±14295.7917, time=281.93s
Jobs=4: best=20600.3008±3764.3848, time=138.18s
Jobs=10: best=13445.9678±1194.6377, time=106.01s
Jobs=20: best=9132.9661±2895.9099, time=117.09s 

RISULTATI OTTENUTI CON 2500 PARTICELLE E 1000 ITERAZIONI (2 RIPETIZIONI PER OGNI CONFIGURAZIONE)
(sono andato avanti fino a 2500 particelle, oltre non riesco a farlo girare sul mio portatile
    il mio portatile è un Mac Air con chip M1)
"""