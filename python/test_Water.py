import torch
from torch.utils.data import Dataset
import time
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from parallel.parallelCPSO_gpu import ParallelCPSO_GPU

# ============================================================
# 1. Dataset LTownLeakage
# ============================================================
class LTownLeakageDataset(Dataset):
    def __init__(
        self,
        demand_files,
        flow_files,
        level_files,
        pressure_files,
        leakage_files,
        seq_len=24,
        task_type="regression"
    ):
        def load_and_concat(files):
            dfs = []
            for path in files:
                df = pd.read_csv(path, sep=";", decimal=",", parse_dates=[0])
                df.set_index(df.columns[0], inplace=True)
                dfs.append(df)
            return pd.concat(dfs, axis=1)

        demand_df = load_and_concat(demand_files)
        flow_df = load_and_concat(flow_files)
        level_df = load_and_concat(level_files)
        pressure_df = load_and_concat(pressure_files)
        leakage_df = load_and_concat(leakage_files)

        all_inputs = pd.concat([demand_df, flow_df, level_df, pressure_df], axis=1)

        if task_type == "classification":
            target = (leakage_df.sum(axis=1) > 0).astype(int).to_frame(name="leakage")
        elif task_type == "regression":
            target = leakage_df.sum(axis=1).to_frame(name="leakage")
        else:
            raise ValueError("Invalid task_type. Choose 'classification' or 'regression'.")

        full_df = all_inputs.join(target, how="inner").dropna()

        self.seq_len = seq_len
        self.task_type = task_type

        # Normalizzazione input
        self.input_scaler = StandardScaler()
        self.inputs = self.input_scaler.fit_transform(full_df.drop(columns=["leakage"]))

        # Normalizzazione target se regression
        if task_type == "regression":
            self.target_scaler = StandardScaler()
            self.targets = self.target_scaler.fit_transform(full_df[["leakage"]])
        else:
            self.targets = full_df["leakage"].values.reshape(-1, 1)

    def __len__(self):
        return len(self.inputs) - self.seq_len

    def __getitem__(self, idx):
        x = self.inputs[idx:idx + self.seq_len]
        y = self.targets[idx + self.seq_len - 1]  # prevediamo l'ultimo valore della sequenza
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ============================================================
# 2. Caricamento dati
# ============================================================
seq_len = 288  # ad esempio, 1 giorno con misurazioni ogni 5 minuti

dataset = LTownLeakageDataset(
    demand_files=["./dataset/2018_SCADA_Demands.csv"],
    flow_files=["./dataset/2018_SCADA_Flows.csv"],
    level_files=["./dataset/2018_SCADA_Levels.csv"],
    pressure_files=["./dataset/2018_SCADA_Pressures.csv"],
    leakage_files=["./dataset/2018_Leakages.csv"],
    seq_len=seq_len,
    task_type="regression"
)

# Percentuale del dataset da usare
subset_ratio = 0.05  # 5% del dataset
subset_len = int(len(dataset) * subset_ratio)
subset_indices = np.random.choice(len(dataset), subset_len, replace=False)


# ============================================================
# 3. LSTM semplice
# ============================================================
class SimpleLSTM(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=16, num_layers=1, output_dim=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = torch.nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # ultimo step della sequenza
        out = self.fc(out)
        return out


# ============================================================
# 4. Funzione obiettivo ottimizzata (batch + percentuale dataset)
# ============================================================
def lstm_objective_fn(particles, batch_size=32):
    costs = []
    for i in range(particles.shape[0]):
        particle = particles[i]
        model = SimpleLSTM(input_dim=len(dataset.inputs[0]))
        
        # Sposta il modello sul device corretto (CPU o MPS)
        device = torch.device("mps")  # deve corrispondere a CPSO device
        model.to(device)

        offset = 0
        for param in model.parameters():
            numel = param.numel()
            param.data = particle[offset:offset+numel].view_as(param).clone().to(device)
            offset += numel

        # calcolo perdita su subset
        loss = 0.0
        for idx in subset_indices[:batch_size]:
            x, y = dataset[idx]
            x = x.unsqueeze(0).to(device)  # sposta input su device
            y = y.view(1, -1).to(device)   # sposta target su device
            y_pred = model(x)
            loss += torch.mean((y_pred - y) ** 2).item()
        costs.append(loss / batch_size)
    return torch.tensor(costs)

# ============================================================
# 5. Funzione principale di ottimizzazione
# ============================================================
def run_lstm_optimization(dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats):
    all_results = {}
    for n_jobs in n_jobs_list:
        best_costs = []
        times = []
        for _ in range(n_repeats):
            options = {"c1": 2.05, "c2": 2.05, "mu_max": 0.9, "mu_min": 0.3, "particles": particles}
            cpso = ParallelCPSO_GPU(
                lstm_objective_fn,
                dim, -1.0, 1.0, options,
                n_jobs=n_jobs,
                sync_interval=sync_interval,
                migration_strategy="best",
                device="mps"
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
# 6. Entry point
# ============================================================
def main():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    dim = sum(p.numel() for p in SimpleLSTM(input_dim=len(dataset.inputs[0])).parameters())
    particles = 100
    max_iters = 100
    sync_interval = 20
    n_jobs_list = [1, 2, 4, 8]
    n_repeats = 1

    results = run_lstm_optimization(dim, particles, max_iters, sync_interval, n_jobs_list, n_repeats)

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
    plt.title("Speedup CPSO multi-job (LSTM)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(n_jobs_list)
    plt.tight_layout()
    plt.show()

    # --- Grafico Efficiency ---
    plt.figure(figsize=(8,5))
    plt.plot(n_jobs_list, efficiency, marker='o', linewidth=2, color='tab:green')
    plt.xlabel("Number of jobs")
    plt.ylabel("Efficiency (E_p)")
    plt.title("Parallel Efficiency CPSO multi-job (LSTM)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(n_jobs_list)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


"""
Running with 1 jobs and particles per island: 100
[Init] Island 0 | Best initial cost: 0.713255
[Iter 1] Best Cost: 0.470002
[Iter 2] Best Cost: 0.469907
[Iter 3] Best Cost: 0.333089
[Iter 4] Best Cost: 0.333089
[Iter 5] Best Cost: 0.333089
[Iter 6] Best Cost: 0.333089
[Iter 7] Best Cost: 0.333089
[Iter 8] Best Cost: 0.333089
[Iter 9] Best Cost: 0.333089
[Iter 10] Best Cost: 0.333089
[Iter 11] Best Cost: 0.333089
[Iter 12] Best Cost: 0.333089
[Iter 13] Best Cost: 0.333089
[Iter 14] Best Cost: 0.328053
[Iter 15] Best Cost: 0.328053
[Iter 16] Best Cost: 0.328053
[Iter 17] Best Cost: 0.328053
[Iter 18] Best Cost: 0.328053
[Iter 19] Best Cost: 0.328053
[Iter 20] Best Cost: 0.328053
[Iter 21] Best Cost: 0.328053
[Iter 22] Best Cost: 0.328053
[Iter 23] Best Cost: 0.328053
[Iter 24] Best Cost: 0.328053
[Iter 25] Best Cost: 0.328053
[Iter 26] Best Cost: 0.328053
[Iter 27] Best Cost: 0.328053
[Iter 28] Best Cost: 0.328053
[Iter 29] Best Cost: 0.328053
[Iter 30] Best Cost: 0.328053
[Iter 31] Best Cost: 0.328053
[Iter 32] Best Cost: 0.328053
[Iter 33] Best Cost: 0.328053
[Iter 34] Best Cost: 0.328053
[Iter 35] Best Cost: 0.328053
[Iter 36] Best Cost: 0.328053
[Iter 37] Best Cost: 0.328053
[Iter 38] Best Cost: 0.328053
[Iter 39] Best Cost: 0.328053
[Iter 40] Best Cost: 0.328053
[Iter 41] Best Cost: 0.323796
[Iter 42] Best Cost: 0.323796
[Iter 43] Best Cost: 0.323796
[Iter 44] Best Cost: 0.323796
[Iter 45] Best Cost: 0.323796
[Iter 46] Best Cost: 0.318145
[Iter 47] Best Cost: 0.318145
[Iter 48] Best Cost: 0.318145
[Iter 49] Best Cost: 0.318145
[Iter 50] Best Cost: 0.318145
[Iter 51] Best Cost: 0.316962
[Iter 52] Best Cost: 0.316962
[Iter 53] Best Cost: 0.316962
[Iter 54] Best Cost: 0.316962
[Iter 55] Best Cost: 0.316962
[Iter 56] Best Cost: 0.316210
[Iter 57] Best Cost: 0.316210
[Iter 58] Best Cost: 0.316210
[Iter 59] Best Cost: 0.314918
[Iter 60] Best Cost: 0.314918
[Iter 61] Best Cost: 0.314918
[Iter 62] Best Cost: 0.308419
[Iter 63] Best Cost: 0.308419
[Iter 64] Best Cost: 0.308419
[Iter 65] Best Cost: 0.308419
[Iter 66] Best Cost: 0.308419
[Iter 67] Best Cost: 0.308419
[Iter 68] Best Cost: 0.308419
[Iter 69] Best Cost: 0.308419
[Iter 70] Best Cost: 0.308419
[Iter 71] Best Cost: 0.307427
[Iter 72] Best Cost: 0.307427
[Iter 73] Best Cost: 0.303080
[Iter 74] Best Cost: 0.303080
[Iter 75] Best Cost: 0.303080
[Iter 76] Best Cost: 0.302791
[Iter 77] Best Cost: 0.302791
[Iter 78] Best Cost: 0.291199
[Iter 79] Best Cost: 0.291199
[Iter 80] Best Cost: 0.275049
[Iter 81] Best Cost: 0.275049
[Iter 82] Best Cost: 0.275049
[Iter 83] Best Cost: 0.275049
[Iter 84] Best Cost: 0.275049
[Iter 85] Best Cost: 0.275049
[Iter 86] Best Cost: 0.275049
[Iter 87] Best Cost: 0.275049
[Iter 88] Best Cost: 0.275049
[Iter 89] Best Cost: 0.275049
[Iter 90] Best Cost: 0.275049
[Iter 91] Best Cost: 0.275049
[Iter 92] Best Cost: 0.269793
[Iter 93] Best Cost: 0.269793
[Iter 94] Best Cost: 0.263175
[Iter 95] Best Cost: 0.263175
[Iter 96] Best Cost: 0.263175
[Iter 97] Best Cost: 0.263175
[Iter 98] Best Cost: 0.263175
[Iter 99] Best Cost: 0.263175
[Iter 100] Best Cost: 0.263175
Parallel CPSO (1 jobs) completed in 1391.40 seconds
"""

"""
Running with 2 jobs and particles per island: 100
[Init] Island 0 | Best initial cost: 0.639265
[Init] Island 1 | Best initial cost: 0.614828
[Iter 1] Best Cost: 0.554003
[Iter 1] Best Cost: 0.456052
[Iter 2] Best Cost: 0.456052
[Iter 2] Best Cost: 0.554003
[Iter 3] Best Cost: 0.456052
[Iter 3] Best Cost: 0.554003
[Iter 4] Best Cost: 0.416830
[Iter 4] Best Cost: 0.554003
[Iter 5] Best Cost: 0.416830
[Iter 5] Best Cost: 0.553283
[Iter 6] Best Cost: 0.416830
[Iter 6] Best Cost: 0.553283
[Iter 7] Best Cost: 0.416830
[Iter 7] Best Cost: 0.553283
[Iter 8] Best Cost: 0.416830
[Iter 8] Best Cost: 0.553283
[Iter 9] Best Cost: 0.416830
[Iter 9] Best Cost: 0.553283
[Iter 10] Best Cost: 0.416830
[Iter 10] Best Cost: 0.553283
[Iter 11] Best Cost: 0.416830
[Iter 11] Best Cost: 0.553283
[Iter 12] Best Cost: 0.416830
[Iter 12] Best Cost: 0.553283
[Iter 13] Best Cost: 0.416830
[Iter 13] Best Cost: 0.553283
[Iter 14] Best Cost: 0.553283
[Iter 14] Best Cost: 0.416830
[Iter 15] Best Cost: 0.553283
[Iter 15] Best Cost: 0.416830
[Iter 16] Best Cost: 0.553283
[Iter 16] Best Cost: 0.414229
[Iter 17] Best Cost: 0.414229
[Iter 17] Best Cost: 0.553283
[Iter 18] Best Cost: 0.541242
[Iter 18] Best Cost: 0.412627
[Iter 19] Best Cost: 0.541242
[Iter 19] Best Cost: 0.412627
[Iter 20] Best Cost: 0.527722
[Iter 20] Best Cost: 0.412627
[Iter 21] Best Cost: 0.412627
[Iter 21] Best Cost: 0.393883
[Iter 22] Best Cost: 0.412627
[Iter 22] Best Cost: 0.393883
[Iter 23] Best Cost: 0.412627
[Iter 23] Best Cost: 0.393883
[Iter 24] Best Cost: 0.389505
[Iter 24] Best Cost: 0.393883
[Iter 25] Best Cost: 0.393883
[Iter 25] Best Cost: 0.387639
[Iter 26] Best Cost: 0.393883
[Iter 26] Best Cost: 0.373459
[Iter 27] Best Cost: 0.393883
[Iter 27] Best Cost: 0.373459
[Iter 28] Best Cost: 0.378508
[Iter 28] Best Cost: 0.373459
[Iter 29] Best Cost: 0.378508
[Iter 29] Best Cost: 0.373459
[Iter 30] Best Cost: 0.378508
[Iter 30] Best Cost: 0.373459
[Iter 31] Best Cost: 0.378508
[Iter 31] Best Cost: 0.373459
[Iter 32] Best Cost: 0.378508
[Iter 32] Best Cost: 0.373459
[Iter 33] Best Cost: 0.378508
[Iter 33] Best Cost: 0.373459
[Iter 34] Best Cost: 0.378508
[Iter 34] Best Cost: 0.373459
[Iter 35] Best Cost: 0.373459
[Iter 35] Best Cost: 0.374034
[Iter 36] Best Cost: 0.374034
[Iter 36] Best Cost: 0.373459
[Iter 37] Best Cost: 0.373459
[Iter 37] Best Cost: 0.372179
[Iter 38] Best Cost: 0.368714
[Iter 38] Best Cost: 0.372179
[Iter 39] Best Cost: 0.368714
[Iter 39] Best Cost: 0.372179
[Iter 40] Best Cost: 0.368714
[Iter 40] Best Cost: 0.366684
[Iter 41] Best Cost: 0.366684
[Iter 41] Best Cost: 0.366684
[Iter 42] Best Cost: 0.366684
[Iter 42] Best Cost: 0.366684
[Iter 43] Best Cost: 0.366684
[Iter 43] Best Cost: 0.366684
[Iter 44] Best Cost: 0.366684
[Iter 44] Best Cost: 0.366684
[Iter 45] Best Cost: 0.366684
[Iter 45] Best Cost: 0.366684
[Iter 46] Best Cost: 0.366684
[Iter 46] Best Cost: 0.366684
[Iter 47] Best Cost: 0.366684
[Iter 47] Best Cost: 0.366684
[Iter 48] Best Cost: 0.366684
[Iter 48] Best Cost: 0.352091
[Iter 49] Best Cost: 0.366684
[Iter 49] Best Cost: 0.352091
[Iter 50] Best Cost: 0.366684
[Iter 50] Best Cost: 0.352091
[Iter 51] Best Cost: 0.366684
[Iter 51] Best Cost: 0.352091
[Iter 52] Best Cost: 0.366684
[Iter 52] Best Cost: 0.350606
[Iter 53] Best Cost: 0.366684
[Iter 53] Best Cost: 0.350606
[Iter 54] Best Cost: 0.366684
[Iter 54] Best Cost: 0.339047
[Iter 55] Best Cost: 0.366684
[Iter 55] Best Cost: 0.339047
[Iter 56] Best Cost: 0.366684
[Iter 56] Best Cost: 0.339047
[Iter 57] Best Cost: 0.366684
[Iter 57] Best Cost: 0.339047
[Iter 58] Best Cost: 0.366684
[Iter 58] Best Cost: 0.339047
[Iter 59] Best Cost: 0.366684
[Iter 59] Best Cost: 0.339047
[Iter 60] Best Cost: 0.366684
[Iter 60] Best Cost: 0.339047
[Iter 61] Best Cost: 0.339047
[Iter 61] Best Cost: 0.338123
[Iter 62] Best Cost: 0.339047
[Iter 62] Best Cost: 0.338123
[Iter 63] Best Cost: 0.339047
[Iter 63] Best Cost: 0.336109
[Iter 64] Best Cost: 0.336109
[Iter 64] Best Cost: 0.339047
[Iter 65] Best Cost: 0.336109
[Iter 65] Best Cost: 0.339047
[Iter 66] Best Cost: 0.336109
[Iter 66] Best Cost: 0.339047
[Iter 67] Best Cost: 0.336109
[Iter 67] Best Cost: 0.339047
[Iter 68] Best Cost: 0.336109
[Iter 68] Best Cost: 0.339047
[Iter 69] Best Cost: 0.336109
[Iter 69] Best Cost: 0.339047
[Iter 70] Best Cost: 0.336109
[Iter 70] Best Cost: 0.339047
[Iter 71] Best Cost: 0.336109
[Iter 71] Best Cost: 0.339047
[Iter 72] Best Cost: 0.336109
[Iter 72] Best Cost: 0.339047
[Iter 73] Best Cost: 0.336109
[Iter 73] Best Cost: 0.339047
[Iter 74] Best Cost: 0.336109
[Iter 74] Best Cost: 0.339047
[Iter 75] Best Cost: 0.339047
[Iter 75] Best Cost: 0.336109
[Iter 76] Best Cost: 0.339047
[Iter 76] Best Cost: 0.336109
[Iter 77] Best Cost: 0.339047
[Iter 77] Best Cost: 0.336109
[Iter 78] Best Cost: 0.339047
[Iter 78] Best Cost: 0.336109
[Iter 79] Best Cost: 0.339047
[Iter 79] Best Cost: 0.336109
[Iter 80] Best Cost: 0.339047
[Iter 80] Best Cost: 0.320433
[Iter 81] Best Cost: 0.320433
[Iter 81] Best Cost: 0.320433
[Iter 82] Best Cost: 0.320433
[Iter 82] Best Cost: 0.319639
[Iter 83] Best Cost: 0.319639
[Iter 83] Best Cost: 0.320433
[Iter 84] Best Cost: 0.319639
[Iter 84] Best Cost: 0.320433
[Iter 85] Best Cost: 0.320433
[Iter 85] Best Cost: 0.319639
[Iter 86] Best Cost: 0.320433
[Iter 86] Best Cost: 0.319639
[Iter 87] Best Cost: 0.320433
[Iter 87] Best Cost: 0.319639
[Iter 88] Best Cost: 0.320433
[Iter 88] Best Cost: 0.319639
[Iter 89] Best Cost: 0.320433
[Iter 89] Best Cost: 0.319639
[Iter 90] Best Cost: 0.320433
[Iter 90] Best Cost: 0.316726
[Iter 91] Best Cost: 0.320433
[Iter 91] Best Cost: 0.316726
[Iter 92] Best Cost: 0.320433
[Iter 92] Best Cost: 0.316726
[Iter 93] Best Cost: 0.320433
[Iter 93] Best Cost: 0.316726
[Iter 94] Best Cost: 0.320433
[Iter 94] Best Cost: 0.316726
[Iter 95] Best Cost: 0.320433
[Iter 95] Best Cost: 0.316726
[Iter 96] Best Cost: 0.320433
[Iter 96] Best Cost: 0.316726
[Iter 97] Best Cost: 0.320433
[Iter 97] Best Cost: 0.316726
[Iter 98] Best Cost: 0.320433
[Iter 98] Best Cost: 0.316726
[Iter 99] Best Cost: 0.320433
[Iter 99] Best Cost: 0.316726
[Iter 100] Best Cost: 0.320433
[Iter 100] Best Cost: 0.316726
Parallel CPSO (2 jobs) completed in 762.20 seconds
"""


"""
Running with 4 jobs and particles per island: 100
[Init] Island 2 | Best initial cost: 1.294113
[Init] Island 0 | Best initial cost: 1.322269
[Init] Island 3 | Best initial cost: 1.475856
[Init] Island 1 | Best initial cost: 1.376340
[Iter 1] Best Cost: 0.853624
[Iter 1] Best Cost: 1.035730
[Iter 1] Best Cost: 1.233153
[Iter 1] Best Cost: 1.047882
[Iter 2] Best Cost: 1.035730
[Iter 2] Best Cost: 0.853624
[Iter 2] Best Cost: 0.977880
[Iter 2] Best Cost: 1.233153
[Iter 3] Best Cost: 1.035730
[Iter 3] Best Cost: 0.853624
[Iter 3] Best Cost: 0.977880
[Iter 3] Best Cost: 1.233153
[Iter 4] Best Cost: 1.035730
[Iter 4] Best Cost: 0.843024
[Iter 4] Best Cost: 0.977880
[Iter 4] Best Cost: 1.233153
[Iter 5] Best Cost: 0.843024
[Iter 5] Best Cost: 0.863149
[Iter 5] Best Cost: 1.233153
[Iter 5] Best Cost: 0.977880
[Iter 6] Best Cost: 0.843024
[Iter 6] Best Cost: 0.863149
[Iter 6] Best Cost: 0.977880
[Iter 6] Best Cost: 1.233153
[Iter 7] Best Cost: 0.843024
[Iter 7] Best Cost: 0.718461
[Iter 7] Best Cost: 1.233153
[Iter 7] Best Cost: 0.977880
[Iter 8] Best Cost: 0.843024
[Iter 8] Best Cost: 0.718461
[Iter 8] Best Cost: 1.233153
[Iter 8] Best Cost: 0.977880
[Iter 9] Best Cost: 0.814579
[Iter 9] Best Cost: 0.718461
[Iter 9] Best Cost: 1.228953
[Iter 9] Best Cost: 0.977880
[Iter 10] Best Cost: 0.800130
[Iter 10] Best Cost: 0.716438
[Iter 10] Best Cost: 1.228953
[Iter 10] Best Cost: 0.977880
[Iter 11] Best Cost: 0.800130
[Iter 11] Best Cost: 0.716438
[Iter 11] Best Cost: 1.131138
[Iter 11] Best Cost: 0.930467
[Iter 12] Best Cost: 0.716438
[Iter 12] Best Cost: 0.798244
[Iter 12] Best Cost: 1.131138
[Iter 12] Best Cost: 0.930467
[Iter 13] Best Cost: 0.798244
[Iter 13] Best Cost: 0.716438
[Iter 13] Best Cost: 1.131138
[Iter 13] Best Cost: 0.930467
[Iter 14] Best Cost: 0.798244
[Iter 14] Best Cost: 0.716438
[Iter 14] Best Cost: 1.131138
[Iter 14] Best Cost: 0.930467
[Iter 15] Best Cost: 0.798244
[Iter 15] Best Cost: 0.716438
[Iter 15] Best Cost: 1.131138
[Iter 15] Best Cost: 0.930467
[Iter 16] Best Cost: 0.794172
[Iter 16] Best Cost: 0.693567
[Iter 16] Best Cost: 1.131138
[Iter 16] Best Cost: 0.930467
[Iter 17] Best Cost: 0.794172
[Iter 17] Best Cost: 0.693567
[Iter 17] Best Cost: 1.131138
[Iter 17] Best Cost: 0.930467
[Iter 18] Best Cost: 0.768376
[Iter 18] Best Cost: 0.693567
[Iter 18] Best Cost: 1.131138
[Iter 18] Best Cost: 0.930467
[Iter 19] Best Cost: 0.768376
[Iter 19] Best Cost: 0.693567
[Iter 19] Best Cost: 1.131138
[Iter 19] Best Cost: 0.930467
[Iter 20] Best Cost: 0.734438
[Iter 20] Best Cost: 0.693567
[Iter 20] Best Cost: 1.096222
[Iter 20] Best Cost: 0.926755
[Iter 21] Best Cost: 0.693567
[Iter 21] Best Cost: 0.693567
[Iter 21] Best Cost: 0.693567
[Iter 21] Best Cost: 0.693567
[Iter 22] Best Cost: 0.693567
[Iter 22] Best Cost: 0.693567
[Iter 22] Best Cost: 0.671641
[Iter 22] Best Cost: 0.693567
[Iter 23] Best Cost: 0.693567
[Iter 23] Best Cost: 0.671641
[Iter 23] Best Cost: 0.693567
[Iter 23] Best Cost: 0.693567
[Iter 24] Best Cost: 0.664349
[Iter 24] Best Cost: 0.693567
[Iter 24] Best Cost: 0.693567
[Iter 24] Best Cost: 0.693567
[Iter 25] Best Cost: 0.664349
[Iter 25] Best Cost: 0.693567
[Iter 25] Best Cost: 0.693567
[Iter 25] Best Cost: 0.693567
[Iter 26] Best Cost: 0.664349
[Iter 26] Best Cost: 0.693567
[Iter 26] Best Cost: 0.693567
[Iter 26] Best Cost: 0.693567
[Iter 27] Best Cost: 0.693567
[Iter 27] Best Cost: 0.664349
[Iter 27] Best Cost: 0.693567
[Iter 27] Best Cost: 0.693567
[Iter 28] Best Cost: 0.693567
[Iter 28] Best Cost: 0.664349
[Iter 28] Best Cost: 0.693567
[Iter 28] Best Cost: 0.693567
[Iter 29] Best Cost: 0.693567
[Iter 29] Best Cost: 0.664349
[Iter 29] Best Cost: 0.693567
[Iter 29] Best Cost: 0.693567
[Iter 30] Best Cost: 0.693567
[Iter 30] Best Cost: 0.664349
[Iter 30] Best Cost: 0.693567
[Iter 30] Best Cost: 0.693567
[Iter 31] Best Cost: 0.693567
[Iter 31] Best Cost: 0.664349
[Iter 31] Best Cost: 0.693567
[Iter 31] Best Cost: 0.693567
[Iter 32] Best Cost: 0.660049
[Iter 32] Best Cost: 0.693567
[Iter 32] Best Cost: 0.693567
[Iter 32] Best Cost: 0.693567
[Iter 33] Best Cost: 0.660049
[Iter 33] Best Cost: 0.693567
[Iter 33] Best Cost: 0.693567
[Iter 33] Best Cost: 0.693567
[Iter 34] Best Cost: 0.651924
[Iter 34] Best Cost: 0.693567
[Iter 34] Best Cost: 0.693567
[Iter 34] Best Cost: 0.693567
[Iter 35] Best Cost: 0.651924
[Iter 35] Best Cost: 0.693567
[Iter 35] Best Cost: 0.693567
[Iter 35] Best Cost: 0.693567
[Iter 36] Best Cost: 0.651338
[Iter 36] Best Cost: 0.693567
[Iter 36] Best Cost: 0.693567
[Iter 36] Best Cost: 0.693567
[Iter 37] Best Cost: 0.651338
[Iter 37] Best Cost: 0.693567
[Iter 37] Best Cost: 0.693567
[Iter 37] Best Cost: 0.693567
[Iter 38] Best Cost: 0.651338
[Iter 38] Best Cost: 0.693567
[Iter 38] Best Cost: 0.693567
[Iter 38] Best Cost: 0.693567
[Iter 39] Best Cost: 0.693567
[Iter 39] Best Cost: 0.640813
[Iter 39] Best Cost: 0.693567
[Iter 39] Best Cost: 0.693567
[Iter 40] Best Cost: 0.693567
[Iter 40] Best Cost: 0.639323
[Iter 40] Best Cost: 0.693567
[Iter 40] Best Cost: 0.693567
[Iter 41] Best Cost: 0.639323
[Iter 41] Best Cost: 0.639323
[Iter 41] Best Cost: 0.628031
[Iter 41] Best Cost: 0.639323
[Iter 42] Best Cost: 0.628031
[Iter 42] Best Cost: 0.639323
[Iter 42] Best Cost: 0.639323
[Iter 42] Best Cost: 0.639323
[Iter 43] Best Cost: 0.628031
[Iter 43] Best Cost: 0.639323
[Iter 43] Best Cost: 0.639323
[Iter 43] Best Cost: 0.639323
[Iter 44] Best Cost: 0.605411
[Iter 44] Best Cost: 0.639323
[Iter 44] Best Cost: 0.639323
[Iter 44] Best Cost: 0.639323
[Iter 45] Best Cost: 0.605411
[Iter 45] Best Cost: 0.639323
[Iter 45] Best Cost: 0.639323
[Iter 45] Best Cost: 0.639323
[Iter 46] Best Cost: 0.605411
[Iter 46] Best Cost: 0.639323
[Iter 46] Best Cost: 0.639323
[Iter 46] Best Cost: 0.639323
[Iter 47] Best Cost: 0.639323
[Iter 47] Best Cost: 0.605411
[Iter 47] Best Cost: 0.639323
[Iter 47] Best Cost: 0.639323
[Iter 48] Best Cost: 0.639323
[Iter 48] Best Cost: 0.605411
[Iter 48] Best Cost: 0.639323
[Iter 48] Best Cost: 0.639323
[Iter 49] Best Cost: 0.639323
[Iter 49] Best Cost: 0.605411
[Iter 49] Best Cost: 0.639323
[Iter 49] Best Cost: 0.639323
[Iter 50] Best Cost: 0.639323
[Iter 50] Best Cost: 0.605411
[Iter 50] Best Cost: 0.639323
[Iter 50] Best Cost: 0.639323
[Iter 51] Best Cost: 0.639323
[Iter 51] Best Cost: 0.605411
[Iter 51] Best Cost: 0.639323
[Iter 51] Best Cost: 0.639323
[Iter 52] Best Cost: 0.639323
[Iter 52] Best Cost: 0.605411
[Iter 52] Best Cost: 0.639323
[Iter 52] Best Cost: 0.639323
[Iter 53] Best Cost: 0.639323
[Iter 53] Best Cost: 0.605411
[Iter 53] Best Cost: 0.639323
[Iter 53] Best Cost: 0.639323
[Iter 54] Best Cost: 0.639323
[Iter 54] Best Cost: 0.605411
[Iter 54] Best Cost: 0.639323
[Iter 54] Best Cost: 0.639323
[Iter 55] Best Cost: 0.639323
[Iter 55] Best Cost: 0.605411
[Iter 55] Best Cost: 0.639323
[Iter 55] Best Cost: 0.639323
[Iter 56] Best Cost: 0.639323
[Iter 56] Best Cost: 0.605411
[Iter 56] Best Cost: 0.639323
[Iter 56] Best Cost: 0.639323
[Iter 57] Best Cost: 0.639323
[Iter 57] Best Cost: 0.605411
[Iter 57] Best Cost: 0.639323
[Iter 57] Best Cost: 0.639323
[Iter 58] Best Cost: 0.639323
[Iter 58] Best Cost: 0.605411
[Iter 58] Best Cost: 0.639323
[Iter 58] Best Cost: 0.639323
[Iter 59] Best Cost: 0.639323
[Iter 59] Best Cost: 0.605411
[Iter 59] Best Cost: 0.639323
[Iter 59] Best Cost: 0.639323
[Iter 60] Best Cost: 0.639323
[Iter 60] Best Cost: 0.605411
[Iter 60] Best Cost: 0.639323
[Iter 60] Best Cost: 0.639323
[Iter 61] Best Cost: 0.605411
[Iter 61] Best Cost: 0.605411
[Iter 61] Best Cost: 0.605411
[Iter 61] Best Cost: 0.605411
[Iter 62] Best Cost: 0.605411
[Iter 62] Best Cost: 0.605411
[Iter 62] Best Cost: 0.605411
[Iter 62] Best Cost: 0.605411
[Iter 63] Best Cost: 0.605411
[Iter 63] Best Cost: 0.605411
[Iter 63] Best Cost: 0.605411
[Iter 63] Best Cost: 0.605411
[Iter 64] Best Cost: 0.605411
[Iter 64] Best Cost: 0.602093
[Iter 64] Best Cost: 0.605411
[Iter 64] Best Cost: 0.605411
[Iter 65] Best Cost: 0.605411
[Iter 65] Best Cost: 0.602093
[Iter 65] Best Cost: 0.605411
[Iter 65] Best Cost: 0.605411
[Iter 66] Best Cost: 0.605411
[Iter 66] Best Cost: 0.602093
[Iter 66] Best Cost: 0.605411
[Iter 66] Best Cost: 0.605411
[Iter 67] Best Cost: 0.605411
[Iter 67] Best Cost: 0.602093
[Iter 67] Best Cost: 0.605411
[Iter 67] Best Cost: 0.605411
[Iter 68] Best Cost: 0.605411
[Iter 68] Best Cost: 0.595794
[Iter 68] Best Cost: 0.605411
[Iter 68] Best Cost: 0.605411
[Iter 69] Best Cost: 0.605411
[Iter 69] Best Cost: 0.595794
[Iter 69] Best Cost: 0.605411
[Iter 69] Best Cost: 0.605411
[Iter 70] Best Cost: 0.605411
[Iter 70] Best Cost: 0.595794
[Iter 70] Best Cost: 0.605411
[Iter 70] Best Cost: 0.605411
[Iter 71] Best Cost: 0.605411
[Iter 71] Best Cost: 0.595794
[Iter 71] Best Cost: 0.605411
[Iter 71] Best Cost: 0.605411
[Iter 72] Best Cost: 0.605411
[Iter 72] Best Cost: 0.595794
[Iter 72] Best Cost: 0.605411
[Iter 72] Best Cost: 0.605411
[Iter 73] Best Cost: 0.605411
[Iter 73] Best Cost: 0.595794
[Iter 73] Best Cost: 0.605411
[Iter 73] Best Cost: 0.605411
[Iter 74] Best Cost: 0.605411
[Iter 74] Best Cost: 0.595794
[Iter 74] Best Cost: 0.605411
[Iter 74] Best Cost: 0.605411
[Iter 75] Best Cost: 0.605411
[Iter 75] Best Cost: 0.595794
[Iter 75] Best Cost: 0.605411
[Iter 75] Best Cost: 0.605411
[Iter 76] Best Cost: 0.605411
[Iter 76] Best Cost: 0.593738
[Iter 76] Best Cost: 0.605411
[Iter 76] Best Cost: 0.605411
[Iter 77] Best Cost: 0.605411
[Iter 77] Best Cost: 0.593738
[Iter 77] Best Cost: 0.605411
[Iter 77] Best Cost: 0.605411
[Iter 78] Best Cost: 0.605411
[Iter 78] Best Cost: 0.581806
[Iter 78] Best Cost: 0.605411
[Iter 78] Best Cost: 0.605411
[Iter 79] Best Cost: 0.605411
[Iter 79] Best Cost: 0.581806
[Iter 79] Best Cost: 0.605411
[Iter 79] Best Cost: 0.605411
[Iter 80] Best Cost: 0.605411
[Iter 80] Best Cost: 0.581806
[Iter 80] Best Cost: 0.605411
[Iter 80] Best Cost: 0.605411
[Iter 81] Best Cost: 0.581806
[Iter 81] Best Cost: 0.581806
[Iter 81] Best Cost: 0.581806
[Iter 81] Best Cost: 0.581806
[Iter 82] Best Cost: 0.581806
[Iter 82] Best Cost: 0.581806
[Iter 82] Best Cost: 0.581806
[Iter 82] Best Cost: 0.581806
[Iter 83] Best Cost: 0.581806
[Iter 83] Best Cost: 0.581806
[Iter 83] Best Cost: 0.581806
[Iter 83] Best Cost: 0.581806
[Iter 84] Best Cost: 0.581806
[Iter 84] Best Cost: 0.581806
[Iter 84] Best Cost: 0.581806
[Iter 84] Best Cost: 0.581806
[Iter 85] Best Cost: 0.581806
[Iter 85] Best Cost: 0.581806
[Iter 85] Best Cost: 0.581806
[Iter 85] Best Cost: 0.581806
[Iter 86] Best Cost: 0.581806
[Iter 86] Best Cost: 0.581806
[Iter 86] Best Cost: 0.581806
[Iter 86] Best Cost: 0.581806
[Iter 87] Best Cost: 0.581806
[Iter 87] Best Cost: 0.581806
[Iter 87] Best Cost: 0.581806
[Iter 87] Best Cost: 0.581806
[Iter 88] Best Cost: 0.581806
[Iter 88] Best Cost: 0.581806
[Iter 88] Best Cost: 0.581806
[Iter 88] Best Cost: 0.581806
[Iter 89] Best Cost: 0.581806
[Iter 89] Best Cost: 0.581806
[Iter 89] Best Cost: 0.581806
[Iter 89] Best Cost: 0.581806
[Iter 90] Best Cost: 0.581806
[Iter 90] Best Cost: 0.581806
[Iter 90] Best Cost: 0.581806
[Iter 90] Best Cost: 0.581806
[Iter 91] Best Cost: 0.581806
[Iter 91] Best Cost: 0.581806
[Iter 91] Best Cost: 0.581806
[Iter 91] Best Cost: 0.581806
[Iter 92] Best Cost: 0.581806
[Iter 92] Best Cost: 0.581806
[Iter 92] Best Cost: 0.581806
[Iter 92] Best Cost: 0.581806
[Iter 93] Best Cost: 0.581806
[Iter 93] Best Cost: 0.581806
[Iter 93] Best Cost: 0.581806
[Iter 93] Best Cost: 0.581806
[Iter 94] Best Cost: 0.581806
[Iter 94] Best Cost: 0.581806
[Iter 94] Best Cost: 0.581806
[Iter 94] Best Cost: 0.581806
[Iter 95] Best Cost: 0.581806
[Iter 95] Best Cost: 0.581806
[Iter 95] Best Cost: 0.581806
[Iter 95] Best Cost: 0.581806
[Iter 96] Best Cost: 0.581806
[Iter 96] Best Cost: 0.581806
[Iter 96] Best Cost: 0.581806
[Iter 96] Best Cost: 0.581806
[Iter 97] Best Cost: 0.581806
[Iter 97] Best Cost: 0.581806
[Iter 97] Best Cost: 0.581806
[Iter 97] Best Cost: 0.581806
[Iter 98] Best Cost: 0.581806
[Iter 98] Best Cost: 0.581806
[Iter 98] Best Cost: 0.581806
[Iter 98] Best Cost: 0.581806
[Iter 99] Best Cost: 0.581806
[Iter 99] Best Cost: 0.581806
[Iter 99] Best Cost: 0.581806
[Iter 99] Best Cost: 0.581806
[Iter 100] Best Cost: 0.581806
[Iter 100] Best Cost: 0.581806
[Iter 100] Best Cost: 0.581806
[Iter 100] Best Cost: 0.581806
Parallel CPSO (4 jobs) completed in 360.25 seconds
"""


"""
Running with 8 jobs and particles per island: 100
[Init] Island 1 | Best initial cost: 1.104726
[Init] Island 0 | Best initial cost: 1.285874
[Init] Island 4 | Best initial cost: 1.165441
[Init] Island 3 | Best initial cost: 1.210425
[Init] Island 2 | Best initial cost: 0.719709
[Init] Island 7 | Best initial cost: 1.000729
[Init] Island 6 | Best initial cost: 0.767455
[Init] Island 5 | Best initial cost: 1.503559
[Iter 1] Best Cost: 0.686493
[Iter 1] Best Cost: 0.459812
[Iter 1] Best Cost: 0.895512
[Iter 1] Best Cost: 0.747977
[Iter 1] Best Cost: 0.638115
[Iter 1] Best Cost: 0.505991
[Iter 1] Best Cost: 0.582586
[Iter 1] Best Cost: 0.762061
[Iter 2] Best Cost: 0.459812
[Iter 2] Best Cost: 0.686493
[Iter 2] Best Cost: 0.747977
[Iter 2] Best Cost: 0.895512
[Iter 2] Best Cost: 0.762061
[Iter 2] Best Cost: 0.638115
[Iter 2] Best Cost: 0.582586
[Iter 2] Best Cost: 0.505991
[Iter 3] Best Cost: 0.459812
[Iter 3] Best Cost: 0.747977
[Iter 3] Best Cost: 0.762061
[Iter 3] Best Cost: 0.686493
[Iter 3] Best Cost: 0.895512
[Iter 3] Best Cost: 0.566188
[Iter 3] Best Cost: 0.505991
[Iter 3] Best Cost: 0.577251
[Iter 4] Best Cost: 0.762061
[Iter 4] Best Cost: 0.422541
[Iter 4] Best Cost: 0.698446
[Iter 4] Best Cost: 0.887385
[Iter 4] Best Cost: 0.686493
[Iter 4] Best Cost: 0.566188
[Iter 4] Best Cost: 0.505991
[Iter 4] Best Cost: 0.577251
[Iter 5] Best Cost: 0.675981
[Iter 5] Best Cost: 0.887385
[Iter 5] Best Cost: 0.698446
[Iter 5] Best Cost: 0.422541
[Iter 5] Best Cost: 0.683663
[Iter 5] Best Cost: 0.566188
[Iter 5] Best Cost: 0.505991
[Iter 5] Best Cost: 0.577251
[Iter 6] Best Cost: 0.675981
[Iter 6] Best Cost: 0.556211
[Iter 6] Best Cost: 0.887385
[Iter 6] Best Cost: 0.675703
[Iter 6] Best Cost: 0.422541
[Iter 6] Best Cost: 0.698446
[Iter 6] Best Cost: 0.505991
[Iter 6] Best Cost: 0.577251
[Iter 7] Best Cost: 0.621307
[Iter 7] Best Cost: 0.887385
[Iter 7] Best Cost: 0.556211
[Iter 7] Best Cost: 0.627295
[Iter 7] Best Cost: 0.422541
[Iter 7] Best Cost: 0.698446
[Iter 7] Best Cost: 0.505991
[Iter 7] Best Cost: 0.577251
[Iter 8] Best Cost: 0.621307
[Iter 8] Best Cost: 0.887385
[Iter 8] Best Cost: 0.556211
[Iter 8] Best Cost: 0.627295
[Iter 8] Best Cost: 0.698446
[Iter 8] Best Cost: 0.422541
[Iter 8] Best Cost: 0.505991
[Iter 8] Best Cost: 0.577251
[Iter 9] Best Cost: 0.621307
[Iter 9] Best Cost: 0.556211
[Iter 9] Best Cost: 0.590056
[Iter 9] Best Cost: 0.863456
[Iter 9] Best Cost: 0.698446
[Iter 9] Best Cost: 0.422541
[Iter 9] Best Cost: 0.505991
[Iter 9] Best Cost: 0.561936
[Iter 10] Best Cost: 0.621307
[Iter 10] Best Cost: 0.556211
[Iter 10] Best Cost: 0.590056
[Iter 10] Best Cost: 0.681164
[Iter 10] Best Cost: 0.863456
[Iter 10] Best Cost: 0.505991
[Iter 10] Best Cost: 0.422541
[Iter 10] Best Cost: 0.561936
[Iter 11] Best Cost: 0.621307
[Iter 11] Best Cost: 0.563248
[Iter 11] Best Cost: 0.556211
[Iter 11] Best Cost: 0.863456
[Iter 11] Best Cost: 0.681164
[Iter 11] Best Cost: 0.505991
[Iter 11] Best Cost: 0.422541
[Iter 11] Best Cost: 0.561936
[Iter 12] Best Cost: 0.621307
[Iter 12] Best Cost: 0.556211
[Iter 12] Best Cost: 0.563248
[Iter 12] Best Cost: 0.863456
[Iter 12] Best Cost: 0.681164
[Iter 12] Best Cost: 0.561936
[Iter 12] Best Cost: 0.411548
[Iter 12] Best Cost: 0.505991
[Iter 13] Best Cost: 0.621307
[Iter 13] Best Cost: 0.556211
[Iter 13] Best Cost: 0.863456
[Iter 13] Best Cost: 0.563248
[Iter 13] Best Cost: 0.681164
[Iter 13] Best Cost: 0.561936
[Iter 13] Best Cost: 0.411548
[Iter 13] Best Cost: 0.505991
[Iter 14] Best Cost: 0.621307
[Iter 14] Best Cost: 0.563248
[Iter 14] Best Cost: 0.548746
[Iter 14] Best Cost: 0.863456
[Iter 14] Best Cost: 0.681164
[Iter 14] Best Cost: 0.561936
[Iter 14] Best Cost: 0.402520
[Iter 14] Best Cost: 0.505991
[Iter 15] Best Cost: 0.621307
[Iter 15] Best Cost: 0.563248
[Iter 15] Best Cost: 0.863456
[Iter 15] Best Cost: 0.548746
[Iter 15] Best Cost: 0.561936
[Iter 15] Best Cost: 0.681164
[Iter 15] Best Cost: 0.402520
[Iter 15] Best Cost: 0.505991
[Iter 16] Best Cost: 0.621307
[Iter 16] Best Cost: 0.541224
[Iter 16] Best Cost: 0.563248
[Iter 16] Best Cost: 0.863456
[Iter 16] Best Cost: 0.681164
[Iter 16] Best Cost: 0.561936
[Iter 16] Best Cost: 0.402364
[Iter 16] Best Cost: 0.505991
[Iter 17] Best Cost: 0.621307
[Iter 17] Best Cost: 0.563248
[Iter 17] Best Cost: 0.541224
[Iter 17] Best Cost: 0.863456
[Iter 17] Best Cost: 0.681164
[Iter 17] Best Cost: 0.561936
[Iter 17] Best Cost: 0.389709
[Iter 17] Best Cost: 0.505991
[Iter 18] Best Cost: 0.563248
[Iter 18] Best Cost: 0.621307
[Iter 18] Best Cost: 0.863456
[Iter 18] Best Cost: 0.539336
[Iter 18] Best Cost: 0.681164
[Iter 18] Best Cost: 0.561936
[Iter 18] Best Cost: 0.389709
[Iter 18] Best Cost: 0.505991
[Iter 19] Best Cost: 0.621307
[Iter 19] Best Cost: 0.850457
[Iter 19] Best Cost: 0.563248
[Iter 19] Best Cost: 0.539336
[Iter 19] Best Cost: 0.681164
[Iter 19] Best Cost: 0.561936
[Iter 19] Best Cost: 0.376306
[Iter 19] Best Cost: 0.505991
[Iter 20] Best Cost: 0.621307
[Iter 20] Best Cost: 0.563248
[Iter 20] Best Cost: 0.850457
[Iter 20] Best Cost: 0.539336
[Iter 20] Best Cost: 0.681164
[Iter 20] Best Cost: 0.561671
[Iter 20] Best Cost: 0.505991
[Iter 20] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 21] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 22] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.376306
[Iter 23] Best Cost: 0.361229
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.376306
[Iter 24] Best Cost: 0.361229
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.376306
[Iter 25] Best Cost: 0.361229
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.376306
[Iter 26] Best Cost: 0.361229
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.376306
[Iter 27] Best Cost: 0.361229
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.376306
[Iter 28] Best Cost: 0.361229
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.376306
[Iter 29] Best Cost: 0.361229
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.376306
[Iter 30] Best Cost: 0.361229
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.376306
[Iter 31] Best Cost: 0.361229
[Iter 31] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.361229
[Iter 32] Best Cost: 0.376306
[Iter 32] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.376306
[Iter 33] Best Cost: 0.361229
[Iter 33] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.376306
[Iter 34] Best Cost: 0.361229
[Iter 34] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.361229
[Iter 35] Best Cost: 0.376306
[Iter 35] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.361229
[Iter 36] Best Cost: 0.376306
[Iter 36] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.360927
[Iter 37] Best Cost: 0.376306
[Iter 37] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.347754
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 38] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.346324
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 39] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.346324
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 40] Best Cost: 0.376306
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 41] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 42] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.337445
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 43] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.337445
[Iter 44] Best Cost: 0.346324
[Iter 44] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.346324
[Iter 45] Best Cost: 0.335057
[Iter 45] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.346324
[Iter 46] Best Cost: 0.335057
[Iter 46] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.346324
[Iter 47] Best Cost: 0.335057
[Iter 47] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.346324
[Iter 48] Best Cost: 0.335057
[Iter 48] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.330871
[Iter 49] Best Cost: 0.346324
[Iter 49] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.325328
[Iter 50] Best Cost: 0.346324
[Iter 50] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.325328
[Iter 51] Best Cost: 0.346324
[Iter 51] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.325328
[Iter 52] Best Cost: 0.346324
[Iter 52] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.325328
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 53] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.325328
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 54] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.325328
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 55] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.325328
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 56] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.325328
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 57] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.325328
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 58] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.325328
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 59] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.325328
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 60] Best Cost: 0.346324
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 61] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 62] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 63] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 64] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 65] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 66] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 67] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 68] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 69] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 70] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 71] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 72] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 73] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 74] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 75] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 76] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 77] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 78] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 79] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 80] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 81] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 82] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 83] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 84] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 85] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 86] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 87] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 88] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 89] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 90] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 91] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 92] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 93] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 94] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 95] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 96] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 97] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 98] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 99] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
[Iter 100] Best Cost: 0.325328
Parallel CPSO (8 jobs) completed in 304.88 seconds
"""


"""
[FINAL RESULTS]
Jobs=1: best=0.2632±0.0000, time=1391.40s
Jobs=2: best=0.3167±0.0000, time=762.20s
Jobs=4: best=0.5818±0.0000, time=360.25s
Jobs=8: best=0.3253±0.0000, time=304.88s
"""