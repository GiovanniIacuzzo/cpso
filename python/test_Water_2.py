import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import warnings
import time
import json
import joblib
from optimizer import CPSO

# --- CONFIGURAZIONE SISTEMA ---
os.environ["OPENBLAS_NUM_THREADS"] = "4"
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Miglioramento estetica grafici
plt.style.use('ggplot') 

RESULTS_DIR = "./results"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print(f"Stato: Utilizzo dispositivo {DEVICE}")

# ============================================================
# 1. DATASET
# ============================================================
class BattLeDIMDataset(Dataset):
    def __init__(self, demand_path, flow_path, pressure_path, leakage_path, seq_len=48):
        self.seq_len = seq_len
        def load_battledim_file(filepath):
            if not os.path.exists(filepath): raise FileNotFoundError(f"Missing: {filepath}")
            df = pd.read_csv(filepath, sep=";", dtype=str)
            try: df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], format='%Y-%m-%d %H:%M:%S')
            except: df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
            df.set_index(df.columns[0], inplace=True)
            for col in df.columns:
                df[col] = df[col].str.replace(',', '.', regex=False)
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df.interpolate(method='time').fillna(0)

        print("--- Caricamento Dati ---")
        flows = load_battledim_file(flow_path)
        pressures = load_battledim_file(pressure_path)
        leakages = load_battledim_file(leakage_path)
        
        pressures_roll = pressures.rolling(window=6, min_periods=1).mean().add_suffix('_roll')
        flows_roll = flows.rolling(window=6, min_periods=1).mean().add_suffix('_roll')
        pressures_diff = pressures.diff().fillna(0).add_suffix('_diff')
        hour = pressures.index.hour
        time_feats = pd.DataFrame({'sin_hour': np.sin(2*np.pi*hour/24.0), 'cos_hour': np.cos(2*np.pi*hour/24.0)}, index=pressures.index)

        features = pd.concat([pressures, flows, pressures_roll, flows_roll, pressures_diff, time_feats], axis=1)
        target = leakages.sum(axis=1).to_frame(name='total_leakage')
        self.full_data = features.join(target, how='inner').dropna()
        
        self.feature_scaler = StandardScaler()
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

        X_raw = self.full_data.drop(columns=['total_leakage']).values
        y_raw = self.full_data[['total_leakage']].values

        self.X = torch.tensor(self.feature_scaler.fit_transform(X_raw), dtype=torch.float32)
        self.y = torch.tensor(self.target_scaler.fit_transform(y_raw), dtype=torch.float32)
        self.y_raw_values = y_raw

    def __len__(self): return len(self.X) - self.seq_len
    def __getitem__(self, i): return self.X[i:i+self.seq_len], self.y[i+self.seq_len]

    def get_stratified_splits(self, test_size=0.2):
        indices = np.arange(len(self))
        targets = self.y_raw_values[self.seq_len:]
        bins = np.digitize(targets.flatten(), bins=[0.001, 5.0, 20.0, 50.0])
        train_idx, test_idx = train_test_split(indices, test_size=test_size, stratify=bins, random_state=42, shuffle=True)
        return train_idx, test_idx

# ============================================================
# 2. MODELLO
# ============================================================
class AttentionBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
    def forward(self, lstm_output):
        weights = F.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(weights * lstm_output, dim=1)
        return context

class ImprovedModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True)
        self.attn = AttentionBlock(hidden_size * 2)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        ctx = self.attn(out)
        return self.regressor(ctx)

# ============================================================
# 3. GLOBAL SETUP & OBJECTIVE FUNCTION
# ============================================================
BASE_PATH = "./dataset"
SEQ_LEN = 48
TRIAL_HISTORY = [] 
GLOBAL_DATASET = None
TRAIN_LOADER = None
TEST_LOADER = None
INPUT_SIZE = 0

def setup_data():
    global GLOBAL_DATASET, TRAIN_LOADER, TEST_LOADER, INPUT_SIZE
    if GLOBAL_DATASET is not None: return

    print("--- Setup Iniziale Dati ---")
    GLOBAL_DATASET = BattLeDIMDataset(
        demand_path=f"{BASE_PATH}/2018_SCADA_Demands.csv",
        flow_path=f"{BASE_PATH}/2018_SCADA_Flows.csv",
        pressure_path=f"{BASE_PATH}/2018_SCADA_Pressures.csv",
        leakage_path=f"{BASE_PATH}/2018_Leakages.csv",
        seq_len=SEQ_LEN
    )
    
    joblib.dump(GLOBAL_DATASET.feature_scaler, f"{RESULTS_DIR}/feature_scaler.pkl")
    joblib.dump(GLOBAL_DATASET.target_scaler, f"{RESULTS_DIR}/target_scaler.pkl")

    train_idx, test_idx = GLOBAL_DATASET.get_stratified_splits(test_size=0.2)
    TRAIN_LOADER = DataLoader(Subset(GLOBAL_DATASET, train_idx), batch_size=128, shuffle=True, num_workers=0)
    TEST_LOADER = DataLoader(Subset(GLOBAL_DATASET, test_idx), batch_size=128, shuffle=False, num_workers=0)
    INPUT_SIZE = GLOBAL_DATASET.X.shape[1]

def objective_function(positions):
    costs = []
    # Aumentiamo leggermente per avere stime più solide
    PROXY_EPOCHS = 5      
    # Usiamo un numero di batch sufficiente a vedere la variabilità dei dati
    LIMIT_BATCHES = 100   
    
    for i, pos in enumerate(positions):
        if isinstance(pos, torch.Tensor): p = pos.detach().cpu().numpy()
        else: p = pos
        
        # --- Mapping Modificato (Spazio di ricerca più ampio) ---
        # LR: permettiamo valori più bassi [1e-5, 1e-2] per precisione finale
        lr_val = 10 ** (-5 + 3 * p[0]) 
        
        # Hidden: [32, 128] - Diamo più libertà sulla dimensione
        hidden_val = int(32 + (128 - 32) * p[1])
        
        # Dropout: [0.0, 0.4] - 0.5 a volte è troppo alto per regressione
        drop_val = 0.4 * p[2]
        
        # Weight Decay: [1e-6, 1e-2]
        wd_val = 10 ** (-6 + 4 * p[3])
        
        loss_score = 100.0
        
        try:
            model = ImprovedModel(input_size=INPUT_SIZE, hidden_size=hidden_val, dropout=drop_val).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=wd_val)
            criterion = nn.HuberLoss(delta=0.5)
            
            # Per tracciare la stabilità
            best_epoch_val_loss = float('inf')
            
            for epoch in range(PROXY_EPOCHS):
                # --- TRAIN ---
                model.train()
                train_losses = []
                for j, (x, y) in enumerate(TRAIN_LOADER):
                    if j >= LIMIT_BATCHES: break 
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    optimizer.zero_grad()
                    loss = criterion(model(x), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_losses.append(loss.item())
                
                # --- VAL ---
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for j, (x, y) in enumerate(TEST_LOADER):
                        if j >= LIMIT_BATCHES: break
                        val_losses.append(criterion(model(x.to(DEVICE)), y.to(DEVICE)).item())
                
                avg_train = np.mean(train_losses)
                avg_val = np.mean(val_losses)
                
                # --- IL SEGRETO: SCORE COMPOSITO ---
                # Cerchiamo bassa loss MA anche basso gap (evitare overfitting)
                # Penalizziamo se la rete è instabile
                gap = abs(avg_train - avg_val)
                score = avg_val + (0.5 * gap) 
                
                if score < best_epoch_val_loss:
                    best_epoch_val_loss = score
            
            # Se è andato tutto bene, il costo è il miglior score visto
            if not (np.isnan(best_epoch_val_loss) or np.isinf(best_epoch_val_loss)):
                loss_score = best_epoch_val_loss
            
        except Exception as e:
            # print(f"Error: {e}") # Debug se serve
            loss_score = 100.0
            
        costs.append(loss_score)

        # Log per analisi post-hoc
        TRIAL_HISTORY.append({
            'lr': lr_val,
            'hidden_size': hidden_val,
            'dropout': drop_val,
            'weight_decay': wd_val,
            'loss': loss_score
        })

    return torch.tensor(costs, dtype=torch.float32, device=DEVICE)

# ============================================================
# 4. TRAINING COMPLETO
# ============================================================
def full_training_and_evaluate(params, name, epochs=20):
    lr = params['lr']
    hidden_size = params['hidden_size']
    dropout = params['dropout']
    weight_decay = params['weight_decay']
    
    # Intestazione chiara
    print(f"\n{'='*60}")
    print(f"[{name}] STARTING TRAINING")
    print(f"Config: H={hidden_size}, LR={lr:.5f}, Drop={dropout:.2f}, WD={weight_decay:.5f}")
    print(f"{'='*60}")
    
    model = ImprovedModel(input_size=INPUT_SIZE, hidden_size=hidden_size, dropout=dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=len(TRAIN_LOADER), epochs=epochs)
    criterion = nn.HuberLoss(delta=0.5)
    
    detailed_history = []
    best_loss = float('inf')
    start_time = time.time()
    
    # Loop Epoche
    for epoch in range(epochs):
        model.train()
        train_epoch_loss = []
        
        # --- Barra di avanzamento sui batch ---
        pbar = tqdm(TRAIN_LOADER, desc=f"Ep {epoch+1}/{epochs}", unit="batch", leave=False)
        
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_epoch_loss.append(loss.item())
            
            # Aggiorna la barra in tempo reale con la loss corrente
            pbar.set_postfix({'batch_loss': f"{loss.item():.4f}"})
            
        # Validazione
        model.eval()
        val_epoch_loss = []
        with torch.no_grad():
            for x, y in TEST_LOADER:
                val_epoch_loss.append(criterion(model(x.to(DEVICE)), y.to(DEVICE)).item())
        
        avg_train = np.mean(train_epoch_loss)
        avg_val = np.mean(val_epoch_loss)
        abs_diff = abs(avg_train - avg_val)
        
        # Salvataggio dati
        detailed_history.append({
            'Model_Type': name,
            'Epoch': epoch + 1,
            'Train_Loss': avg_train,
            'Val_Loss': avg_val,
            'Abs_Diff_Loss': abs_diff,
            'LR': lr,
            'Hidden': hidden_size,
            'Dropout': dropout,
            'Weight_Decay': weight_decay
        })
        
        # Checkpoint Migliore Modello
        is_best = ""
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), f"{RESULTS_DIR}/best_model_{name}.pth")
            is_best = "(*)" # nuovo best model
        
        # --- PRINT AD OGNI EPOCA ---
        # Stampa pulita che rimane nello storico
        print(f"Ep {epoch+1:02d}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | Diff: {abs_diff:.4f} {is_best}")

    total_time = time.time() - start_time
    
    # Caricamento e Metriche Finali
    print(f"\n[{name}] Training Completato in {total_time:.1f}s. Calcolo metriche sul Best Model...")
    model.load_state_dict(torch.load(f"{RESULTS_DIR}/best_model_{name}.pth"))
    model.eval()
    
    preds, acts = [], []
    with torch.no_grad():
        for x, y in TEST_LOADER:
            preds.append(model(x.to(DEVICE)).cpu().numpy())
            acts.append(y.cpu().numpy())
    
    inv_pred = GLOBAL_DATASET.target_scaler.inverse_transform(np.concatenate(preds))
    inv_act = GLOBAL_DATASET.target_scaler.inverse_transform(np.concatenate(acts))
    
    final_metrics = {
        'Model_Type': name,
        'MAE': float(mean_absolute_error(inv_act, inv_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(inv_act, inv_pred))),
        'R2': float(r2_score(inv_act, inv_pred)),
        'Training_Time': float(total_time),
        'Best_Val_Loss': float(best_loss)
    }
    
    for row in detailed_history:
        row.update(final_metrics)

    # Plot Predizioni
    plt.figure(figsize=(12, 6))
    plt.plot(inv_act[:200], label='Reale', color='#333333', alpha=0.8, linewidth=1.5)
    plt.plot(inv_pred[:200], label='Predetto', color='#E24A33', alpha=0.8, linestyle='--', linewidth=1.5)
    plt.title(f"Prediction Sample - {name}", fontsize=14)
    plt.xlabel("Campioni temporali")
    plt.ylabel("Leakage Total")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/pred_{name}.png", dpi=300)
    plt.close()

    return detailed_history, final_metrics

# ============================================================
# 5. FUNZIONE PLOTTING COMPARATIVO
# ============================================================
def plot_comparative_curves(df_history):
    """
    Crea grafici comparativi avanzati tra Baseline e Optimized.
    """
    baseline_data = df_history[df_history['Model_Type'] == 'Baseline']
    optimized_data = df_history[df_history['Model_Type'] == 'Optimized']
    
    epochs = baseline_data['Epoch'].values

    # 1. Grafico Convergenza Classica (Train e Val)
    plt.figure(figsize=(12, 6))
    
    # Baseline
    plt.plot(epochs, baseline_data['Train_Loss'], label='Base Train', color='blue', linestyle='--', alpha=0.5)
    plt.plot(epochs, baseline_data['Val_Loss'], label='Base Val', color='blue', linewidth=2)
    
    # Optimized
    plt.plot(epochs, optimized_data['Train_Loss'], label='Opt Train', color='red', linestyle='--', alpha=0.5)
    plt.plot(epochs, optimized_data['Val_Loss'], label='Opt Val', color='red', linewidth=2)
    
    plt.title("Convergence Comparison: Baseline vs Optimized", fontsize=14)
    plt.xlabel("Epochs")
    plt.ylabel("Huber Loss")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/comparison_convergence.png", dpi=300)
    plt.close()

    # 2. NUOVO GRAFICO: Differenza Assoluta (Gap Analysis)
    # Mostra |Train - Val| per capire chi è più stabile
    plt.figure(figsize=(12, 6))
    
    plt.plot(epochs, baseline_data['Abs_Diff_Loss'], label=r'Baseline $|Train - Val|$', 
             color='blue', marker='o', markersize=4, linewidth=1.5)
    
    plt.plot(epochs, optimized_data['Abs_Diff_Loss'], label=r'Optimized $|Train - Val|$', 
             color='red', marker='s', markersize=4, linewidth=1.5)
    
    plt.fill_between(epochs, baseline_data['Abs_Diff_Loss'], color='blue', alpha=0.1)
    plt.fill_between(epochs, optimized_data['Abs_Diff_Loss'], color='red', alpha=0.1)

    plt.title("Generalization Gap Analysis (|Train Loss - Val Loss|)", fontsize=14)
    plt.xlabel("Epochs")
    plt.ylabel("Absolute Loss Difference")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/comparison_gap_diff.png", dpi=300)
    plt.close()

def plot_advanced_analysis(baseline_metrics, opt_metrics, baseline_model, opt_model, test_loader, trial_history):
    
    # 1. Calcolo Residui (Errori)
    baseline_model.eval()
    opt_model.eval()
    preds_base, preds_opt, actuals = [], [], []
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            p_b = baseline_model(x).cpu().numpy()
            p_o = opt_model(x).cpu().numpy()
            act = y.cpu().numpy()
            
            preds_base.append(p_b)
            preds_opt.append(p_o)
            actuals.append(act)
    
    # Inverse transform per tornare ai valori reali (litri/sec)
    inv_base = GLOBAL_DATASET.target_scaler.inverse_transform(np.concatenate(preds_base))
    inv_opt = GLOBAL_DATASET.target_scaler.inverse_transform(np.concatenate(preds_opt))
    inv_act = GLOBAL_DATASET.target_scaler.inverse_transform(np.concatenate(actuals))
    
    residuals_base = inv_act - inv_base
    residuals_opt = inv_act - inv_opt

    # --- PLOT 1: ISTOGRAMMA RESIDUI ---
    plt.figure(figsize=(10, 6))
    plt.hist(residuals_base, bins=50, alpha=0.5, label='Baseline Error', color='blue', density=True)
    plt.hist(residuals_opt, bins=50, alpha=0.5, label='Optimized Error', color='red', density=True)
    plt.axvline(0, color='black', linestyle='--', linewidth=1)
    plt.title("Distribuzione degli Errori (Residui)")
    plt.xlabel("Errore (Reale - Predetto)")
    plt.ylabel("Densità")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{RESULTS_DIR}/residuals_distribution.png", dpi=300)
    plt.close()
    
    # --- PLOT 2: PARALLEL COORDINATES (Lo spazio di ricerca) ---
    # Mostra come l'ottimizzatore ha esplorato i parametri
    if len(trial_history) > 0:
        df_trials = pd.DataFrame(trial_history)
        
        # Filtriamo solo i trial con loss decenti per pulire il grafico (es. sotto 0.1 o il 90esimo percentile)
        cutoff = df_trials['loss'].quantile(0.90) 
        df_plot = df_trials[df_trials['loss'] < cutoff].copy()
        
        # Normalizziamo i dati per il grafico (0-1)
        cols = ['lr', 'hidden_size', 'dropout', 'weight_decay', 'loss']
        df_norm = df_plot[cols].copy()
        for c in cols:
            df_norm[c] = (df_norm[c] - df_norm[c].min()) / (df_norm[c].max() - df_norm[c].min())
        
        plt.figure(figsize=(12, 6))
        pd.plotting.parallel_coordinates(df_norm, 'loss', colormap='viridis', alpha=0.3)
        # Rimuoviamo la legenda automatica perché è troppo grande, mettiamo solo titolo
        plt.legend([],[], frameon=False) 
        plt.title("Esplorazione Spazio Iperparametri (Colore = Loss)")
        plt.ylabel("Valore Normalizzato")
        plt.savefig(f"{RESULTS_DIR}/hyperparameter_space.png", dpi=300)
        plt.close()

    print("[INFO] Analisi avanzata (Residui e Spazio parametri) generata.")
# ============================================================
# 6. MAIN
# ============================================================
def run_experiment():
    setup_data()
    
    baseline_params = {
        'lr': 0.0001,           # 1e-4
        'hidden_size': 64,
        'dropout': 0.2,
        'weight_decay': 0.0    # Spesso un piccolo WD aiuta, qui è 0
    }
    
    print("\n=== AVVIO OTTIMIZZAZIONE CPSO ===")
    
    options = {
        "particles": 15,
        "mu_max": 0.9,
        "mu_min": 0.4,
        "dt": 0.1,
        "Cognitive_constant": 2.0, 
        "Social_constant": 2.0,
        "max_velocity": 0.5,
        "epsilon": 0.05,
        "early_stopping_patience": 10,
        "early_stopping_delta": 1e-5,
        "n_jobs": 1,        
        "verbose": 1,
        "seed": 42
    }
    MAX_ITERATIONS = 50
    
    start_opt = time.time()
    optimizer = CPSO(objective_function, dim=4, lb=[0]*4, ub=[1]*4, options=options, device=DEVICE)
    
    def progress_callback(opt_instance, i):
        print(f" >> CPSO Iter {i+1}/{MAX_ITERATIONS} | Global Best Loss: {opt_instance.global_best_cost:.5f}")

    # LANCIO DEL CPSO
    best_cost, best_pos, cpso_history = optimizer.run(max_iters=MAX_ITERATIONS, callback=progress_callback)
    
    if isinstance(best_pos, torch.Tensor): p = best_pos.detach().cpu().numpy()
    else: p = best_pos

    optimized_params = {
        'lr': float(10 ** (-4 + 2 * p[0])),
        'hidden_size': int(16 + (128 - 16) * p[1]),
        'dropout': float(0.5 * p[2]),
        'weight_decay': float(10 ** (-6 + 4 * p[3]))
    }
    
    opt_duration = time.time() - start_opt
    
    # Plot CPSO
    plt.figure(figsize=(10, 5))
    plt.plot(cpso_history, marker='o', color='purple')
    plt.title("CPSO Optimization Trace")
    plt.xlabel("Iteration")
    plt.ylabel("Best Global Cost")
    plt.grid(True)
    plt.savefig(f"{RESULTS_DIR}/cpso_convergence.png", dpi=300)
    plt.close()

    with open(f"{RESULTS_DIR}/best_params.json", 'w') as f:
        json.dump(optimized_params, f, indent=4)
        
    print(f"\n>>> Ottimizzazione conclusa in {opt_duration:.1f}s")
    print(f">>> Parametri Ottimi: {optimized_params}")

    print("\n=== TRAINING FINALE & LOGGING DETTAGLIATO ===")
    FINAL_EPOCHS = 20
    
    # Eseguo training e raccolgo i dati storici
    hist_base, metrics_base = full_training_and_evaluate(baseline_params, "Baseline", epochs=FINAL_EPOCHS)
    hist_opt, metrics_opt = full_training_and_evaluate(optimized_params, "Optimized", epochs=FINAL_EPOCHS)
    
    # Creazione DataFrame Unico Completo
    all_history = hist_base + hist_opt
    df_detailed = pd.DataFrame(all_history)
    
    # Riordino colonne per leggibilità
    cols_order = ['Model_Type', 'Epoch', 'Train_Loss', 'Val_Loss', 'Abs_Diff_Loss', 
                  'MAE', 'RMSE', 'R2', 'LR', 'Hidden', 'Dropout', 'Weight_Decay', 'Training_Time']
    df_detailed = df_detailed[cols_order]
    
    # Salvataggio CSV Master
    csv_path = f"{RESULTS_DIR}/complete_experiment_log.csv"
    df_detailed.to_csv(csv_path, index=False)
    print(f"\n[INFO] Log dettagliato salvato in: {csv_path}")

    # Calcolo Gain Percentuale
    mae_imp = ((metrics_base['MAE'] - metrics_opt['MAE']) / metrics_base['MAE']) * 100
    rmse_imp = ((metrics_base['RMSE'] - metrics_opt['RMSE']) / metrics_base['RMSE']) * 100
    
    print("\n=== ANALISI DEL VALORE AGGIUNTO ===")
    print(f"Miglioramento MAE:  {mae_imp:.2f}% (Meno errore medio assoluto)")
    print(f"Miglioramento RMSE: {rmse_imp:.2f}% (Meno errori gravi/outlier)")
    
    # Confronto Parametri (Complessità Modello)
    # Ricostruiamo i modelli per contare i parametri
    mod_base = ImprovedModel(INPUT_SIZE, baseline_params['hidden_size']).to(DEVICE)
    mod_opt = ImprovedModel(INPUT_SIZE, optimized_params['hidden_size']).to(DEVICE)
    
    params_base = sum(p.numel() for p in mod_base.parameters())
    params_opt = sum(p.numel() for p in mod_opt.parameters())
    
    print(f"Parametri Rete Base: {params_base:,}")
    print(f"Parametri Rete Opt:  {params_opt:,}")
    
    if params_opt < params_base:
        print(f"--> SUCCESSO: La rete ottimizzata è più piccola del {((params_base-params_opt)/params_base)*100:.1f}%!")
    else:
        print(f"--> La rete ottimizzata è più grande, giustificata dal miglioramento delle performance.")

    # Carica i pesi migliori per i grafici residui
    mod_base.load_state_dict(torch.load(f"{RESULTS_DIR}/best_model_Baseline.pth"))
    mod_opt.load_state_dict(torch.load(f"{RESULTS_DIR}/best_model_Optimized.pth"))

    # Generazione Grafici Comparativi Avanzati
    plot_comparative_curves(df_detailed)
    
    # Genera i grafici extra
    plot_advanced_analysis(metrics_base, metrics_opt, mod_base, mod_opt, TEST_LOADER, TRIAL_HISTORY)


if __name__ == "__main__":
    run_experiment()

"""
(CPSO-environment) giovanni02@MacBook-Air-del-Professore cpso % python '/Users/giovanni02/Desktop/Progetti/cpso/python/test_
(CPSO-environment) giovanni02@MacBook-Air-del-Professore cpso % python '/Users/giovanni02/Desktop/Progetti/cpso/python/test_Water_2.py'
Stato: Utilizzo dispositivo mps
--- Setup Iniziale Dati ---
--- Caricamento Dati ---

=== AVVIO OTTIMIZZAZIONE CPSO ===
[Init] Island 0 | Best initial cost: 0.001605
[Run] Starting optimization for 50 iterations on island 0
[Iter 1] Best Cost: 0.001598
 >> CPSO Iter 1/50 | Global Best Loss: 0.00160
[Iter 2] Best Cost: 0.001489
 >> CPSO Iter 2/50 | Global Best Loss: 0.00149
[Iter 3] Best Cost: 0.001489
 >> CPSO Iter 3/50 | Global Best Loss: 0.00149
[Iter 4] Best Cost: 0.001489
 >> CPSO Iter 4/50 | Global Best Loss: 0.00149
[Iter 5] Best Cost: 0.001489
 >> CPSO Iter 5/50 | Global Best Loss: 0.00149
[Iter 6] Best Cost: 0.001489
 >> CPSO Iter 6/50 | Global Best Loss: 0.00149
[Iter 7] Best Cost: 0.001489
 >> CPSO Iter 7/50 | Global Best Loss: 0.00149
[Iter 8] Best Cost: 0.001360
 >> CPSO Iter 8/50 | Global Best Loss: 0.00136
[Iter 9] Best Cost: 0.001360
 >> CPSO Iter 9/50 | Global Best Loss: 0.00136
[Iter 10] Best Cost: 0.001199
 >> CPSO Iter 10/50 | Global Best Loss: 0.00120
[Iter 11] Best Cost: 0.001199
 >> CPSO Iter 11/50 | Global Best Loss: 0.00120
[Iter 12] Best Cost: 0.001199
 >> CPSO Iter 12/50 | Global Best Loss: 0.00120
[Iter 13] Best Cost: 0.001199
 >> CPSO Iter 13/50 | Global Best Loss: 0.00120
[Iter 14] Best Cost: 0.001199
 >> CPSO Iter 14/50 | Global Best Loss: 0.00120
[Iter 15] Best Cost: 0.001199
 >> CPSO Iter 15/50 | Global Best Loss: 0.00120
[Iter 16] Best Cost: 0.001199
 >> CPSO Iter 16/50 | Global Best Loss: 0.00120
[Iter 17] Best Cost: 0.001199
 >> CPSO Iter 17/50 | Global Best Loss: 0.00120
[Iter 18] Best Cost: 0.001199
 >> CPSO Iter 18/50 | Global Best Loss: 0.00120
[Iter 19] Best Cost: 0.001083
 >> CPSO Iter 19/50 | Global Best Loss: 0.00108
[Iter 20] Best Cost: 0.001083
 >> CPSO Iter 20/50 | Global Best Loss: 0.00108
[Iter 21] Best Cost: 0.001083
 >> CPSO Iter 21/50 | Global Best Loss: 0.00108
[Iter 22] Best Cost: 0.001083
 >> CPSO Iter 22/50 | Global Best Loss: 0.00108
[Iter 23] Best Cost: 0.001083
 >> CPSO Iter 23/50 | Global Best Loss: 0.00108
[Iter 24] Best Cost: 0.001083
 >> CPSO Iter 24/50 | Global Best Loss: 0.00108
[Iter 25] Best Cost: 0.001083
 >> CPSO Iter 25/50 | Global Best Loss: 0.00108
[Iter 26] Best Cost: 0.001083
 >> CPSO Iter 26/50 | Global Best Loss: 0.00108
[Iter 27] Best Cost: 0.001083
 >> CPSO Iter 27/50 | Global Best Loss: 0.00108
[Iter 28] Best Cost: 0.001083
 >> CPSO Iter 28/50 | Global Best Loss: 0.00108
[Iter 29] Best Cost: 0.001083
 >> CPSO Iter 29/50 | Global Best Loss: 0.00108
[CPSO-0] Early stopping at iteration 29
[Run] Finished. Best cost: 0.001083

>>> Ottimizzazione conclusa in 7020.6s
>>> Parametri Ottimi: {'lr': 0.006280615925788879, 'hidden_size': 16, 'dropout': 0.0, 'weight_decay': 9.999999974752427e-07}

=== TRAINING FINALE & LOGGING DETTAGLIATO ===

============================================================
[Baseline] STARTING TRAINING
Config: H=64, LR=0.00010, Drop=0.20, WD=0.00000
============================================================
Ep 01/20 | Train: 0.0502 | Val: 0.0158 | Diff: 0.0343 (*)                                                                                          
Ep 02/20 | Train: 0.0211 | Val: 0.0042 | Diff: 0.0168 (*)                                                                                          
Ep 03/20 | Train: 0.0127 | Val: 0.0031 | Diff: 0.0096 (*)                                                                                          
Ep 04/20 | Train: 0.0085 | Val: 0.0020 | Diff: 0.0065 (*)                                                                                          
Ep 05/20 | Train: 0.0056 | Val: 0.0017 | Diff: 0.0039 (*)                                                                                          
Ep 06/20 | Train: 0.0040 | Val: 0.0013 | Diff: 0.0027 (*)                                                                                          
Ep 07/20 | Train: 0.0029 | Val: 0.0011 | Diff: 0.0018 (*)                                                                                          
Ep 08/20 | Train: 0.0024 | Val: 0.0009 | Diff: 0.0014 (*)                                                                                          
Ep 09/20 | Train: 0.0019 | Val: 0.0008 | Diff: 0.0011 (*)                                                                                          
Ep 10/20 | Train: 0.0016 | Val: 0.0007 | Diff: 0.0009 (*)                                                                                          
Ep 11/20 | Train: 0.0014 | Val: 0.0006 | Diff: 0.0008 (*)                                                                                          
Ep 12/20 | Train: 0.0013 | Val: 0.0006 | Diff: 0.0007 (*)                                                                                          
Ep 13/20 | Train: 0.0012 | Val: 0.0005 | Diff: 0.0006 (*)                                                                                          
Ep 14/20 | Train: 0.0011 | Val: 0.0005 | Diff: 0.0006                                                                                              
Ep 15/20 | Train: 0.0010 | Val: 0.0005 | Diff: 0.0006 (*)                                                                                          
Ep 16/20 | Train: 0.0010 | Val: 0.0005 | Diff: 0.0005 (*)                                                                                          
Ep 17/20 | Train: 0.0010 | Val: 0.0005 | Diff: 0.0005                                                                                              
Ep 18/20 | Train: 0.0009 | Val: 0.0004 | Diff: 0.0005 (*)                                                                                          
Ep 19/20 | Train: 0.0009 | Val: 0.0005 | Diff: 0.0005                                                                                              
Ep 20/20 | Train: 0.0009 | Val: 0.0004 | Diff: 0.0005 (*)                                                                                          

[Baseline] Training Completato in 305.3s. Calcolo metriche sul Best Model...

============================================================
[Optimized] STARTING TRAINING
Config: H=16, LR=0.00628, Drop=0.00, WD=0.00000
============================================================
Ep 01/20 | Train: 0.0567 | Val: 0.0040 | Diff: 0.0526 (*)                                                                                          
Ep 02/20 | Train: 0.0030 | Val: 0.0017 | Diff: 0.0013 (*)                                                                                          
Ep 03/20 | Train: 0.0015 | Val: 0.0010 | Diff: 0.0005 (*)                                                                                          
Ep 04/20 | Train: 0.0011 | Val: 0.0013 | Diff: 0.0001                                                                                              
Ep 05/20 | Train: 0.0010 | Val: 0.0010 | Diff: 0.0000 (*)                                                                                          
Ep 06/20 | Train: 0.0009 | Val: 0.0004 | Diff: 0.0006 (*)                                                                                          
Ep 07/20 | Train: 0.0008 | Val: 0.0011 | Diff: 0.0003                                                                                              
Ep 08/20 | Train: 0.0007 | Val: 0.0023 | Diff: 0.0016                                                                                              
Ep 09/20 | Train: 0.0007 | Val: 0.0003 | Diff: 0.0004 (*)                                                                                          
Ep 10/20 | Train: 0.0006 | Val: 0.0006 | Diff: 0.0000                                                                                              
Ep 11/20 | Train: 0.0005 | Val: 0.0002 | Diff: 0.0003 (*)                                                                                          
Ep 12/20 | Train: 0.0005 | Val: 0.0002 | Diff: 0.0003 (*)                                                                                          
Ep 13/20 | Train: 0.0004 | Val: 0.0002 | Diff: 0.0002 (*)                                                                                          
Ep 14/20 | Train: 0.0003 | Val: 0.0002 | Diff: 0.0001                                                                                              
Ep 15/20 | Train: 0.0003 | Val: 0.0001 | Diff: 0.0002 (*)                                                                                          
Ep 16/20 | Train: 0.0002 | Val: 0.0002 | Diff: 0.0001                                                                                              
Ep 17/20 | Train: 0.0002 | Val: 0.0001 | Diff: 0.0001 (*)                                                                                          
Ep 18/20 | Train: 0.0002 | Val: 0.0001 | Diff: 0.0001 (*)                                                                                          
Ep 19/20 | Train: 0.0002 | Val: 0.0001 | Diff: 0.0001                                                                                              
Ep 20/20 | Train: 0.0001 | Val: 0.0001 | Diff: 0.0001 (*)                                                                                          

[Optimized] Training Completato in 265.3s. Calcolo metriche sul Best Model...

[INFO] Log dettagliato salvato in: ./results/complete_experiment_log.csv

=== ANALISI DEL VALORE AGGIUNTO ===
Miglioramento MAE:  57.49% (Meno errore medio assoluto)
Miglioramento RMSE: 55.19% (Meno errori gravi/outlier)
Parametri Rete Base: 196,482
Parametri Rete Opt:  23,010
--> SUCCESSO: La rete ottimizzata è più piccola del 88.3%!
[INFO] Analisi avanzata (Residui e Spazio parametri) generata.
(CPSO-environment) giovanni02@MacBook-Air-del-Professore cpso % 
"""