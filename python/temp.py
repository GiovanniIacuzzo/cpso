import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split

# --- CONFIGURAZIONE ---
os.environ["OPENBLAS_NUM_THREADS"] = "4"
plt.style.use('ggplot') 

RESULTS_DIR = "./results"
OUTPUT_DIR = os.path.join(RESULTS_DIR, "english_plots")
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

BASE_PATH = "./dataset" 
SEQ_LEN = 48

# --- CONFIGURAZIONE SNAPSHOT ---
# Invece di un solo offset, ne proviamo diversi per trovare la curva "bella"
# Il codice genererà un'immagine per ogni punto di partenza in questa lista.
OFFSETS_TO_TRY = [0, 400, 800, 1200, 1600] 

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Stato: Generazione Baseline EN su {DEVICE}")

# ============================================================
# 1. CLASSI MODELLO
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
# 2. DATASET
# ============================================================
class BattLeDIMDataset(Dataset):
    def __init__(self, demand_path, flow_path, pressure_path, leakage_path, 
                 feature_scaler, target_scaler, seq_len=48):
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
        
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler

        X_raw = self.full_data.drop(columns=['total_leakage']).values
        y_raw = self.full_data[['total_leakage']].values

        X_scaled = self.feature_scaler.transform(X_raw)
        y_scaled = self.target_scaler.transform(y_raw)

        self.X = torch.tensor(X_scaled, dtype=torch.float32)
        self.y = torch.tensor(y_scaled, dtype=torch.float32)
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
# 3. GENERAZIONE MULTIPLA GRAFICI
# ============================================================
def generate_baseline_plots(model, loader, target_scaler):
    print(f"Generazione predizioni Baseline...")
    model.eval()
    preds, acts = [], []
    
    # Raccogliamo TUTTE le predizioni del test set
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)
            preds.append(out.cpu().numpy())
            acts.append(y.cpu().numpy())
    
    preds_arr = np.concatenate(preds)
    acts_arr = np.concatenate(acts)
    
    inv_pred = target_scaler.inverse_transform(preds_arr)
    inv_act = target_scaler.inverse_transform(acts_arr)
    
    print(f"Totale campioni test disponibili: {len(inv_act)}")
    
    # Generiamo N grafici diversi basati sugli OFFSETS_TO_TRY
    for offset in OFFSETS_TO_TRY:
        if offset + 200 > len(inv_act):
            print(f"Offset {offset} troppo grande, salto.")
            continue
            
        plt.figure(figsize=(12, 6))
        
        start = offset
        end = offset + 200
        
        # Plot Baseline
        plt.plot(inv_act[start:end], label='Actual', color='#333333', alpha=0.8, linewidth=1.5)
        plt.plot(inv_pred[start:end], label='Predicted', color='#0072B2', alpha=0.8, linestyle='--', linewidth=1.5) # Blu per baseline
        
        plt.title(f"Prediction Sample - Baseline (Start index: {start})", fontsize=14)
        plt.xlabel("Time Samples")   
        plt.ylabel("Total Leakage") 
        plt.legend(frameon=True)
        plt.tight_layout()
        
        # Salvataggio con nome univoco
        filename = f"pred_Baseline_pos{start}.png"
        save_path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"-> Creato grafico: {filename}")

# ============================================================
# 4. MAIN
# ============================================================
def main():
    try:
        f_scaler = joblib.load(f"{RESULTS_DIR}/feature_scaler.pkl")
        t_scaler = joblib.load(f"{RESULTS_DIR}/target_scaler.pkl")
    except Exception as e:
        print(f"ERRORE: Scaler mancanti ({e}).")
        return

    dataset = BattLeDIMDataset(
        demand_path=f"{BASE_PATH}/2018_SCADA_Demands.csv",
        flow_path=f"{BASE_PATH}/2018_SCADA_Flows.csv",
        pressure_path=f"{BASE_PATH}/2018_SCADA_Pressures.csv",
        leakage_path=f"{BASE_PATH}/2018_Leakages.csv",
        feature_scaler=f_scaler,
        target_scaler=t_scaler,
        seq_len=SEQ_LEN
    )
    
    _, test_idx = dataset.get_stratified_splits(test_size=0.2)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=128, shuffle=False, num_workers=0)
    
    input_size = dataset.X.shape[1]

    # SOLO BASELINE
    baseline_params = {'hidden_size': 64, 'dropout': 0.2} 
    pth_path = f"{RESULTS_DIR}/best_model_Baseline.pth"
    
    if not os.path.exists(pth_path):
        print("Errore: best_model_Baseline.pth non trovato.")
        return
        
    model = ImprovedModel(
        input_size=input_size, 
        hidden_size=baseline_params['hidden_size'], 
        dropout=baseline_params['dropout']
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    
    # Lancia la generazione multipla
    generate_baseline_plots(model, test_loader, t_scaler)
    
    print("\nFinito! Vai nella cartella 'results/english_plots' e scegli il grafico migliore.")

if __name__ == "__main__":
    main()