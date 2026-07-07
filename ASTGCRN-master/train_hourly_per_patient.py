#!/usr/bin/env python3
"""
ASTGCRN for Code Blue hourly analysis — GLOBAL PRE-TRAIN + PER-PATIENT RESIDUAL.

Nodes = 4 event types (char, inp, lab, proc) with 4×4 co-occurrence adjacency.
Features: pooled counts across 6 ICUss per patient per hour → (N, 48, 4).
Pre-train on ALL patients' pre-crisis data (hours 0-23).
Per-patient residual on post-crisis data (hours 24-47) → DiD outcome.
"""
import os, json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models.ASTGCRN import ASTGCRN

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR    = str(Path(__file__).resolve().parent / 'data' / 'MIMIC_CODEBLUE')
OUT_DIR     = str(Path(__file__).resolve().parents[1] / 'processed')
os.makedirs(OUT_DIR, exist_ok=True)

TENSOR_FILE = f'{DATA_DIR}/MIMIC_CODEBLUE_hourly_tensor.npy'
INDEX_FILE  = f'{DATA_DIR}/MIMIC_CODEBLUE_hourly.csv'

# Hyperparameters
LAG        = 6
HORIZON    = 3
EMBED_DIM  = 4
RNN_UNITS  = 32
NUM_LAYERS  = 1
CHEB_K      = 2
EPOCHS      = 30
BATCH_SIZE  = 64
LR          = 0.001
PATIENCE    = 5

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Load Data ──────────────────────────────────────────────────────────────
tensor   = np.load(TENSOR_FILE).astype(np.float32)  # (N, 48, 6, 4)
index_df = pd.read_csv(INDEX_FILE)

N, T, N_ICU, D_raw = tensor.shape
print(f"Data: {N} patients × {T}h × {N_ICU} ICUss × {D_raw} raw features")

# Pool across ICUss → (N, 48, 4)
X_pooled = tensor.mean(axis=2)  # (N, 48, 4)
print(f"Pooled (per patient per hour): {X_pooled.shape}")

# Normalize per feature (fit on pre-crisis hours 0-23 only)
pre_mask = np.zeros(T, dtype=bool)
pre_mask[:24] = True

pre_data = X_pooled[:, pre_mask]  # (N, 24, 4)
g_mean   = pre_data.mean(axis=(0,1), keepdims=True)
g_std    = pre_data.std(axis=(0,1), keepdims=True) + 1e-8
X_norm   = (X_pooled - g_mean) / g_std

print(f"Normalizer: mean={g_mean.squeeze()}  std={g_std.squeeze()}")

# ── ASTGCRN args ─────────────────────────────────────────────────────────
class ModelArgs:
    num_nodes   = 4       # 4 event-type nodes
    input_dim   = 1       # 1 scalar per node per timestep
    output_dim  = 4       # predict 4 features per node
    horizon     = HORIZON
    embed_dim   = EMBED_DIM
    cheb_k      = CHEB_K
    rnn_units   = RNN_UNITS
    num_layers  = NUM_LAYERS
    device      = device
    default_graph = True

args = ModelArgs()

# ── Dataset ────────────────────────────────────────────────────────────────
class SlidingDataset(Dataset):
    def __init__(self, X_norm, lag, horizon):
        self.X_norm = X_norm
        self.indices = []
        # pre-crisis: hours 0-23
        for pid in range(X_norm.shape[0]):
            for start in range(24 - lag - horizon + 1):
                self.indices.append((pid, start))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        pid, start = self.indices[idx]
        x = self.X_norm[pid, start:start+LAG]                     # (lag, 4)
        y = self.X_norm[pid, start+LAG:start+LAG+HORIZON]         # (hor, 4)
        x_t = torch.from_numpy(x).unsqueeze(-1)                   # (lag, 4, 1)
        y_t = torch.from_numpy(y)                                  # (hor, 4)
        return x_t, y_t


class PostCrisisDataset(Dataset):
    def __init__(self, X_norm, lag, horizon):
        self.X_norm = X_norm
        self.items = []
        for pid in range(X_norm.shape[0]):
            for start in range(24, 48 - lag - horizon + 1):
                x = X_norm[pid, start:start+lag]
                y = X_norm[pid, start+lag:start+lag+horizon]
                self.items.append((
                    pid,
                    torch.from_numpy(x).unsqueeze(-1),   # (lag, 4, 1)
                    torch.from_numpy(y)                   # (hor, 4)
                ))

    def __len__(self):
        return len(self.items)


# ── Training ──────────────────────────────────────────────────────────────
def train():
    print(f"\n=== Training Global ASTGCRN ===")
    print(f"  lag={LAG}, horizon={HORIZON}, embed_dim={EMBED_DIM}, rnn={RNN_UNITS}, layers={NUM_LAYERS}")

    train_ds = SlidingDataset(X_norm, LAG, HORIZON)
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    print(f"  Training samples: {len(train_ds)}")

    model = ASTGCRN(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = nn.L1Loss()

    best_loss = float('inf')
    patience_cnt = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss, count = 0.0, 0
        for x, y in train_ld:
            # x: (B, lag, 4, 1)  y: (B, horizon, 4)
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            pred = model(x, None)[:, :, :, 0]   # (B, horizon, 4)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            count += x.size(0)

        avg_loss = total_loss / count
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f'{OUT_DIR}/astgcrn_global_best.pt')
            patience_cnt = 0
        else:
            patience_cnt += 1

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | loss={avg_loss:.4f} | best={best_loss:.4f}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(f'{OUT_DIR}/astgcrn_global_best.pt'))
    print(f"  Best loss: {best_loss:.4f}")
    return model


def compute_residuals(model):
    print("\n=== Computing per-patient post-crisis residuals ===")
    ds = PostCrisisDataset(X_norm, LAG, HORIZON)
    print(f"  Post-crisis samples: {len(ds)}")

    patient_mae = {pid: [] for pid in range(N)}
    model.eval()

    with torch.no_grad():
        for pid, x, y in ds:
            x_t = x.unsqueeze(0).to(device)   # (1, lag, 4, 1)
            pred = model(x_t, None)[:, :, :, 0].squeeze(0).cpu().numpy()  # (hor, 4)
            y_np = y.numpy()
            mae = np.abs(pred - y_np).mean()
            patient_mae[pid].append(mae)

    results = []
    for pid, maes in patient_mae.items():
        if len(maes) > 0:
            row = index_df.iloc[pid]
            results.append({
                'subject_id': int(row['subject_id']),
                'icu': row['icu'],
                'pagerank': float(row['pagerank']),
                'residual_mae': float(np.mean(maes)),
                'n_samples': len(maes)
            })

    return pd.DataFrame(results)


def main():
    t0 = time.time()

    model = train()
    results_df = compute_residuals(model)

    print(f"\nValid patients: {len(results_df)}")
    out_path = f'{OUT_DIR}/per_patient_residual_mae.csv'
    results_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    # Per-ICU summary
    print("\nResidual MAE by ICUs:")
    summary = results_df.groupby('icu')['residual_mae'].agg(['mean','median','std','count']).sort_values('mean')
    print(summary.round(4).to_string())

    # OLS
    import statsmodels.api as sm
    results_df = results_df.dropna()

    X = sm.add_constant(results_df[['pagerank']])
    y = results_df['residual_mae']
    mod = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': results_df['subject_id']})
    print(f"\n=== OLS: residual_MAE ~ pagerank (N={len(y)}) ===")
    print(f"  Intercept: {mod.params['const']:.4f}  p={mod.pvalues['const']:.4f}")
    print(f"  pagerank: {mod.params['pagerank']:.4f}  p={mod.pvalues['pagerank']:.4f}")
    print(f"  R²: {mod.rsquared:.4f}")

    # With ICUs FE
    icu_fe = pd.get_dummies(results_df['icu'], drop_first=True).astype(float)
    X2 = pd.concat([results_df[['pagerank']].astype(float), icu_fe], axis=1)
    X2 = sm.add_constant(X2)
    mod2 = sm.OLS(y, X2.values).fit(cov_type='cluster', cov_kwds={'groups': results_df['subject_id'].values})
    print(f"\n=== OLS: residual_MAE ~ pagerank + ICUs_fe ===")
    print(f"  pagerank: {mod2.params[0]:.4f}  p={mod2.pvalues[0]:.4f}")
    print(f"  R²: {mod2.rsquared:.4f}")

    print(f"\nTotal: {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()
