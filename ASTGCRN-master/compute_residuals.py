#!/usr/bin/env python3
"""Batch residual computation via DataLoader."""
import os, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models.ASTGCRN import ASTGCRN

DATA_DIR  = '/home/pharmacy-department/research/pharmacy/ASTGCRN-master/data/MIMIC_CODEBLUE'
OUT_DIR   = '/home/pharmacy-department/research/pharmacy/processed'
MODEL_PT  = f'{OUT_DIR}/astgcrn_global_best.pt'

TENSOR_FILE = f'{DATA_DIR}/MIMIC_CODEBLUE_hourly_tensor.npy'
INDEX_FILE  = f'{DATA_DIR}/MIMIC_CODEBLUE_hourly.csv'

LAG=6; HORIZON=3; EMBED_DIM=4; RNN_UNITS=32; NUM_LAYERS=1; CHEB_K=2
BATCH_SIZE=256

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load
tensor   = np.load(TENSOR_FILE).astype(np.float32)  # (N, 48, 6, 4)
index_df = pd.read_csv(INDEX_FILE)
N, T, N_ICU, D_raw = tensor.shape
print(f"Data: {N} × {T}h × {N_ICU} × {D_raw}")

# Pool across ICUss → (N, 48, 4)
X_pooled = X_pooled = tensor.mean(axis=2)  # (N, 48, 4)

# Normalize (same as training)
pre_mask = np.zeros(T, dtype=bool); pre_mask[:24] = True
pre_data = X_pooled[:, pre_mask]
g_mean = pre_data.mean(axis=(0,1), keepdims=True)
g_std  = pre_data.std(axis=(0,1), keepdims=True) + 1e-8
X_norm = (X_pooled - g_mean) / g_std
print(f"Normalized: {X_norm.shape}")

class ModelArgs:
    num_nodes=4; input_dim=1; output_dim=4
    horizon=HORIZON; embed_dim=EMBED_DIM; cheb_k=CHEB_K
    rnn_units=RNN_UNITS; num_layers=NUM_LAYERS
    device=device; default_graph=True

# Build post-crisis dataset as (pid, start_hour) index
post_samples = []
for pid in range(N):
    for start in range(24, 48 - LAG - HORIZON + 1):
        post_samples.append((pid, start))
print(f"Post-crisis samples: {len(post_samples)}")

class PostDS(Dataset):
    def __init__(self, X_norm, samples, lag, horizon):
        self.X = X_norm
        self.samples = samples
        self.lag = lag; self.horizon = horizon
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        pid, start = self.samples[idx]
        x = torch.from_numpy(self.X[pid, start:start+self.lag]).float()  # (lag, 4)
        y = torch.from_numpy(self.X[pid, start+self.lag:start+self.lag+self.horizon]).float()
        return pid, x.unsqueeze(-1), y  # x→(lag,4,1) y→(hor,4)

ds = PostDS(X_norm, post_samples, LAG, HORIZON)
ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = ASTGCRN(ModelArgs()).to(device)
model.load_state_dict(torch.load(MODEL_PT, map_location=device))
model.eval()
print("Model loaded.")

# Collect per-patient MAEs
pid_maes = {pid: [] for pid in range(N)}
with torch.no_grad():
    for batch_idx, (pids, x, y) in enumerate(ld):
        x = x.to(device).float()
        y = y.float()
        pred = model(x, None)[:, :, :, 0].cpu()  # (B, hor, 4)
        mae  = torch.abs(pred - y).mean(dim=(1,2)).numpy()  # (B,)
        for p, m in zip(pids.tolist(), mae.tolist()):
            pid_maes[p].append(m)
        if (batch_idx+1) % 50 == 0:
            print(f"  batch {batch_idx+1}/{len(ld)}")

# Build results
results = []
for pid, maes in pid_maes.items():
    if len(maes) > 0:
        row = index_df.iloc[pid]
        results.append({
            'subject_id': int(row['subject_id']),
            'icu': row['icu'],
            'pagerank': float(row['pagerank']),
            'residual_mae': float(np.mean(maes)),
            'n_samples': len(maes)
        })

df = pd.DataFrame(results)
print(f"\nValid patients: {len(df)}")
out = f'{OUT_DIR}/per_patient_residual_mae.csv'
df.to_csv(out, index=False)
print(f"Saved: {out}")

# Summary
print("\nResidual MAE by ICUs:")
print(df.groupby('icu')['residual_mae'].agg(['mean','median','std','count']).sort_values('mean').round(4))

# DiD OLS
import statsmodels.api as sm
df = df.dropna()
X = sm.add_constant(df[['pagerank']])
mod = sm.OLS(df['residual_mae'], X).fit(cov_type='cluster', cov_kwds={'groups': df['subject_id']})
print(f"\nOLS residual_MAE ~ pagerank (N={len(df)}):")
print(f"  Intercept={mod.params['const']:.4f} p={mod.pvalues['const']:.4f}")
print(f"  pagerank={mod.params['pagerank']:.4f} p={mod.pvalues['pagerank']:.4f}  R²={mod.rsquared:.4f}")

# ICUs FE
icu_d = pd.get_dummies(df['icu'], drop_first=True).astype(float).values
X2 = np.column_stack([df['pagerank'].values, icu_d])
X2 = sm.add_constant(X2)
mod2 = sm.OLS(df['residual_mae'].values, X2).fit(cov_type='cluster', cov_kwds={'groups': df['subject_id'].values})
print(f"\n+ ICUs FE: pagerank={mod2.params[0]:.4f} p={mod2.pvalues[0]:.4f}  R²={mod2.rsquared:.4f}")
