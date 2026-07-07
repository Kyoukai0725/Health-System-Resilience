#!/usr/bin/env python3
"""Compute pre/post residual MAE for DiD panel."""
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

tensor   = np.load(TENSOR_FILE).astype(np.float32)
index_df = pd.read_csv(INDEX_FILE)
N, T, N_ICU, D_raw = tensor.shape
print(f"Data: {N} × {T}h × {N_ICU} × {D_raw}")

X_pooled = tensor.mean(axis=2)  # (N, 48, 4)

pre_mask = np.zeros(T, dtype=bool); pre_mask[:24] = True
pre_data = X_pooled[:, pre_mask]
g_mean = pre_data.mean(axis=(0,1), keepdims=True)
g_std  = pre_data.std(axis=(0,1), keepdims=True) + 1e-8
X_norm = (X_pooled - g_mean) / g_std

class ModelArgs:
    num_nodes=4; input_dim=1; output_dim=4
    horizon=HORIZON; embed_dim=EMBED_DIM; cheb_k=CHEB_K
    rnn_units=RNN_UNITS; num_layers=NUM_LAYERS
    device=device; default_graph=True

class SlidingDS(Dataset):
    def __init__(self, X, lag, horizon, start_range):
        self.X = X
        self.lag = lag; self.horizon = horizon
        self.items = []
        for pid in range(X.shape[0]):
            for start in start_range:
                x = torch.from_numpy(X[pid, start:start+lag]).float().unsqueeze(-1)
                y = torch.from_numpy(X[pid, start+lag:start+lag+horizon]).float()
                self.items.append((pid, start, x, y))
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]

def compute_mae(model, ds, batch_size=256):
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    pid_maes = {pid: [] for pid in range(N)}
    model.eval()
    with torch.no_grad():
        for batch_idx, (pids, _, x, y) in enumerate(ld):
            x = x.to(device).float()
            y = y.float()
            pred = model(x, None)[:, :, :, 0].cpu()
            mae  = torch.abs(pred - y).mean(dim=(1,2)).numpy()
            for p, m in zip(pids.tolist(), mae.tolist()):
                pid_maes[p].append(m)
            if (batch_idx+1) % 50 == 0:
                print(f"    batch {batch_idx+1}/{len(ld)}")
    return pid_maes

# Build datasets
PRE_RANGE  = list(range(24 - LAG - HORIZON + 1))   # 0..15  (16 windows)
POST_RANGE = list(range(24, 48 - LAG - HORIZON + 1))  # 24..38 (15 windows)

pre_ds  = SlidingDS(X_norm, LAG, HORIZON, PRE_RANGE)
post_ds = SlidingDS(X_norm, LAG, HORIZON, POST_RANGE)
print(f"Pre windows: {len(PRE_RANGE)}, Post windows: {len(POST_RANGE)}")
print(f"Pre samples: {len(pre_ds)}, Post samples: {len(post_ds)}")

model = ASTGCRN(ModelArgs()).to(device)
model.load_state_dict(torch.load(MODEL_PT, map_location=device))
model.eval()
print("Model loaded.\n")

print("Computing PRE-crisis MAE..."); t0 = time.time()
pre_maes  = compute_mae(model, pre_ds)
print(f"  done in {time.time()-t0:.0f}s")

print("Computing POST-crisis MAE..."); t0 = time.time()
post_maes = compute_mae(model, post_ds)
print(f"  done in {time.time()-t0:.0f}s")

# Build patient-level results
results = []
for pid in range(N):
    row = index_df.iloc[pid]
    pre_mae  = np.mean(pre_maes[pid])  if pre_maes[pid]  else np.nan
    post_mae = np.mean(post_maes[pid]) if post_maes[pid] else np.nan
    delta    = post_mae - pre_mae if not (np.isnan(pre_mae) or np.isnan(post_mae)) else np.nan
    results.append({
        'subject_id': int(row['subject_id']),
        'icu':        row['icu'],
        'pagerank':   float(row['pagerank']),
        'residual_mae_pre':  float(pre_mae),
        'residual_mae_post': float(post_mae),
        'residual_mae_delta': float(delta),
        'n_pre':  len(pre_maes[pid]),
        'n_post': len(post_maes[pid])
    })

df = pd.DataFrame(results)
df.to_csv(f'{OUT_DIR}/per_patient_residual_mae_pre_post.csv', index=False)
print(f"\nSaved: {OUT_DIR}/per_patient_residual_mae_pre_post.csv")
print(df[['icu','residual_mae_pre','residual_mae_post','residual_mae_delta']].groupby('icu').mean().round(4))
