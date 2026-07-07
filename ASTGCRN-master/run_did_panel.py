#!/usr/bin/env python3
"""
Panel DiD following merge_panels_and_run_did_fe.py:
- Panel: ICUs × period (pre/post)
- Outcome: log1p(residual_mae)
- Control: log1p(y_mean) — period mean event count
- Moderator: PageRank (z-score)
- DiD term: Post × PageRank_z
- Method: PanelOLS + entity/time FE + WLS
"""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

# --- 1. Load per-patient residual MAE ---────────────────────────
df = pd.read_csv('/home/pharmacy-department/research/pharmacy/processed/per_patient_residual_mae_pre_post.csv')
print(f"Patients: {len(df)}")
print(df.groupby('icu')[['residual_mae_pre','residual_mae_post','residual_mae_delta']].mean().round(4))

# --- 2. Period-level y_mean per patient ---──────────────────────────────
# Use raw X_pooled (X_norm is normalized)
tensor = np.load('/home/pharmacy-department/research/pharmacy/ASTGCRN-master/data/MIMIC_CODEBLUE/MIMIC_CODEBLUE_hourly_tensor.npy').astype(np.float32)
N, T, N_ICU, D = tensor.shape
X_pooled = tensor.mean(axis=2)  # (N, 48, 4)

pre_mean  = X_pooled[:, :24].mean(axis=1)   # (N, 4) per-feature
post_mean = X_pooled[:, 24:].mean(axis=1)

# Total event count per period (sum across 4 features)
pre_sum  = pre_mean.sum(axis=1)   # (N,)
post_sum = post_mean.mean(axis=1)  # note: verify sum vs mean

# y_mean = sum of events across features and hours per period
# pre period: mean across hours of sum across features
pre_y  = X_pooled[:, :24].mean(axis=1).sum(axis=1)   # scalar per patient
post_y = X_pooled[:, 24:].mean(axis=1).sum(axis=1)

df['y_mean_pre']  = pre_y[df.index if len(df)==N else np.arange(len(df))[:len(df)]]
df['y_mean_post'] = post_y[df.index if len(df)==N else np.arange(len(df))[:len(df)]]

# If index misaligned, use positional indexing
df = df.reset_index(drop=True)
df['y_mean_pre']  = pre_y[:len(df)]
df['y_mean_post'] = post_y[:len(df)]

print(f"\nPre y_mean: mean={df['y_mean_pre'].mean():.4f}")
print(f"Post y_mean: mean={df['y_mean_post'].mean():.4f}")



agg = df.groupby('icu').agg(
    pagerank       = ('pagerank', 'first'),
    residual_mae_pre  = ('residual_mae_pre',  'mean'),
    residual_mae_post = ('residual_mae_post', 'mean'),
    y_mean_pre      = ('y_mean_pre',  'mean'),
    y_mean_post     = ('y_mean_post', 'mean'),
    n_patients      = ('subject_id', 'count')
).reset_index()

print("\nICU aggregation:")
print(agg[['icu','pagerank','residual_mae_pre','residual_mae_post','n_patients']].to_string(index=False))

# Build panel
rows = []
for _, r in agg.iterrows():
    # pre row
    rows.append({
        'icu': r['icu'], 'pagerank': r['pagerank'],
        'period': 'pre', 'Post': 0,
        'residual_mae': r['residual_mae_pre'],
        'y_mean': r['y_mean_pre']
    })
    # post row
    rows.append({
        'icu': r['icu'], 'pagerank': r['pagerank'],
        'period': 'post', 'Post': 1,
        'residual_mae': r['residual_mae_post'],
        'y_mean': r['y_mean_post']
    })

panel = pd.DataFrame(rows)
panel['log_mae'] = np.log1p(panel['residual_mae'])
panel['log_y']   = np.log1p(panel['y_mean'])

# PageRank z-score (across ICUss)
pr_mean = panel['pagerank'].mean()
pr_std  = panel['pagerank'].std(ddof=1)
panel['PageRank_z'] = (panel['pagerank'] - pr_mean) / pr_std
panel['Post_Mod']   = panel['Post'] * panel['PageRank_z']

print("\nFull panel:")
print(panel[['icu','period','log_mae','log_y','PageRank_z','Post_Mod']].to_string(index=False))

# ── 4. PanelOLS DiD ────────────────────────────────────────────────────────
# WLS weight = y_mean
panel['weight'] = panel['y_mean'].clip(lower=1e-6)

print(f"\n=== PanelOLS: log_mae ~ Post_Mod + log_y ===")
print(f"  entity_effects=True, time_effects=True")
print(f"  N={len(panel)} (6 ICUss × 2 periods)")

mod = PanelOLS(
    panel['log_mae'],
    panel[['Post_Mod', 'log_y']],
    entity_effects=True,
    time_effects=True,
    weights=panel['weight']
)
res = mod.fit(cov_type='clustered', cluster_entity=True)
print(res.summary.as_text)

# ── 5. Without entity FE (pure DiD) ────────────────────────────────────────
print("\n=== Without entity FE (pure DiD) ===")
import statsmodels.api as sm
X = sm.add_constant(panel[['Post_Mod', 'log_y']])
ols = sm.OLS(panel['log_mae'], X).fit()
print(ols.summary())

# ── 6. Save ────────────────────────────────────────────────────────────────
panel.to_csv('/home/pharmacy-department/research/pharmacy/processed/did_panel_residual_mae.csv', index=False)
print("\nSaved: did_panel_residual_mae.csv")
