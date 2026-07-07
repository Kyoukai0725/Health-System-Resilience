#!/usr/bin/env python3
"""
Patient-level DiD (merge_panels framework):
- Outcome: log1p(residual_mae_post) - log1p(residual_mae_pre)  ← DiD
- Or: log1p(residual_mae_post) with pre-period control
- Moderator: PageRank_z (continuous, z-scored)
- Control: log1p(residual_mae_pre)
- SE: clustered by ICUs (since N=5433 patients, cluster by 6 ICUss)
- Method: WLS + robust SE
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

# --- 1. Load data ---────────────────────────────────────────────────────────────
df = pd.read_csv('/home/pharmacy-department/research/pharmacy/processed/per_patient_residual_mae_pre_post.csv')
df = df.reset_index(drop=True)
print(f"Patients: {len(df)}, ICUss: {df['icu'].nunique()}")
print(df.groupby('icu')[['pagerank','residual_mae_pre','residual_mae_post']].mean().round(4))

# --- 2. Align y_mean by position ---────────────────────────────────────────────
tensor = np.load('/home/pharmacy-department/research/pharmacy/ASTGCRN-master/data/MIMIC_CODEBLUE/MIMIC_CODEBLUE_hourly_tensor.npy').astype(np.float32)
N_t, T, N_ICU, D = tensor.shape
X_pooled = tensor.mean(axis=2)  # (N, 48, 4)
pre_y  = X_pooled[:, :24].mean(axis=1).sum(axis=1)
post_y = X_pooled[:, 24:].mean(axis=1).sum(axis=1)
df['y_mean_pre']  = pre_y[:len(df)]
df['y_mean_post'] = post_y[:len(df)]

# --- 3. log-transform (log1p) ---──────────────────────────────────────
df['log_mae_pre']  = np.log1p(df['residual_mae_pre'])
df['log_mae_post'] = np.log1p(df['residual_mae_post'])
df['log_y_pre']    = np.log1p(df['y_mean_pre'])
df['log_y_post']   = np.log1p(df['y_mean_post'])

# DiD outcome: log(post) - log(pre)
df['log_mae_did'] = df['log_mae_post'] - df['log_mae_pre']

# PageRank z-score (continuous)
pr_mean = df['pagerank'].mean()
pr_std  = df['pagerank'].std(ddof=1)
df['PageRank_z'] = (df['pagerank'] - pr_mean) / pr_std

print("\nDiD outcome by ICUs:")
print(df.groupby('icu')['log_mae_did'].agg(['mean','median','std','count']).round(4))

# ── 4. Patient-level DiD: log_mae_post ~ Post_Mod + log_mae_pre ─────────────
# Spec: outcome ~ Post_Mod + log_y
# Post_Mod = PageRank_z (all patients in post window)
# DiD estimate = PageRank_z coefficient

# DiD = PageRank_z coef (equal-weight WLS)
# Control pre-period residual MAE via log_y_pre
print("\n" + "="*70)
print("Model 1: log_mae_post ~ PageRank_z + log_mae_pre (WLS, robust SE)")
print("="*70)

X = sm.add_constant(df[['PageRank_z', 'log_mae_pre']])
y = df['log_mae_post']
# WLS: weight = y_mean_pre (per reference script)
w = df['y_mean_pre'].clip(lower=1e-6)
mod1 = sm.WLS(y, X, weights=w).fit(cov_type='cluster', cov_kwds={'groups': df['icu']})
print(f"N={len(y)}, R²={mod1.rsquared:.4f}")
print(f"  Intercept: {mod1.params['const']:.4f}  p={mod1.pvalues['const']:.4f}")
print(f"  PageRank_z: {mod1.params['PageRank_z']:.4f}  p={mod1.pvalues['PageRank_z']:.4f}")
print(f"  log_mae_pre: {mod1.params['log_mae_pre']:.4f}  p={mod1.pvalues['log_mae_pre']:.4f}")

# --- 5. Direct DiD: log_mae_did ~ PageRank_z --- ────────────────────────────────
print("\n" + "="*70)
print("Model 2 (DiD): log_mae_did ~ PageRank_z (WLS, cluster ICUs)")
print("="*70)
X2 = sm.add_constant(df[['PageRank_z']])
y2 = df['log_mae_did']
w2 = df['y_mean_pre'].clip(lower=1e-6)
mod2 = sm.WLS(y2, X2, weights=w2).fit(cov_type='cluster', cov_kwds={'groups': df['icu']})
print(f"N={len(y2)}, R²={mod2.rsquared:.4f}")
print(f"  Intercept: {mod2.params['const']:.4f}  p={mod2.pvalues['const']:.4f}")
print(f"  PageRank_z: {mod2.params['PageRank_z']:.4f}  p={mod2.pvalues['PageRank_z']:.4f}")

# ── 6. Also: pure DiD with ICUs FE ───────────────────────────────────────────
print("\n" + "="*70)
print("Model 3: log_mae_post ~ PageRank_z + log_mae_pre + ICUs FE (OLS)")
print("="*70)
icu_d = pd.get_dummies(df['icu'], drop_first=True).astype(float)
X3 = pd.concat([df[['PageRank_z', 'log_mae_pre']], icu_d], axis=1)
X3 = sm.add_constant(X3)
y3 = df['log_mae_post']
mod3 = sm.OLS(y3, X3.values).fit(cov_type='cluster', cov_kwds={'groups': df['icu'].values})
print(f"N={len(y3)}, R²={mod3.rsquared:.4f}")
pr_idx = list(X3.columns).index('PageRank_z')
print(f"  PageRank_z: {mod3.params[pr_idx]:.4f}  p={mod3.pvalues[pr_idx]:.4f}")

# ── 7. Reference script exact spec ─────────────────────────────────────────
print("\n" + "="*70)
print("Model 4 (Reference spec): log_mae ~ Post_Mod + log_y_pre")
print("Post_Mod = 1 * PageRank_z (all post-period)")
print("="*70)
X4 = sm.add_constant(df[['PageRank_z', 'log_y_pre']])
y4 = df['log_mae_post']
w4 = df['y_mean_pre'].clip(lower=1e-6)
mod4 = sm.WLS(y4, X4, weights=w4).fit(cov_type='cluster', cov_kwds={'groups': df['icu']})
print(f"N={len(y4)}, R²={mod4.rsquared:.4f}")
print(f"  PageRank_z: {mod4.params['PageRank_z']:.4f}  p={mod4.pvalues['PageRank_z']:.4f}")
print(f"  log_y_pre: {mod4.params['log_y_pre']:.4f}  p={mod4.pvalues['log_y_pre']:.4f}")

# ── 8. ICUs-level aggregation for sanity check ────────────────────────────────
print("\n" + "="*70)
print("ICU-level DiD (N=6, for reference)")
print("="*70)
icu_agg = df.groupby('icu').agg(
    pagerank      = ('pagerank', 'first'),
    log_mae_pre   = ('log_mae_pre', 'mean'),
    log_mae_post  = ('log_mae_post', 'mean'),
    log_mae_did   = ('log_mae_did', 'mean'),
    y_mean_pre    = ('y_mean_pre', 'mean'),
    n             = ('subject_id', 'count')
).reset_index()
pr_mean6 = icu_agg['pagerank'].mean()
pr_std6  = icu_agg['pagerank'].std(ddof=1)
icu_agg['PageRank_z'] = (icu_agg['pagerank'] - pr_mean6) / pr_std6
print(icu_agg[['icu','pagerank','PageRank_z','log_mae_pre','log_mae_post','log_mae_did']].round(4).to_string(index=False))
X_icu = sm.add_constant(icu_agg[['PageRank_z', 'log_mae_pre']])
y_icu = icu_agg['log_mae_did']
mod_icu = sm.OLS(y_icu, X_icu).fit()
print(f"\nICU-level DiD: PageRank_z coefficient = {mod_icu.params['PageRank_z']:.4f}  p={mod_icu.pvalues['PageRank_z']:.4f}")
