#!/usr/bin/env python3
"""
ARIMA sensitivity analysis — alternative to ASTGCRN for DiD robustness

Purpose: test whether"high PageRank ICUs -> greater post-crisis pathway heterogeneity"holds across forecasting model choices.

Method:
  1. Fit ARIMA(1,1,1) on each patient's pre-crisis entropy series
  2. Forecast post-crisis entropy (hours 0-23)
  3. residual MAE = |actual - forecast|
  4. DiD with log1p(residual_MAE_post) as outcome
  5. Compare with ASTGCRN reference（Reference spec: β=0.0224, p=0.0009）

Data:
  - patient hourly event counts
  - survival panel with SOFA, Charlson, PageRank, outcomes
"""

import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.tools import add_constant
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
import time

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("ARIMA sensitivity analysis — alternative to ASTGCRN for DiD robustness")
print("=" * 70)

# --- Entropy time series ---
counts = pd.read_csv('/tmp/patient_hourly_counts_16items.csv')

def shannon_entropy(row):
    total = row['char_cnt'] + row['inp_cnt'] + row['lab_cnt'] + row['proc_cnt']
    if total == 0:
        return 0.0
    p = np.array([row['char_cnt'], row['inp_cnt'], row['lab_cnt'], row['proc_cnt']]) / total
    p = p[p > 0]
    return -np.sum(p * np.log(p))

counts['entropy'] = counts.apply(shannon_entropy, axis=1)
print(f"Entropy computed: {counts.shape}")

# --- Panel: SOFA, Charlson, PageRank, outcomes ---
panel = pd.read_csv('processed/survival_analysis_panel.csv')
print(f"Panel: {panel.shape[0]} patients, {panel['icu'].nunique()} ICUs")

# ═══════════════════════════════════════════════════════════════════════
# 2. Per-patient ARIMA residual MAE
# ═══════════════════════════════════════════════════════════════════════
print("\n=== Step 2: ARIMA(1,1,1) fit + forecast ===")
print("    Pre:  hours -24 ~ -1 (train)")
print("    Post: hours 0 ~ 23 (forecast)")

# Wide-format time series
pre_ts  = counts[(counts['hour_offset'] >= -24) & (counts['hour_offset'] <= -1)].copy()
post_ts = counts[(counts['hour_offset'] >= 0)    & (counts['hour_offset'] <= 23)].copy()

pre_ts  = pre_ts.sort_values(['subject_id', 'hour_offset'])
post_ts = post_ts.sort_values(['subject_id', 'hour_offset'])

# Fill missing hours with 0
all_pre_hours  = pd.MultiIndex.from_product(
    [pre_ts['subject_id'].unique(), range(-24, 0)], names=['subject_id', 'hour_offset']
)
all_post_hours = pd.MultiIndex.from_product(
    [post_ts['subject_id'].unique(), range(0, 24)], names=['subject_id', 'hour_offset']
)

pre_wide  = pre_ts.set_index(['subject_id', 'hour_offset'])['entropy'].reindex(all_pre_hours).fillna(0).unstack('hour_offset')
post_wide = post_ts.set_index(['subject_id', 'hour_offset'])['entropy'].reindex(all_post_hours).fillna(0).unstack('hour_offset')

# Keep patients with both pre and post data
common_ids = pre_wide.index.intersection(post_wide.index)
common_ids = common_ids.intersection(panel['subject_id'])
pre_wide  = pre_wide.loc[common_ids]
post_wide = post_wide.loc[common_ids]
print(f"Common patients: {len(common_ids)}")

# ARIMA(1,1,1) fit
failed = 0
arima_residual_post = []

start = time.time()
for i, (sid, row_pre) in enumerate(pre_wide.iterrows()):
    try:
        series = row_pre.values.astype(float)
        # ARIMA(1,1,1): d=1 for non-stationary series
        model = ARIMA(series, order=(1, 1, 1))
        fit   = model.fit()
        # Forecast 24 post-crisis hours
        fc = fit.forecast(steps=24)
        actual_post = post_wide.loc[sid].values.astype(float)
        residual    = np.abs(actual_post - fc)
        mae_pre  = np.mean(residual[:12])   # hour 0-11: post-crisis early
        mae_post = np.mean(residual[12:])    # hour 12-23: post-crisis late
        mae_all  = np.mean(residual)         # full window
    except Exception:
        failed += 1
        mae_pre = mae_post = mae_all = np.nan

    arima_residual_post.append({
        'subject_id': sid,
        'arima_mae_pre':  mae_pre,
        'arima_mae_post': mae_post,
        'arima_mae_all':  mae_all,
    })

    if (i + 1) % 500 == 0:
        elapsed = time.time() - start
        print(f"  Progress: {i+1}/{len(pre_wide)} ({elapsed:.1f}s, failed={failed})")

arima_df = pd.DataFrame(arima_residual_post)
print(f"\nARIMA fit done: {len(arima_df)}, failed: {failed}")

# ═══════════════════════════════════════════════════════════════════════
# 3. Build ARIMA DiD panel
# ═══════════════════════════════════════════════════════════════════════
print("\n=== Step 3: Build ARIMA DiD panel ===")

arima_panel = panel.merge(arima_df, on='subject_id', how='inner')
arima_panel = arima_panel.dropna(subset=['arima_mae_post', 'delta_H', 'sofa', 'charlson_comorbidity_index'])

print(f"ARIMA Panel: {len(arima_panel)} patients, 28-day deaths {int(arima_panel['event'].sum())}")

# Outcome: log1p(post-crisis residual MAE)
arima_panel['log_arima_mae_post'] = np.log1p(arima_panel['arima_mae_post'])

# DiD covariates
arima_panel['log_y_pre'] = np.log1p(arima_panel['H_pre'])

print("\nARIMA residual MAE summary:")
print(arima_panel[['arima_mae_post', 'log_arima_mae_post', 'H_pre', 'arima_mae_pre']].describe().round(4).to_string())

# ═══════════════════════════════════════════════════════════════════════
# 4. DiD (OLS + WLS) vs ASTGCRN reference
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("=== Model A: log(ARIMA MAE_post) ~ PageRank_z + log_y_pre + Charlson_z + SOFA_z ===")
print("    ASTGCRN reference: β(PageRank_z)=+0.0224, p=0.0009")
print("=" * 70)

from statsmodels.regression.linear_model import OLS

covars = ['PageRank_z', 'log_y_pre', 'Charlson_z', 'SOFA_z']

# ── OLS ──────────────────────────────────────────────────────────────────
X_ols = add_constant(arima_panel[covars])
y_ols = arima_panel['log_arima_mae_post']
mod_ols = OLS(y_ols, X_ols).fit(
    cov_type='cluster',
    cov_kwds={'groups': arima_panel['icu']}
)
print(f"\n[OLS, clustered SE by ICUs]  N={len(y_ols)}, R²={mod_ols.rsquared:.4f}")
print(f"  {'Variable':20s}  {'β':>8s}  {'SE':>8s}  {'t':>8s}  {'p':>8s}  sig")
print(f"  {'-'*65}")
for v in X_ols.columns:
    sig = '***' if mod_ols.pvalues[v] < 0.001 else '**' if mod_ols.pvalues[v] < 0.01 else '*' if mod_ols.pvalues[v] < 0.05 else ''
    print(f"  {v:20s}  {mod_ols.params[v]:+8.4f}  {mod_ols.bse[v]:8.4f}  {mod_ols.tvalues[v]:8.3f}  {mod_ols.pvalues[v]:8.4f} {sig}")

# WLS (weights = mean H_pre)────────────────────────────────────
wls_weights = arima_panel['H_pre']
X_wls = add_constant(arima_panel[covars])
y_wls = arima_panel['log_arima_mae_post']
mod_wls = OLS(y_wls, X_wls).fit(
    cov_type='cluster',
    cov_kwds={'groups': arima_panel['icu']},
    weights=wls_weights
)
print(f"\n[WLS, weight=H_pre, clustered SE]  N={len(y_wls)}, R²={mod_wls.rsquared:.4f}")
print(f"  {'Variable':20s}  {'β':>8s}  {'SE':>8s}  {'t':>8s}  {'p':>8s}  sig")
print(f"  {'-'*65}")
for v in X_wls.columns:
    sig = '***' if mod_wls.pvalues[v] < 0.001 else '**' if mod_wls.pvalues[v] < 0.01 else '*' if mod_wls.pvalues[v] < 0.05 else ''
    print(f"  {v:20s}  {mod_wls.params[v]:+8.4f}  {mod_wls.bse[v]:8.4f}  {mod_wls.tvalues[v]:8.3f}  {mod_wls.pvalues[v]:8.4f} {sig}")

# ═══════════════════════════════════════════════════════════════════════
# 5. With delta_H x PageRank interaction
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("=== Model B: add delta_H x PageRank interaction ===")
print("    Survival analysis reference: ΔH_z × PageRank_z interaction Cox HR=0.955, p=0.010")
print("=" * 70)

covars_int = ['PageRank_z', 'log_y_pre', 'Charlson_z', 'SOFA_z', 'delta_H_x_PR']

X2 = add_constant(arima_panel[covars_int])
y2 = arima_panel['log_arima_mae_post']
mod2 = OLS(y2, X2).fit(
    cov_type='cluster',
    cov_kwds={'groups': arima_panel['icu']}
)
print(f"\n[OLS + interaction, clustered SE]  N={len(y2)}, R²={mod2.rsquared:.4f}")
print(f"  {'Variable':20s}  {'β':>8s}  {'SE':>8s}  {'t':>8s}  {'p':>8s}  sig")
print(f"  {'-'*65}")
for v in X2.columns:
    sig = '***' if mod2.pvalues[v] < 0.001 else '**' if mod2.pvalues[v] < 0.01 else '*' if mod2.pvalues[v] < 0.05 else ''
    print(f"  {v:20s}  {mod2.params[v]:+8.4f}  {mod2.bse[v]:8.4f}  {mod2.tvalues[v]:8.3f}  {mod2.pvalues[v]:8.4f} {sig}")

# ═══════════════════════════════════════════════════════════════════════
# 6. Cox PH: ARIMA MAE vs 28-day mortality
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("=== Model C: Cox PH — ARIMA MAE vs 28-day death ===")
print("    ASTGCRN reference: PageRank_z HR > 1")
print("=" * 70)

cox_covars = ['PageRank_z', 'log_y_pre', 'Charlson_z', 'SOFA_z']
cox_df = arima_panel[['duration', 'event'] + cox_covars].dropna()
X_cox = cox_df[cox_covars].values
time_cox = cox_df['duration'].values
event_cox = cox_df['event'].values.astype(int)
icu_codes = pd.Categorical(cox_df.index).codes if hasattr(cox_df.index, 'codes') else pd.factorize(cox_df.index)[0]

# Reindex to match
icu_codes = pd.Categorical(arima_panel.loc[cox_df.index, 'icu']).codes

mod_cox = PHReg(time_cox, X_cox, event_cox)
res_cox = mod_cox.fit(groups=icu_codes)

print(f"\n[Cox PH, clustered SE]  N={len(cox_df)}, events={int(event_cox.sum())}")
print(f"  {'Variable':20s}  {'HR':>8s}  {'SE':>8s}  {'z':>8s}  {'p':>8s}  sig")
print(f"  {'-'*65}")
for i, v in enumerate(cox_covars):
    hr  = np.exp(res_cox.params[i])
    se  = res_cox.bse[i]
    z   = res_cox.params[i] / se
    p   = res_cox.pvalues[i]
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
    print(f"  {v:20s}  {hr:8.4f}  {se:8.4f}  {z:8.3f}  {p:8.4f} {sig}")

# ═══════════════════════════════════════════════════════════════════════
# 7. ARIMA vs ASTGCRN summary
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("=== ARIMA vs ASTGCRN — summary ===")
print("=" * 70)

print("""
ASTGCRN reference spec:
  log_mae_post = 0.0224×PageRank_z + 0.1486×log_y_pre - 0.0091×Charlson_z + 0.0488×SOFA_z
  PageRank_z: β=+0.0224, SE=0.0067, p=0.0009***

ARIMA sensitivity results:
""")

pr_idx = covars.index('PageRank_z')
print(f"  OLS  PageRank_z: β={mod_ols.params['PageRank_z']:+.4f}, SE={mod_ols.bse['PageRank_z']:.4f}, p={mod_ols.pvalues['PageRank_z']:.4f}")
if 'PageRank_z' in X_wls.columns:
    print(f"  WLS  PageRank_z: β={mod_wls.params['PageRank_z']:+.4f}, SE={mod_wls.bse['PageRank_z']:.4f}, p={mod_wls.pvalues['PageRank_z']:.4f}")
print(f"  Cox  PageRank_z: HR={np.exp(res_cox.params[0]):.4f}, p={res_cox.pvalues[0]:.4f}")


print("\nMean ARIMA residual MAE by ICU:")
icu_stats = arima_panel.groupby('icu').agg(
    N=('subject_id', 'count'),
    mean_mae_post=('arima_mae_post', 'mean'),
    pagerank=('pagerank', 'first')
).sort_values('pagerank', ascending=False)
print(icu_stats[['N', 'mean_mae_post', 'pagerank']].round(4).to_string())

# Save ARIMA panel
arima_panel.to_csv(
    'processed/arima_sensitivity_panel.csv',
    index=False
)
print("\nSaved: arima_sensitivity_panel.csv")
print("=" * 70)
