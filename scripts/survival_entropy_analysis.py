#!/usr/bin/env python3
"""
Survival analysis: delta_H on length of stay (log OLS) and 28-day mortality (Cox).

Purpose:
  Test post-crisis entropy change on LOS and mortality, controlling SOFA + Charlson.

Data sources:
  - hourly counts -> Shannon entropy -> delta_H
  - per_patient_residual_mae_pre_post_with_scores.csv → SOFA, Charlson, PageRank
  - MIMIC admissions: LOS, 28-day death

Outputs:
  - log OLS for LOS (with PageRank)
  - Cox PH (with PageRank and subgroup analysis)
"""

import pandas as pd
import numpy as np
import subprocess
import io
import statsmodels.api as sm

# ═══════════════════════════════════════════════════════════════════════════
# 1. Per-patient entropy change delta_H
# ═══════════════════════════════════════════════════════════════════════════
print("=== Step 1: Compute delta_H per patient ===")

counts = pd.read_csv('/tmp/patient_hourly_counts_16items.csv')
# counts: subject_id, hour_offset, char_cnt, inp_cnt, lab_cnt, proc_cnt, merged_careunit

def shannon_entropy(row):
    total = row['char_cnt'] + row['inp_cnt'] + row['lab_cnt'] + row['proc_cnt']
    if total == 0:
        return 0.0
    p = np.array([row['char_cnt'], row['inp_cnt'], row['lab_cnt'], row['proc_cnt']]) / total
    p = p[p > 0]
    return -np.sum(p * np.log(p))

counts['entropy'] = counts.apply(shannon_entropy, axis=1)

# Pre: hour_offset in [-12, -1]
# Post: hour_offset in [0, 11]
pre  = counts[(counts['hour_offset'] >= -12) & (counts['hour_offset'] <= -1)]
post = counts[(counts['hour_offset'] >= 0)    & (counts['hour_offset'] <= 11)]

H_pre  = pre.groupby('subject_id')['entropy'].mean().rename('H_pre')
H_post = post.groupby('subject_id')['entropy'].mean().rename('H_post')

entropy_df = pd.concat([H_pre, H_post], axis=1).reset_index()
entropy_df['delta_H'] = entropy_df['H_post'] - entropy_df['H_pre']

print(f"Entropy computed: {len(entropy_df)} patients")
print(entropy_df[['H_pre', 'H_post', 'delta_H']].describe().round(4).to_string())

# ═══════════════════════════════════════════════════════════════════════════
# 2. Load SOFA, Charlson, PageRank
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== Step 2: Load SOFA, Charlson, PageRank ===")

scores = pd.read_csv(
    'processed/'
    'per_patient_residual_mae_pre_post_with_scores.csv'
)

panel = scores[['subject_id', 'icu', 'pagerank',
               'charlson_comorbidity_index', 'sofa']].copy()

panel = panel.merge(
    entropy_df[['subject_id', 'H_pre', 'H_post', 'delta_H']],
    on='subject_id', how='left'
)
print(f"After merging entropy: {len(panel)}, ΔH missing: {panel['delta_H'].isna().sum()}")

# ═══════════════════════════════════════════════════════════════════════════


print("\n=== Step 3: Extract MIMIC outcomes ===")

# Build IN clause
sid_list = ','.join(str(int(s)) for s in panel['subject_id'])
print(f"subject_id count: {len(panel['subject_id'].unique())}")

q_outcome = f"""
SELECT
    a.subject_id,
    MAX(a.hadm_id) AS hadm_id,
    MAX(a.admittime) AS admittime,
    MAX(a.dischtime) AS dischtime,
    EXTRACT(EPOCH FROM (MAX(a.dischtime) - MAX(a.admittime))) / 86400.0 AS los_days,
    MAX(p.dod) AS dod,
    CASE WHEN MAX(p.dod) IS NOT NULL
              AND MAX(p.dod) <= MAX(a.admittime) + INTERVAL '28 days'
         THEN 1 ELSE 0
    END AS death_28d,
    EXTRACT(EPOCH FROM (
        COALESCE(MAX(p.dod)::timestamp, CURRENT_TIMESTAMP) - MAX(a.admittime)
    )) / 86400.0 AS survival_days
FROM admissions a
JOIN patients p ON p.subject_id = a.subject_id
WHERE a.subject_id IN ({sid_list})
GROUP BY a.subject_id
ORDER BY a.subject_id
"""

result = subprocess.run(
    ['psql', '-d', 'MIMIC', '--csv', '-c', q_outcome],
    capture_output=True, text=True, timeout=300
)
outcome_df = pd.read_csv(io.StringIO(result.stdout))
print(f"Outcomes loaded: {len(outcome_df)} rows")

# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
panel = panel.merge(
    outcome_df[['subject_id', 'hadm_id', 'death_28d', 'survival_days', 'los_days']],
    on='subject_id', how='left'
)


panel['event']    = panel['death_28d'].fillna(0).astype(int)
panel['duration'] = panel['survival_days'].clip(lower=0).clip(upper=28.0)
panel['log_los']  = np.log1p(panel['los_days'].clip(lower=0))


panel['delta_H_z']   = (panel['delta_H'] - panel['delta_H'].mean()) / panel['delta_H'].std(ddof=1)
panel['Charlson_z']  = (panel['charlson_comorbidity_index'] - panel['charlson_comorbidity_index'].mean()) \
                       / panel['charlson_comorbidity_index'].std(ddof=1)
panel['SOFA_z']      = (panel['sofa'] - panel['sofa'].mean()) / panel['sofa'].std(ddof=1)
panel['PageRank_z']  = (panel['pagerank'] - panel['pagerank'].mean()) / panel['pagerank'].std(ddof=1)
# Interaction term
panel['delta_H_x_PR'] = panel['delta_H_z'] * panel['PageRank_z']

panel_clean = panel.dropna(subset=['delta_H', 'sofa', 'charlson_comorbidity_index', 'survival_days', 'log_los', 'delta_H_x_PR'])

print(f"\nFinal analytic sample: {len(panel_clean)}")
print(f"  28-day death events: {panel_clean['event'].sum()}")
print(f"  ΔH:  mean={panel_clean['delta_H'].mean():.4f}, std={panel_clean['delta_H'].std():.4f}")
print(f"  SOFA: mean={panel_clean['sofa'].mean():.2f}, Charlson: mean={panel_clean['charlson_comorbidity_index'].mean():.2f}")

# Save analysis panel
panel_clean.to_csv(
    'processed/survival_analysis_panel.csv',
    index=False
)
print("Panel saved: survival_analysis_panel.csv")

# ═══════════════════════════════════════════════════════════════════════════
# 5. Length of stay: log OLS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("=== Model A: log(LOS) ~ ΔH_z + SOFA_z + Charlson_z (+ PageRank_z) ===")
print("    SE: clustered by ICUs")
print("="*70)

for label, covars in [
    ("Main model",                                        ['delta_H_z', 'SOFA_z', 'Charlson_z']),
    ("+ PageRank",                                    ['delta_H_z', 'SOFA_z', 'Charlson_z', 'PageRank_z']),
    ("+ delta_H x PageRank interaction",                          ['delta_H_z', 'SOFA_z', 'Charlson_z', 'PageRank_z', 'delta_H_x_PR']),
]:
    X = sm.add_constant(panel_clean[covars])
    y = panel_clean['log_los']
    mod = sm.OLS(y, X).fit(
        cov_type='cluster',
        cov_kwds={'groups': panel_clean['icu']}
    )
    print(f"\n{label}  (N={len(y)}, R²={mod.rsquared:.4f})")
    for v in X.columns:
        sig = '***' if mod.pvalues[v] < 0.001 else '**' if mod.pvalues[v] < 0.01 else '*' if mod.pvalues[v] < 0.05 else ''
        print(f"  {v:20s}: β={mod.params[v]:+.4f}  SE={mod.bse[v]:.4f}  p={mod.pvalues[v]:.4f} {sig}")

# ═══════════════════════════════════════════════════════════════════════════
# 6. 28-day mortality: Cox PH (PHReg) + clustered SE
# PHReg.fit(groups=) for clustered SE
# ═══════════════════════════════════════════════════════════════════════════
from statsmodels.duration.hazard_regression import PHReg

print("\n" + "="*70)
print("=== Model B: 28-day deaths — Cox PH (clustered SE by ICUs) ===")
print("    Effect: HR = exp(beta)")
print("="*70)

for label, covars in [
    ("Main model",                                        ['delta_H_z', 'SOFA_z', 'Charlson_z']),
    ("+ PageRank",                                    ['delta_H_z', 'SOFA_z', 'Charlson_z', 'PageRank_z']),
    ("+ delta_H x PageRank interaction",                          ['delta_H_z', 'SOFA_z', 'Charlson_z', 'PageRank_z', 'delta_H_x_PR']),
]:
    cox_df = panel_clean[['duration', 'event'] + covars + ['icu']].dropna()
    # PHReg: time, exog, status
    X_cox = cox_df[covars].values
    time_cox = cox_df['duration'].values
    event_cox = cox_df['event'].values.astype(int)
    # Create ICUs group codes for clustering
    icu_codes = pd.Categorical(cox_df['icu']).codes

    mod_cox = PHReg(time_cox, X_cox, event_cox)
    # groups= → robust SE clustered by ICUs
    res_cox = mod_cox.fit(groups=icu_codes)

    n_events = int(event_cox.sum())
    print(f"\n{label}  (N={len(cox_df)}, events={n_events})")
    print(f"  {'Variable':20s}  {'HR':>8s}  {'SE':>8s}  {'z':>8s}  {'p':>8s}  {'sig':>4s}")
    print(f"  {'-'*65}")
    for i, v in enumerate(covars):
        hr  = np.exp(res_cox.params[i])
        se  = res_cox.bse[i]
        z   = res_cox.params[i] / se
        p   = res_cox.pvalues[i]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {v:20s}  {hr:8.4f}  {se:8.4f}  {z:8.3f}  {p:8.4f} {sig}")

# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("=== Model C: Subgroup Cox PH by ICU ===")
print("    Covariates: delta_H_z + SOFA_z + Charlson_z | SE: cluster by ICU")
print("    Effect: HR = exp(beta)")
print("="*70)

subgroup_rows = []
covars_sub = ['delta_H_z', 'SOFA_z', 'Charlson_z']

for icu_name, grp in panel_clean.groupby('icu'):
    n   = len(grp)
    ev  = int(grp['event'].sum())
    if ev < 3:
        print(f"\n  {icu_name}: N={n}, events={ev} — skipped (events < 3)")
        continue

    sub_df = grp[['duration', 'event'] + covars_sub].dropna()
    X_sub  = sub_df[covars_sub].values
    time_sub = sub_df['duration'].values
    event_sub = sub_df['event'].values.astype(int)
    # Within-subgroup clustering: use individual rows (1 per group = no extra clustering)
    # But to keep consistent API, we pass groups=None (default) per ICUs stratum
    try:
        mod_sub = PHReg(time_sub, X_sub, event_sub)
        res_sub = mod_sub.fit()  # no cluster needed within single ICUs

        delta_idx = covars_sub.index('delta_H_z')
        hr_delta  = np.exp(res_sub.params[delta_idx])
        se_delta  = res_sub.bse[delta_idx]
        z_delta   = res_sub.params[delta_idx] / se_delta
        p_delta   = res_sub.pvalues[delta_idx]

        sofa_idx  = covars_sub.index('SOFA_z')
        char_idx  = covars_sub.index('Charlson_z')

        subgroup_rows.append({
            'ICU': icu_name,
            'N': n,
            'events': ev,
            'HR_delta_H': round(hr_delta, 4),
            'SE_delta_H': round(se_delta, 4),
            'p_delta_H': round(p_delta, 4),
            'HR_SOFA': round(np.exp(res_sub.params[sofa_idx]), 4),
            'p_SOFA': round(res_sub.pvalues[sofa_idx], 4),
            'HR_Charlson': round(np.exp(res_sub.params[char_idx]), 4),
            'p_Charlson': round(res_sub.pvalues[char_idx], 4),
        })
        sig = '***' if p_delta < 0.001 else '**' if p_delta < 0.01 else '*' if p_delta < 0.05 else ''
        print(f"\n  {icu_name}  (N={n}, events={ev})")
        print(f"    ΔH_z: HR={hr_delta:.4f}  SE={se_delta:.4f}  p={p_delta:.4f} {sig}")
        print(f"    SOFA_z: HR={np.exp(res_sub.params[sofa_idx]):.4f}  p={res_sub.pvalues[sofa_idx]:.4f}")
        print(f"    Charlson_z: HR={np.exp(res_sub.params[char_idx]):.4f}  p={res_sub.pvalues[char_idx]:.4f}")
    except Exception as e:
        print(f"\n  {icu_name}: fit failed — {e}")

if subgroup_rows:
    sub_out = pd.DataFrame(subgroup_rows)
    print("\n\nSubgroup summary:")
    print(sub_out.to_string(index=False))
    sub_out.to_csv(
        'processed/survival_subgroup_results.csv',
        index=False
    )
    print("\nSaved: survival_subgroup_results.csv")
