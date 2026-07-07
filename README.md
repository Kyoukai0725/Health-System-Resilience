# BC²-TFM: Network Centrality and Crisis Response Analysis

Research code for **PageRank + ASTGCRN + TWFE DiD** analyses of healthcare system resilience under crisis shocks.

Two parallel pipelines:

1. **Hospital pharmacy (entropy)** — department-level drug dispensing entropy, ASTGCRN forecast residuals, TWFE DiD moderated by partial-correlation PageRank.
2. **MIMIC-IV Code Blue** — hourly clinical event entropy, global ASTGCRN pre-training, patient-level DiD and survival models.
3. **NHS e-Referral Service (external validation)** — CCG × specialty ASI rate, ASTGCRN residuals, priority-mix adaptation analysis (March 2020 UK lockdown).

This repository contains **analysis code only**. Raw data, trained checkpoints, figures, and generated tables are not included.

## Repository layout

```
scripts/
  entropy/              # Build ENTROPY_DAILY npz and residual panels
  nhs_ers/              # NHS e-RS pipeline (ASTGCRN + DiD + adaptation)
  analysis/             # TWFE DiD merge/regression utilities
  sensitivity_arima.py  # ARIMA robustness (MIMIC)
  survival_entropy_analysis.py
  entropy_collapse_recovery_validation.py
ASTGCRN-master/
  models/               # ASTGCRN model
  lib/                  # Data loading, windows, normalization
  config/               # Model configs (ENTROPY_DAILY, MIMIC, NHS_ERS)
  train_hourly_per_patient.py
  compute_residuals*.py
  run_did_*.py
processed/              # Place user data here (gitignored)
analysis/               # Place outputs here (gitignored)
```

## Requirements

- Python 3.9+
- See `requirements.txt`; install PyTorch separately for your platform.

```bash
pip install -r requirements.txt
pip install torch linearmodels statsmodels networkx lifelines
```

## Hospital pharmacy pipeline (overview)

```bash
# 1. Build daily entropy tensor (requires processed/usage_long.csv.gz)
python3 scripts/entropy/build_entropy_daily_npz.py

# 2. Train ASTGCRN (see ASTGCRN-master/Run.py or project workflow)
# 3. Build pre/post residual panels
python3 scripts/entropy/build_entropy_residual_panels.py

# 4. TWFE DiD (requires node PageRank metrics CSV)
python3 scripts/analysis/merge_panels_and_run_did_fe.py
```

### Hospital data schema

`processed/usage_long.csv.gz` uses Chinese column names from the source export:

| Column | Meaning |
|--------|---------|
| 科室 | department code |
| 日期 | date |
| 材料编号 | drug/material id |
| 用量 | quantity |

## MIMIC-IV Code Blue pipeline (overview)

```bash
cd ASTGCRN-master
python3 train_hourly_per_patient.py
python3 compute_residuals_pre_post.py
python3 run_did_patient_level.py

cd ..
python3 scripts/survival_entropy_analysis.py
python3 scripts/sensitivity_arima.py
```

Requires local MIMIC-IV PostgreSQL access and pre-built hourly count tensors under `ASTGCRN-master/data/MIMIC_CODEBLUE/`.

## NHS e-Referral pipeline (overview)

Place NHS open-data CSVs under `NHS e-referral/` (not shipped). Then:

```bash
python3 scripts/nhs_ers/run_all.py
```

Outputs go to `analysis/nhs_ers/` (gitignored by default).

## What is excluded from this release

- Figure/table generation scripts (`figures/`, `generate_intercept_rx_table.py`, `hospital_intercept_analysis.py`)
- Raw data and large artifacts (`processed/`, `analysis/` outputs, checkpoints)
- Chinese-language manuscript drafts and archived forks

## Citation

If you use this code, please cite the associated BC²-TFM research manuscript (TBD).

## License

Research use only. MIMIC-IV and NHS e-RS data are subject to their respective data-use agreements.
