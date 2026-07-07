#!/usr/bin/env python3
"""
Build ASTGCRN tensor for NHS e-RS: (N_ccg, T_weeks, N_specialty).

Each CCG is a spatio-temporal sample; nodes = specialties; feature = weekly ASI rate.
Missing/inactive cells are zero-filled with mask=0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "analysis" / "nhs_ers" / "astgcrn"


def main() -> int:
    p = argparse.ArgumentParser(description="Build NHS e-RS ASTGCRN tensor")
    p.add_argument("--panel", type=Path, default=ROOT / "analysis" / "nhs_ers" / "panel_ccg_specialty_week.csv")
    p.add_argument("--pagerank", type=Path, default=ROOT / "analysis" / "nhs_ers" / "specialty_pagerank.csv")
    p.add_argument("--lockdown-week", default="2020-03-23")
    p.add_argument("--min-mean-referrals", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    panel = pd.read_csv(args.panel, parse_dates=["week_start"])
    pr = pd.read_csv(args.pagerank)
    specialties = pr["Specialty"].tolist()
    spec_to_i = {s: i for i, s in enumerate(specialties)}
    n_spec = len(specialties)

    weeks = sorted(panel["week_start"].unique())
    week_to_i = {pd.Timestamp(w): i for i, w in enumerate(weeks)}
    n_weeks = len(weeks)
    lockdown = pd.Timestamp(args.lockdown_week)
    pre_weeks = [w for w in weeks if pd.Timestamp(w) < lockdown]

    entity_mean = panel.groupby("entity_id", observed=True)["referrals"].mean()
    active_entities = entity_mean[entity_mean >= args.min_mean_referrals].index
    panel = panel[panel["entity_id"].isin(active_entities)].copy()

    ccgs = sorted(panel["CCG_Code"].unique())
    ccg_to_i = {c: i for i, c in enumerate(ccgs)}
    n_ccg = len(ccgs)

    tensor = np.zeros((n_ccg, n_weeks, n_spec), dtype=np.float32)
    mask = np.zeros((n_ccg, n_weeks, n_spec), dtype=np.int8)
    referrals_vol = np.zeros((n_ccg, n_weeks, n_spec), dtype=np.float32)

    for row in panel.itertuples(index=False):
        ci = ccg_to_i.get(row.CCG_Code)
        wi = week_to_i.get(pd.Timestamp(row.week_start))
        si = spec_to_i.get(row.Specialty)
        if ci is None or wi is None or si is None:
            continue
        if row.referrals <= 0:
            continue
        rate = float(row.asis / row.referrals) if pd.notna(row.asi_rate) else 0.0
        tensor[ci, wi, si] = rate
        referrals_vol[ci, wi, si] = float(row.referrals)
        mask[ci, wi, si] = 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "ers_tensor.npy", tensor)
    np.save(args.out_dir / "ers_mask.npy", mask)
    np.save(args.out_dir / "ers_referrals.npy", referrals_vol)

    pd.DataFrame({"ccg_code": ccgs, "ccg_idx": range(n_ccg)}).to_csv(
        args.out_dir / "ccg_index.csv", index=False, encoding="utf-8-sig"
    )
    with open(args.out_dir / "specialty_index.json", "w", encoding="utf-8") as f:
        json.dump(spec_to_i, f, ensure_ascii=False, indent=2)

    meta = {
        "weeks": [str(pd.Timestamp(w).date()) for w in weeks],
        "pre_weeks": [str(pd.Timestamp(w).date()) for w in pre_weeks],
        "lockdown_week": str(lockdown.date()),
        "n_ccg": n_ccg,
        "n_specialty": n_spec,
        "n_weeks": n_weeks,
        "n_pre_weeks": len(pre_weeks),
        "feature": "asi_rate",
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"wrote: {args.out_dir / 'ers_tensor.npy'}  shape=({n_ccg}, {n_weeks}, {n_spec})")
    print(f"active cells: {int(mask.sum()):,} / {mask.size:,} ({100*mask.mean():.1f}%)")
    print(f"pre weeks: {len(pre_weeks)}, post weeks: {n_weeks - len(pre_weeks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
