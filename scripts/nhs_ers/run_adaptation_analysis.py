#!/usr/bin/env python3
"""
Adaptation mechanism analyses (NHS review.txt):

1. Specialty Entropy panel DiD — service portfolio diversification (CCG-week)
2. Priority Mix shift — high PageRank specialties re-prioritize demand?
3. Adaptation Magnitude → Recovery — PageRank → adaptation → faster recovery
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from statsmodels.regression.linear_model import WLS

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "analysis" / "nhs_ers"


def _zscore(s: pd.Series) -> pd.Series:
    sd = float(s.std(ddof=0))
    if sd == 0:
        return s * 0.0
    return (s - s.mean()) / sd


def run_specialty_entropy_panel_did(
    entropy_panel: pd.DataFrame,
    ccg_adapt: pd.DataFrame,
    lockdown: pd.Timestamp,
) -> object:
    df = entropy_panel.merge(
        ccg_adapt[["CCG_Code", "weighted_pagerank"]],
        on="CCG_Code",
        how="inner",
    )
    df["Post"] = (pd.to_datetime(df["week_start"]) >= lockdown).astype(int)
    df["WeightedPR_z"] = _zscore(df["weighted_pagerank"].astype(float))
    df["Post_Mod"] = df["Post"] * df["WeightedPR_z"]
    df["log_referrals"] = np.log1p(df["total_referrals"].astype(float))

    panel = df.set_index(["CCG_Code", "week_start"]).sort_index()
    weights = panel["total_referrals"].clip(lower=1e-6)
    mod = PanelOLS(
        panel["specialty_entropy"],
        panel[["Post_Mod", "log_referrals"]],
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        weights=weights,
    )
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_priority_wls(entity_adapt: pd.DataFrame) -> dict[str, object]:
    df = entity_adapt.dropna(subset=["pagerank_w"]).copy()
    df["PageRank_z"] = _zscore(df["pagerank_w"].astype(float))
    df["log_mean_referrals"] = np.log1p(df["baseline_total"].astype(float))
    w = df["baseline_total"].clip(lower=1e-6)
    models: dict[str, object] = {}

    for outcome in [
        "delta_urgent_share",
        "delta_tww_share",
        "delta_routine_share",
        "delta_priority_entropy",
        "priority_mix_adaptation",
        "adaptation_magnitude",
    ]:
        sub = df.dropna(subset=[outcome])
        if len(sub) < 30:
            continue
        X = sm.add_constant(sub[["PageRank_z", "log_mean_referrals"]])
        y = sub[outcome]
        ww = w.loc[sub.index]
        models[outcome] = WLS(y, X, weights=ww).fit(
            cov_type="cluster", cov_kwds={"groups": sub["CCG_Code"]}
        )
    return models


def run_mechanism_recovery(
    entity_adapt: pd.DataFrame,
    recovery: pd.DataFrame,
) -> dict[str, object]:
    df = entity_adapt.merge(
        recovery[["entity_id", "recovery_time_weeks", "baseline_asi_rate", "mean_referrals"]],
        on="entity_id",
        how="inner",
    )
    df = df.dropna(subset=["recovery_time_weeks", "adaptation_magnitude", "pagerank_w"])
    df["PageRank_z"] = _zscore(df["pagerank_w"].astype(float))
    df["log_mean_referrals"] = np.log1p(df["mean_referrals"].astype(float))
    df["Adapt_z"] = _zscore(df["adaptation_magnitude"].astype(float))
    w = df["mean_referrals"].clip(lower=1e-6)
    models: dict[str, object] = {}

    # Adaptation → Recovery
    X1 = sm.add_constant(df[["Adapt_z", "log_mean_referrals"]])
    models["recovery ~ Adapt_z"] = WLS(
        df["recovery_time_weeks"], X1, weights=w
    ).fit(cov_type="cluster", cov_kwds={"groups": df["CCG_Code"]})

    # PageRank → Recovery (baseline)
    X2 = sm.add_constant(df[["PageRank_z", "log_mean_referrals"]])
    models["recovery ~ PageRank_z"] = WLS(
        df["recovery_time_weeks"], X2, weights=w
    ).fit(cov_type="cluster", cov_kwds={"groups": df["CCG_Code"]})

    # PageRank + Adaptation → Recovery
    X3 = sm.add_constant(df[["PageRank_z", "Adapt_z", "log_mean_referrals"]])
    models["recovery ~ PageRank_z + Adapt_z"] = WLS(
        df["recovery_time_weeks"], X3, weights=w
    ).fit(cov_type="cluster", cov_kwds={"groups": df["CCG_Code"]})

    # PageRank → Adaptation
    X4 = sm.add_constant(df[["PageRank_z", "log_mean_referrals"]])
    models["adaptation ~ PageRank_z"] = WLS(
        df["adaptation_magnitude"], X4, weights=w
    ).fit(cov_type="cluster", cov_kwds={"groups": df["CCG_Code"]})

    return models


def run_ccg_entropy_cross_section(ccg_adapt: pd.DataFrame) -> dict[str, object]:
    df = ccg_adapt.dropna(subset=["weighted_pagerank"]).copy()
    df["WeightedPR_z"] = _zscore(df["weighted_pagerank"].astype(float))
    df["log_referrals"] = np.log1p(df["baseline_total_referrals"].astype(float))
    w = df["baseline_total_referrals"].clip(lower=1e-6)
    models: dict[str, object] = {}
    for outcome in ["delta_specialty_entropy", "abs_delta_specialty_entropy"]:
        X = sm.add_constant(df[["WeightedPR_z", "log_referrals"]])
        models[outcome] = WLS(df[outcome], X, weights=w).fit(cov_type="HC1")
    return models


def format_wls(name: str, m) -> list[str]:
    lines = [f"\n--- {name} ---", f"N={int(m.nobs)}, R²={m.rsquared:.4f}"]
    for col in m.params.index:
        lines.append(
            f"  {col:22s}  β={m.params[col]:+.4f}  SE={m.bse[col]:.4f}  p={m.pvalues[col]:.4g}"
        )
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description="Run adaptation mechanism analyses")
    p.add_argument("--entropy-panel", type=Path, default=OUT_DIR / "panel_ccg_week_specialty_entropy.csv")
    p.add_argument("--ccg-adapt", type=Path, default=OUT_DIR / "ccg_specialty_entropy_adaptation.csv")
    p.add_argument("--entity-adapt", type=Path, default=OUT_DIR / "entity_priority_adaptation.csv")
    p.add_argument("--recovery", type=Path, default=OUT_DIR / "entity_shock_recovery_outcomes.csv")
    p.add_argument("--lockdown-week", default="2020-03-23")
    p.add_argument("--out-results", type=Path, default=OUT_DIR / "adaptation_analysis_results.txt")
    args = p.parse_args()

    entropy_panel = pd.read_csv(args.entropy_panel, parse_dates=["week_start"])
    ccg_adapt = pd.read_csv(args.ccg_adapt)
    entity_adapt = pd.read_csv(args.entity_adapt)
    recovery = pd.read_csv(args.recovery)
    lockdown = pd.Timestamp(args.lockdown_week)

    lines = [
        "=" * 72,
        "NHS e-RS Adaptation Analysis (Service Portfolio & Priority Reallocation)",
        "=" * 72,
        "",
        "Framework: PageRank → Adaptive Response → Recovery",
        "Entropy = service portfolio shift (NOT network reorganization)",
        "",
    ]

    # 1. Specialty entropy panel DiD
    lines.append("=" * 72)
    lines.append("1. Specialty Entropy Panel TWFE DiD (CCG-week)")
    lines.append("   Outcome: Shannon entropy of referral mix across specialties")
    lines.append("   Moderator: CCG referral-weighted PageRank")
    lines.append("=" * 72)
    ent_res = run_specialty_entropy_panel_did(entropy_panel, ccg_adapt, lockdown)
    lines.append(ent_res.summary.as_text())

    lines.append("")
    lines.append("-" * 72)
    lines.append("1b. CCG cross-section: Δ specialty entropy ~ weighted PageRank")
    lines.append("-" * 72)
    for name, m in run_ccg_entropy_cross_section(ccg_adapt).items():
        lines.extend(format_wls(name, m))

    # 2. Priority mix
    lines.append("")
    lines.append("=" * 72)
    lines.append("2. Priority Mix Shift (CCG×Specialty, shock − baseline)")
    lines.append("   High PageRank → Routine↓, Urgent↑, 2WW↑ ?")
    lines.append("=" * 72)
    for name, m in run_priority_wls(entity_adapt).items():
        lines.extend(format_wls(name, m))

    # Descriptive by PageRank quartile
    ea = entity_adapt.dropna(subset=["pagerank_w", "delta_urgent_share"]).copy()
    ea["pr_q"] = pd.qcut(ea["pagerank_w"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    desc = ea.groupby("pr_q", observed=False)[
        ["delta_routine_share", "delta_urgent_share", "delta_tww_share", "adaptation_magnitude"]
    ].mean()
    lines.append("\n--- Mean priority shifts by PageRank quartile ---")
    lines.append(desc.round(4).to_string())

    # 3. Mechanism: adaptation → recovery
    lines.append("")
    lines.append("=" * 72)
    lines.append("3. Mechanism: Adaptation Magnitude → Recovery Time")
    lines.append("=" * 72)
    for name, m in run_mechanism_recovery(entity_adapt, recovery).items():
        lines.extend(format_wls(name, m))

    text = "\n".join(lines)
    args.out_results.parent.mkdir(parents=True, exist_ok=True)
    args.out_results.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote: {args.out_results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
