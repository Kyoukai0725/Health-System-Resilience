#!/usr/bin/env python3
"""
NHS e-RS PageRank + TWFE DiD — SENSITIVITY (raw ASI rate, no ASTGCRN).

Panel outcome: log1p(ASI rate) = log1p(ASIs / Referrals)
Main analysis uses ASTGCRN prediction residuals (see run_did_astgcrn.py).
Moderator: specialty PageRank (z-score)
Event: week_start >= 2020-03-23 (first national lockdown)

Also estimates cross-sectional models on:
  - shock_change: post-minus-pre mean log ASI rate
  - recovery_time: weeks from shock trough to 90% baseline ASI rate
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


def compute_recovery_outcomes(
    panel: pd.DataFrame,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    shock_start: pd.Timestamp,
    shock_end: pd.Timestamp,
    recovery_start: pd.Timestamp,
    recovery_end: pd.Timestamp,
    recovery_threshold: float = 0.9,
) -> pd.DataFrame:
    rows = []
    for entity_id, g in panel.groupby("entity_id", observed=True):
        g = g.sort_values("week_start")
        base = g[g["week_start"].between(baseline_start, baseline_end)]
        shock = g[g["week_start"].between(shock_start, shock_end)]
        rec = g[g["week_start"].between(recovery_start, recovery_end)]
        if base.empty or shock.empty:
            continue

        shock_valid = shock.dropna(subset=["asi_rate"])
        if shock_valid.empty:
            continue

        baseline_rate = float(base["asi_rate"].mean())
        pre_log_rate = float(np.log1p(base["asi_rate"].mean()))
        post = g[g["week_start"] >= shock_start]
        post_log_rate = float(np.log1p(post["asi_rate"].mean())) if not post.empty else np.nan

        min_shock_rate = float(shock_valid["asi_rate"].min())
        min_week = shock_valid.loc[shock_valid["asi_rate"].idxmin(), "week_start"]

        if baseline_rate > 0:
            shock_change_rate = (post["asi_rate"].mean() - baseline_rate) / baseline_rate if not post.empty else np.nan
            target = recovery_threshold * baseline_rate
        else:
            shock_change_rate = np.nan
            target = np.nan

        recovery_time = np.nan
        if baseline_rate > 0 and not rec.empty:
            after_shock = rec[rec["week_start"] >= min_week].sort_values("week_start")
            hit = after_shock[after_shock["asi_rate"] >= target]
            if not hit.empty:
                w0 = pd.Timestamp(min_week)
                w1 = pd.Timestamp(hit.iloc[0]["week_start"])
                recovery_time = (w1 - w0).days / 7.0

        rows.append(
            {
                "entity_id": entity_id,
                "CCG_Code": g["CCG_Code"].iloc[0],
                "Specialty": g["Specialty"].iloc[0],
                "baseline_asi_rate": baseline_rate,
                "min_shock_asi_rate": min_shock_rate,
                "mean_referrals": float(base["referrals"].mean()),
                "log_asi_rate_pre": pre_log_rate,
                "log_asi_rate_post": post_log_rate,
                "log_asi_rate_did": post_log_rate - pre_log_rate if np.isfinite(post_log_rate) else np.nan,
                "shock_change_rate": shock_change_rate,
                "recovery_time_weeks": recovery_time,
            }
        )
    return pd.DataFrame(rows)


def run_panel_did(
    panel: pd.DataFrame,
    pagerank: pd.DataFrame,
    lockdown_week: pd.Timestamp,
    min_mean_referrals: float = 1.0,
) -> tuple[pd.DataFrame, object]:
    df = panel.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="inner")
    entity_mean = df.groupby("entity_id", observed=True)["referrals"].mean()
    df = df[df["entity_id"].isin(entity_mean[entity_mean >= min_mean_referrals].index)].copy()

    df["Post"] = (df["week_start"] >= lockdown_week).astype(int)
    df["log_asi_rate"] = np.log1p(df["asi_rate"].fillna(0.0))
    df["log_referrals"] = np.log1p(df["referrals"])

    pr = df["pagerank_w"].astype(float)
    sd = float(pr.std(ddof=0))
    if sd == 0:
        raise SystemExit("PageRank variance is zero")
    df["PageRank_z"] = (pr - pr.mean()) / sd
    df["Post_Mod"] = df["Post"] * df["PageRank_z"]

    merged = df.copy()
    merged.to_csv(OUT_DIR / "panel_ccg_specialty_merged.csv", index=False, encoding="utf-8-sig")

    panel_idx = df.set_index(["entity_id", "week_start"]).sort_index()
    weights = panel_idx["referrals"].clip(lower=1e-6)

    mod = PanelOLS(
        panel_idx["log_asi_rate"],
        panel_idx[["Post_Mod", "log_referrals"]],
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        weights=weights,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    return merged, res


def run_cross_section_wls(outcomes: pd.DataFrame, pagerank: pd.DataFrame) -> dict[str, object]:
    if "pagerank_w" in outcomes.columns:
        df = outcomes.copy()
    else:
        df = outcomes.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="inner")
    pr = df["pagerank_w"].astype(float)
    df["PageRank_z"] = (pr - pr.mean()) / pr.std(ddof=0)
    df["log_mean_referrals"] = np.log1p(df["mean_referrals"])
    w = df["mean_referrals"].clip(lower=1e-6)
    models: dict[str, object] = {}

    for outcome in ["log_asi_rate_did", "recovery_time_weeks", "shock_change_rate"]:
        sub = df.dropna(subset=[outcome, "PageRank_z", "log_mean_referrals"])
        if len(sub) < 20:
            continue
        X = sm.add_constant(sub[["PageRank_z", "log_mean_referrals"]])
        y = sub[outcome]
        ww = w.loc[sub.index]
        m = WLS(y, X, weights=ww).fit(cov_type="cluster", cov_kwds={"groups": sub["CCG_Code"]})
        models[outcome] = m
    return models


def format_results(panel_res, xs_models: dict) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("NHS e-RS PageRank + DiD (March 2020 lockdown) — SENSITIVITY: raw ASI rate")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Panel TWFE: log1p(ASI rate) ~ Post×PageRank_z + log1p(referrals)")
    lines.append("Entity FE: CCG×Specialty | Time FE: week | Cluster: entity")
    lines.append("")
    lines.append(panel_res.summary.as_text())
    lines.append("")
    lines.append("-" * 72)
    lines.append("Cross-sectional WLS (cluster by CCG)")
    lines.append("-" * 72)
    for name, m in xs_models.items():
        lines.append(f"\nOutcome: {name}")
        lines.append(f"  N = {int(m.nobs)}, R² = {m.rsquared:.4f}")
        for col in m.params.index:
            lines.append(
                f"  {col:20s}  β={m.params[col]:+.4f}  SE={m.bse[col]:.4f}  p={m.pvalues[col]:.4g}"
            )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Run NHS e-RS PageRank DiD")
    p.add_argument("--panel", type=Path, default=OUT_DIR / "panel_ccg_specialty_week.csv")
    p.add_argument("--pagerank", type=Path, default=OUT_DIR / "specialty_pagerank.csv")
    p.add_argument("--lockdown-week", default="2020-03-23")
    p.add_argument("--baseline-start", default="2019-10-07")
    p.add_argument("--baseline-end", default="2020-03-16")
    p.add_argument("--shock-start", default="2020-03-23")
    p.add_argument("--shock-end", default="2020-04-26")
    p.add_argument("--recovery-start", default="2020-04-27")
    p.add_argument("--recovery-end", default="2022-06-27")
    p.add_argument("--min-mean-referrals", type=float, default=1.0)
    p.add_argument("--out-results", type=Path, default=OUT_DIR / "did_sensitivity_raw_asi_results.txt")
    args = p.parse_args()

    panel = pd.read_csv(args.panel, parse_dates=["week_start"])
    pagerank = pd.read_csv(args.pagerank)
    lockdown = pd.Timestamp(args.lockdown_week)

    merged, panel_res = run_panel_did(panel, pagerank, lockdown, args.min_mean_referrals)

    outcomes = compute_recovery_outcomes(
        merged,
        pd.Timestamp(args.baseline_start),
        pd.Timestamp(args.baseline_end),
        pd.Timestamp(args.shock_start),
        pd.Timestamp(args.shock_end),
        pd.Timestamp(args.recovery_start),
        pd.Timestamp(args.recovery_end),
    )
    outcomes = outcomes.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="left")
    outcomes.to_csv(OUT_DIR / "entity_shock_recovery_outcomes.csv", index=False, encoding="utf-8-sig")

    xs_models = run_cross_section_wls(outcomes, pagerank)
    text = format_results(panel_res, xs_models)
    args.out_results.parent.mkdir(parents=True, exist_ok=True)
    args.out_results.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote: {args.out_results}")
    print(f"wrote: {OUT_DIR / 'entity_shock_recovery_outcomes.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
