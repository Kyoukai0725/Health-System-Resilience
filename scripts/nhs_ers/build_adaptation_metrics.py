#!/usr/bin/env python3
"""
Build adaptation metrics for NHS e-RS (per NHS review.txt):

1. Specialty Entropy — CCG-week Shannon entropy of referral portfolio across specialties
2. Priority Mix — CCG×Specialty weekly Routine/Urgent/2WW shares and shock-period shifts
3. Adaptation Magnitude — |Δ entropy| / priority mix reallocation for mechanism analysis
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "NHS e-referral"
OUT_DIR = ROOT / "analysis" / "nhs_ers"


def parse_week_start(week_str: str) -> pd.Timestamp:
    return pd.to_datetime(str(week_str).split(" - ")[0].strip(), dayfirst=True)


def month_tag_to_period(tag: str) -> pd.Period:
    m = re.match(r"^([A-Za-z]{3})(\d{2})$", tag)
    if not m:
        raise ValueError(f"Cannot parse month tag: {tag}")
    mon, yy = m.group(1), m.group(2)
    year = 2000 + int(yy)
    return pd.Period(f"{year}-{mon}", freq="M")


def iter_month_files(directory: Path, prefix: str, start: pd.Period, end: pd.Period) -> list[Path]:
    files = sorted(directory.glob(f"{prefix}_*.csv"))
    out: list[Path] = []
    for fp in files:
        tag = fp.stem.split("_", 1)[1]
        try:
            per = month_tag_to_period(tag)
        except ValueError:
            continue
        if start <= per <= end:
            out.append(fp)
    return out


def load_referrals_with_priority(start: pd.Period, end: pd.Period) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    ref_dir = DATA_ROOT / "Referrals_csv_files"
    for fp in iter_month_files(ref_dir, "Referrals", start, end):
        df = pd.read_csv(
            fp,
            dtype={"CCG_Code": "string", "Specialty": "string", "Priority": "string"},
            usecols=["Week", "CCG_Code", "CCG_Name", "Specialty", "Priority", "Referrals"],
        )
        df["week_start"] = df["Week"].map(parse_week_start)
        df["Referrals"] = pd.to_numeric(df["Referrals"], errors="coerce").fillna(0.0)
        parts.append(df)
    if not parts:
        raise SystemExit("No referral files loaded.")
    return pd.concat(parts, ignore_index=True)


def shannon_entropy(proportions: np.ndarray) -> float:
    p = proportions.astype(float)
    p = p[p > 0]
    if p.size == 0:
        return np.nan
    return float(-np.sum(p * np.log(p)))


def build_ccg_week_specialty_entropy(refs: pd.DataFrame) -> pd.DataFrame:
    g = (
        refs.groupby(["CCG_Code", "CCG_Name", "week_start", "Specialty"], observed=True)["Referrals"]
        .sum()
        .reset_index()
    )
    rows = []
    for (ccg, cname, week), sub in g.groupby(["CCG_Code", "CCG_Name", "week_start"], observed=True):
        total = float(sub["Referrals"].sum())
        if total <= 0:
            continue
        shares = (sub["Referrals"] / total).values
        rows.append(
            {
                "CCG_Code": ccg,
                "CCG_Name": cname,
                "week_start": week,
                "specialty_entropy": shannon_entropy(shares),
                "total_referrals": total,
                "n_specialties_active": int((sub["Referrals"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_entity_priority_panel(refs: pd.DataFrame) -> pd.DataFrame:
    g = (
        refs.groupby(["CCG_Code", "CCG_Name", "Specialty", "week_start", "Priority"], observed=True)["Referrals"]
        .sum()
        .reset_index()
    )
    pivot = g.pivot_table(
        index=["CCG_Code", "CCG_Name", "Specialty", "week_start"],
        columns="Priority",
        values="Referrals",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    for col in ["Routine", "Urgent", "2 Week Wait"]:
        if col not in pivot.columns:
            pivot[col] = 0.0
    pivot["total"] = pivot["Routine"] + pivot["Urgent"] + pivot["2 Week Wait"]
    valid = pivot["total"] > 0
    pivot = pivot[valid].copy()
    pivot["routine_share"] = pivot["Routine"] / pivot["total"]
    pivot["urgent_share"] = pivot["Urgent"] / pivot["total"]
    pivot["tww_share"] = pivot["2 Week Wait"] / pivot["total"]
    prio = pivot[["routine_share", "urgent_share", "tww_share"]].values
    pivot["priority_entropy"] = [shannon_entropy(row) for row in prio]
    pivot["entity_id"] = pivot["CCG_Code"].astype(str) + "|" + pivot["Specialty"].astype(str)
    return pivot


def period_means(
    df: pd.DataFrame,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    shock_start: pd.Timestamp,
    shock_end: pd.Timestamp,
    value_cols: list[str],
    group_cols: list[str],
) -> pd.DataFrame:
    base = df[df["week_start"].between(baseline_start, baseline_end)]
    shock = df[df["week_start"].between(shock_start, shock_end)]
    b = base.groupby(group_cols, observed=True)[value_cols].mean().add_prefix("baseline_")
    s = shock.groupby(group_cols, observed=True)[value_cols].mean().add_prefix("shock_")
    out = b.join(s, how="inner").reset_index()
    return out


def build_ccg_weighted_pagerank(refs: pd.DataFrame, pagerank: pd.DataFrame, baseline_end: pd.Timestamp) -> pd.DataFrame:
    pre = refs[refs["week_start"] <= baseline_end]
    shares = (
        pre.groupby(["CCG_Code", "Specialty"], observed=True)["Referrals"]
        .sum()
        .reset_index()
    )
    totals = shares.groupby("CCG_Code", observed=True)["Referrals"].sum().rename("ccg_total")
    shares = shares.merge(totals, on="CCG_Code", how="left")
    shares["share"] = shares["Referrals"] / shares["ccg_total"]
    shares = shares.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="inner")
    wp = shares.groupby("CCG_Code", observed=True).apply(
        lambda g: float((g["share"] * g["pagerank_w"]).sum()), include_groups=False
    )
    return wp.reset_index().rename(columns={0: "weighted_pagerank"})


def main() -> int:
    p = argparse.ArgumentParser(description="Build NHS adaptation metrics")
    p.add_argument("--start-month", default="Oct19")
    p.add_argument("--end-month", default="Jun22")
    p.add_argument("--baseline-start", default="2019-10-07")
    p.add_argument("--baseline-end", default="2020-03-16")
    p.add_argument("--shock-start", default="2020-03-23")
    p.add_argument("--shock-end", default="2020-06-28")
    p.add_argument("--pagerank", type=Path, default=OUT_DIR / "specialty_pagerank.csv")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    start = month_tag_to_period(args.start_month)
    end = month_tag_to_period(args.end_month)
    refs = load_referrals_with_priority(start, end)

    baseline_start = pd.Timestamp(args.baseline_start)
    baseline_end = pd.Timestamp(args.baseline_end)
    shock_start = pd.Timestamp(args.shock_start)
    shock_end = pd.Timestamp(args.shock_end)

    entropy_panel = build_ccg_week_specialty_entropy(refs)
    priority_panel = build_entity_priority_panel(refs)
    pagerank = pd.read_csv(args.pagerank)

    # CCG-level specialty entropy adaptation
    ccg_adapt = period_means(
        entropy_panel,
        baseline_start,
        baseline_end,
        shock_start,
        shock_end,
        ["specialty_entropy", "total_referrals"],
        ["CCG_Code", "CCG_Name"],
    )
    ccg_adapt["delta_specialty_entropy"] = ccg_adapt["shock_specialty_entropy"] - ccg_adapt["baseline_specialty_entropy"]
    ccg_adapt["abs_delta_specialty_entropy"] = ccg_adapt["delta_specialty_entropy"].abs()
    ccg_wp = build_ccg_weighted_pagerank(refs, pagerank, baseline_end)
    ccg_adapt = ccg_adapt.merge(ccg_wp, on="CCG_Code", how="left")

    # Entity-level priority mix adaptation
    entity_adapt = period_means(
        priority_panel,
        baseline_start,
        baseline_end,
        shock_start,
        shock_end,
        ["routine_share", "urgent_share", "tww_share", "priority_entropy", "total"],
        ["entity_id", "CCG_Code", "CCG_Name", "Specialty"],
    )
    entity_adapt = entity_adapt.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="left")
    entity_adapt["delta_routine_share"] = entity_adapt["shock_routine_share"] - entity_adapt["baseline_routine_share"]
    entity_adapt["delta_urgent_share"] = entity_adapt["shock_urgent_share"] - entity_adapt["baseline_urgent_share"]
    entity_adapt["delta_tww_share"] = entity_adapt["shock_tww_share"] - entity_adapt["baseline_tww_share"]
    entity_adapt["delta_priority_entropy"] = entity_adapt["shock_priority_entropy"] - entity_adapt["baseline_priority_entropy"]
    entity_adapt["priority_mix_adaptation"] = (
        entity_adapt["delta_routine_share"].abs()
        + entity_adapt["delta_urgent_share"].abs()
        + entity_adapt["delta_tww_share"].abs()
    ) / 2.0
    entity_adapt["adaptation_magnitude"] = (
        entity_adapt["priority_mix_adaptation"] + entity_adapt["delta_priority_entropy"].abs()
    ) / 2.0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    entropy_panel.to_csv(args.out_dir / "panel_ccg_week_specialty_entropy.csv", index=False, encoding="utf-8-sig")
    priority_panel.to_csv(args.out_dir / "panel_entity_priority_mix_week.csv", index=False, encoding="utf-8-sig")
    ccg_adapt.to_csv(args.out_dir / "ccg_specialty_entropy_adaptation.csv", index=False, encoding="utf-8-sig")
    entity_adapt.to_csv(args.out_dir / "entity_priority_adaptation.csv", index=False, encoding="utf-8-sig")

    print(f"wrote: panel_ccg_week_specialty_entropy.csv  rows={len(entropy_panel):,}")
    print(f"wrote: panel_entity_priority_mix_week.csv  rows={len(priority_panel):,}")
    print(f"wrote: ccg_specialty_entropy_adaptation.csv  rows={len(ccg_adapt):,}")
    print(f"wrote: entity_priority_adaptation.csv  rows={len(entity_adapt):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
