#!/usr/bin/env python3
"""
White-box validation: Shannon entropy -> Collapse_Rate / Recovery_Time.

Three-window design (different windows per metric):
- Baseline: baseline_entropy
- Shock: min_entropy_shock and Collapse_Rate
- Recovery: weeks from shock trough to first week >= 0.9 * baseline in recovery window

Full-drug mode: compute entropy from processed/usage_long.csv.gz weekly dept-drug shares.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _read_usage_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        compression="gzip",
        dtype={"科室": "string", "日期": "string", "材料编号": "string"},
        low_memory=False,
    )
    need = {"科室", "日期", "材料编号", "用量"}
    missing = need.difference(df.columns)
    if missing:
        raise SystemExit(f"usage_long missing columns: {sorted(missing)}; columns={list(df.columns)}")
    df["科室"] = df["科室"].astype(str).str.strip()
    df["材料编号"] = df["材料编号"].astype(str).str.strip()
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce").dt.normalize()
    df["用量"] = pd.to_numeric(df["用量"], errors="coerce").fillna(0.0)
    df = df[df["日期"].notna()]
    df = df[(df["科室"] != "") & (df["科室"].str.lower() != "nan")]
    df = df[(df["材料编号"] != "") & (df["材料编号"].str.lower() != "nan")]
    # Keep positive usage only (consistent with upstream pipeline)
    df = df[df["用量"] > 0]
    return df


def _week_start(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("W").dt.start_time


def _weekly_entropy_full_drugs(df: pd.DataFrame) -> pd.DataFrame:
    """
    df columns: dept, date, drug_id, qty (positive only)
    return: dept_code, week_start, entropy, week_total
    """
    df = df.copy()
    df["week_start"] = _week_start(df["日期"])

    g = (
        df.groupby(["科室", "week_start", "材料编号"], observed=True, sort=False)["用量"]
        .sum()
        .reset_index()
        .rename(columns={"科室": "dept_code", "材料编号": "drug_id", "用量": "qty"})
    )
    totals = g.groupby(["dept_code", "week_start"], observed=True, sort=False)["qty"].sum().reset_index().rename(columns={"qty": "week_total"})
    g = g.merge(totals, on=["dept_code", "week_start"], how="left")

    # entropy = -sum(p*log p)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (g["qty"] / g["week_total"]).astype(float)
    # p>0 always since qty>0 and week_total>0, but guard anyway
    g["entropy_term"] = -(p * np.log(p.clip(lower=1e-12)))
    ent = (
        g.groupby(["dept_code", "week_start"], observed=True, sort=False)[["entropy_term", "week_total"]]
        .sum()
        .reset_index()
        .rename(columns={"entropy_term": "entropy"})
    )
    return ent


def _collapse_recovery_from_entropy(
    weekly_entropy: pd.DataFrame,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    shock_start: pd.Timestamp,
    shock_end: pd.Timestamp,
    recovery_start: pd.Timestamp,
    recovery_end: pd.Timestamp,
) -> pd.DataFrame:
    we = weekly_entropy.copy()
    we["week_start"] = pd.to_datetime(we["week_start"]).dt.normalize()

    base_mask = we["week_start"].between(baseline_start, baseline_end)
    shock_mask = we["week_start"].between(shock_start, shock_end)
    rec_mask = we["week_start"].between(recovery_start, recovery_end)

    out_rows = []
    for dept_code, g in we.groupby("dept_code", observed=True):
        base = g[base_mask.loc[g.index]]
        shock = g[shock_mask.loc[g.index]]
        rec = g[rec_mask.loc[g.index]]
        if base.empty or shock.empty:
            continue

        baseline_entropy = float(base["entropy"].mean())
        mean_y = float(base["week_total"].mean())

        min_shock = float(shock["entropy"].min())
        min_week = shock.loc[shock["entropy"].idxmin(), "week_start"]

        if baseline_entropy > 0:
            collapse_rate = (baseline_entropy - min_shock) / baseline_entropy
            target = 0.9 * baseline_entropy
        else:
            collapse_rate = np.nan
            target = np.nan

        recovery_time = np.nan
        if baseline_entropy > 0 and not rec.empty:
            hit = rec[rec["entropy"] >= target].sort_values("week_start")
            if not hit.empty:
                hit_week = hit.iloc[0]["week_start"]
                recovery_time = int((pd.Timestamp(hit_week) - pd.Timestamp(min_week)).days // 7)

        out_rows.append(
            (
                dept_code,
                baseline_entropy,
                min_shock,
                collapse_rate,
                recovery_time,
                mean_y,
            )
        )

    return pd.DataFrame(
        out_rows,
        columns=[
            "dept_code",
            "baseline_entropy",
            "min_entropy_shock",
            "collapse_rate",
            "recovery_time_weeks",
            "mean_weekly_y_baseline",
        ],
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Entropy collapse/recovery validation (full drugs)")
    p.add_argument("--usage-long", type=Path, default=root / "processed" / "usage_long.csv.gz")
    p.add_argument("--dept-dict", type=Path, default=root / "departments.csv")
    p.add_argument("--node-metrics", type=Path, default=root / "analysis" / "did" / "true_network" / "granger" / "true_node_metrics.csv")
    p.add_argument("--centrality-col", type=str, default="strength_in")
    p.add_argument("--min-mean-y", type=float, default=1.0, help="Filter low-activity departments by baseline mean weekly volume")

    # windows
    p.add_argument("--baseline-start", type=str, default="2023-07-01")
    p.add_argument("--baseline-end", type=str, default="2023-09-30")
    p.add_argument("--shock-start", type=str, default="2023-10-01")
    p.add_argument("--shock-end", type=str, default="2024-01-01")
    p.add_argument("--recovery-start", type=str, default="2024-01-02")
    p.add_argument("--recovery-end", type=str, default="2024-05-31")

    p.add_argument("--out-csv", type=Path, default=root / "analysis" / "did" / "entropy_collapse_recovery_full.csv")
    p.add_argument("--out-y1", type=Path, default=root / "analysis" / "did" / "entropy_wls_collapse_rate_full.txt")
    p.add_argument("--out-y2", type=Path, default=root / "analysis" / "did" / "entropy_wls_recovery_time_full.txt")
    args = p.parse_args()

    baseline_start = pd.Timestamp(args.baseline_start).normalize()
    baseline_end = pd.Timestamp(args.baseline_end).normalize()
    shock_start = pd.Timestamp(args.shock_start).normalize()
    shock_end = pd.Timestamp(args.shock_end).normalize()
    recovery_start = pd.Timestamp(args.recovery_start).normalize()
    recovery_end = pd.Timestamp(args.recovery_end).normalize()

    # read & filter to overall span
    df = _read_usage_long(args.usage_long)
    overall_start = min(baseline_start, shock_start, recovery_start)
    overall_end = max(baseline_end, shock_end, recovery_end)
    df = df[df["日期"].between(overall_start, overall_end)]

    weekly_entropy = _weekly_entropy_full_drugs(df)
    dept = _collapse_recovery_from_entropy(
        weekly_entropy,
        baseline_start=baseline_start,
        baseline_end=baseline_end,
        shock_start=shock_start,
        shock_end=shock_end,
        recovery_start=recovery_start,
        recovery_end=recovery_end,
    )

    # merge centrality + dept dict
    node = pd.read_csv(args.node_metrics)
    if args.centrality_col not in node.columns:
        raise SystemExit(f"node-metrics missing column {args.centrality_col}")
    dept = dept.merge(node[["dept_code", args.centrality_col]], on="dept_code", how="left").rename(columns={args.centrality_col: "centrality"})

    dept_dict = pd.read_csv(args.dept_dict)
    if {"DEPT_ID", "DEPT_NAME", "DEPT_TYPE"}.issubset(set(dept_dict.columns)):
        dept = dept.merge(
            dept_dict[["DEPT_ID", "DEPT_NAME", "DEPT_TYPE"]],
            left_on="dept_code",
            right_on="DEPT_ID",
            how="left",
        ).drop(columns=["DEPT_ID"])

    dept = dept[dept["mean_weekly_y_baseline"] >= float(args.min_mean_y)].copy()
    dept["log_mean_y"] = np.log1p(dept["mean_weekly_y_baseline"].astype(float))
    dept["w"] = dept["mean_weekly_y_baseline"].astype(float).clip(lower=1e-6)
    # Z-score centrality to avoid ill-conditioning from tiny PageRank scale
    c = dept["centrality"].astype(float)
    c_std = float(c.std(ddof=0))
    if c_std > 0:
        dept["centrality_z"] = (c - float(c.mean())) / c_std
    else:
        dept["centrality_z"] = 0.0

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    dept.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    import statsmodels.api as sm

    def _fit(ycol: str, out_path: Path) -> None:
        d = dept.dropna(subset=[ycol, "centrality_z", "log_mean_y"]).copy()
        X = sm.add_constant(d[["centrality_z", "log_mean_y"]], has_constant="add")
        y = d[ycol].astype(float)
        res = sm.WLS(y, X, weights=d["w"].astype(float)).fit(cov_type="HC1")
        out_path.write_text(res.summary().as_text(), encoding="utf-8")

    _fit("collapse_rate", args.out_y1)
    _fit("recovery_time_weeks", args.out_y2)

    print(f"wrote: {args.out_csv}")
    print(f"wrote: {args.out_y1}")
    print(f"wrote: {args.out_y2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

