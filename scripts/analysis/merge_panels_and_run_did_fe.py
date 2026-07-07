#!/usr/bin/env python3
"""
Log-linear TWFE DiD with WLS, optional binary hub moderator, centrality ranking output.

Regression (TWFE, cluster by entity):
  log_mae = log1p(residual_mae)
  log_y   = log1p(y_mean)
  Mod     = Z-score(centrality) or BinaryHub(top quantile)
  Post_Mod = Post * Mod
  log_mae ~ Post_Mod + log_y
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Merge panels and run log-linear TWFE DiD")
    p.add_argument("--pre", type=Path, default=root / "analysis" / "did" / "panel_department_week_outcome_pre.csv")
    p.add_argument("--post", type=Path, default=root / "analysis" / "did" / "panel_department_week_outcome.csv")
    p.add_argument("--node-metrics", type=Path, default=root / "analysis" / "did" / "node_metrics.csv")
    p.add_argument("--moderator-col", type=str, default="pagerank_w")
    p.add_argument("--min-mean-y", type=float, default=1.0)
    p.add_argument("--dept-dict", type=Path, default=root / "departments.csv")
    p.add_argument("--out-centrality-rank", type=Path, default=None)

    p.add_argument("--weighted", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--weight-mode",
        type=str,
        default="week_y_mean",
        choices=["week_y_mean", "dept_median_y_mean", "dept_mean_y_mean", "bernstein_week_y_mean"],
        help="WLS weight mode: week_y_mean | dept_median_y_mean | dept_mean_y_mean | bernstein_week_y_mean",
    )
    p.add_argument(
        "--weight-winsor-quantile",
        type=float,
        default=1.0,
        help="Upper winsor quantile for weights (default 1.0 = no winsorization)",
    )
    p.add_argument(
        "--weight-bernstein-delta",
        type=float,
        default=0.05,
        help="Bernstein tail-bound delta (bernstein_week_y_mean only)",
    )
    p.add_argument("--binary-hub", action="store_true", default=False)
    p.add_argument("--hub-quantile", type=float, default=0.75)

    p.add_argument("--out-panel", type=Path, default=root / "analysis" / "did" / "panel_department_week_merged_all.csv")
    p.add_argument("--out-results", type=Path, default=root / "analysis" / "did" / "did_fe_results_final.txt")
    args = p.parse_args()

    pre = pd.read_csv(args.pre)
    post = pd.read_csv(args.post)
    pre["week_start"] = pd.to_datetime(pre["week_start"])
    post["week_start"] = pd.to_datetime(post["week_start"])
    pre["Post"] = 0
    post["Post"] = 1
    df = pd.concat([pre, post], ignore_index=True)

    for col in ("dept_code", "week_start", "y_mean", "residual_mae"):
        if col not in df.columns:
            raise SystemExit(f"Panel missing column `{col}`")

    node = pd.read_csv(args.node_metrics)
    if args.moderator_col not in node.columns:
        raise SystemExit(f"node-metrics missing column {args.moderator_col}")
    df = df.merge(node[["dept_code", args.moderator_col]], on="dept_code", how="inner")

    dept_mean_y = df.groupby("dept_code")["y_mean"].mean()
    valid_depts = dept_mean_y[dept_mean_y >= float(args.min_mean_y)].index
    df = df[df["dept_code"].isin(valid_depts)].copy()

    # optional centrality ranking output
    if args.out_centrality_rank is not None:
        dept_dict = pd.read_csv(args.dept_dict)
        cent = df.groupby("dept_code", observed=True)[args.moderator_col].mean().sort_values(ascending=False).reset_index()
        cent.columns = ["dept_code", "centrality_raw"]
        cent["rank_centrality"] = range(1, len(cent) + 1)
        mean_y = df.groupby("dept_code", observed=True)["y_mean"].mean().reset_index()
        mean_y.columns = ["dept_code", "mean_y_mean"]
        cent = cent.merge(mean_y, on="dept_code", how="left")
        if {"DEPT_ID", "DEPT_NAME", "DEPT_TYPE"}.issubset(set(dept_dict.columns)):
            cent = cent.merge(dept_dict[["DEPT_ID", "DEPT_NAME", "DEPT_TYPE"]], left_on="dept_code", right_on="DEPT_ID", how="left").drop(
                columns=["DEPT_ID"]
            )
        args.out_centrality_rank.parent.mkdir(parents=True, exist_ok=True)
        cent.to_csv(args.out_centrality_rank, index=False, encoding="utf-8-sig")

    df["log_mae"] = np.log1p(df["residual_mae"].astype(float))
    df["log_y"] = np.log1p(df["y_mean"].astype(float))

    raw_mod = df[args.moderator_col].astype(float)
    if bool(args.binary_hub):
        q = float(args.hub_quantile)
        cutoff = float(raw_mod.quantile(q))
        df["Mod"] = (raw_mod >= cutoff).astype(int)
    else:
        sd = float(raw_mod.std(ddof=0))
        if sd == 0.0:
            raise SystemExit(f"Moderator variance is zero")
        df["Mod"] = (raw_mod - float(raw_mod.mean())) / sd
    df["Post_Mod"] = df["Post"] * df["Mod"]

    args.out_panel.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_panel, index=False, encoding="utf-8-sig")

    from linearmodels.panel import PanelOLS

    panel = df.set_index(["dept_code", "week_start"]).sort_index()
    y = panel["log_mae"]
    X = panel[["Post_Mod", "log_y"]]
    weights = None
    if bool(args.weighted):
        if args.weight_mode == "week_y_mean":
            weights = panel["y_mean"].astype(float)
        elif args.weight_mode == "dept_median_y_mean":

            weights = panel.groupby(level=0)["y_mean"].transform("median").astype(float)
        elif args.weight_mode == "dept_mean_y_mean":
            weights = panel.groupby(level=0)["y_mean"].transform("mean").astype(float)
        elif args.weight_mode == "bernstein_week_y_mean":

            w = panel["y_mean"].astype(float)
            delta = float(args.weight_bernstein_delta)
            if not (0.0 < delta < 1.0):
                raise SystemExit("--weight-bernstein-delta must be in (0, 1)")
            # group transform
            def _clip_grp(s: pd.Series) -> pd.Series:
                # s: weekly weights for one dept
                n = float(len(s))
                if n <= 1:
                    return s
                m = float(s.median())
                d = (s - m).astype(float)
                # bounded by observed range (after centering)
                b = float(d.abs().max())
                v = float(d.var(ddof=0))
                # Bernstein-style bound for mean deviation (heuristic, empirical v & b)
                # eps = sqrt(2 v log(1/delta) / n) + (2 b log(1/delta)) / (3 n)
                log_term = float(np.log(1.0 / delta))
                eps = float(np.sqrt(2.0 * v * log_term / n) + (2.0 * b * log_term) / (3.0 * n))
                ub = m + eps
                return s.clip(upper=ub)

            weights = w.groupby(level=0).transform(_clip_grp)
        else:
            raise SystemExit(f"unknown --weight-mode: {args.weight_mode}")
        weights = weights.clip(lower=1e-6)
        q = float(args.weight_winsor_quantile)
        if q < 1.0:
            if not (0.5 < q < 1.0):
                raise SystemExit("--weight-winsor-quantile must be in (0.5, 1.0]")
            ub = float(pd.Series(weights).quantile(q))
            weights = weights.clip(upper=ub)
    model = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True, weights=weights)
    res = model.fit(cov_type="clustered", cluster_entity=True)

    args.out_results.write_text(res.summary.as_text(), encoding="utf-8")
    print(f"wrote: {args.out_panel}")
    print(f"wrote: {args.out_results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

