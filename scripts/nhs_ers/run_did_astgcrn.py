#!/usr/bin/env python3
"""
TWFE DiD on ASTGCRN ASI-rate prediction residuals (main NHS e-RS analysis).

Outcome: log1p(residual_mae) from pre-lockdown-trained ASTGCRN
Moderator: specialty PageRank (z-score)
Event: 2020-03-23 UK COVID lockdown
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "analysis" / "nhs_ers"


def run_did(
    pre: pd.DataFrame,
    post: pd.DataFrame,
    pagerank: pd.DataFrame,
    lockdown_week: pd.Timestamp,
    min_mean_y: float = 1.0,
) -> tuple[pd.DataFrame, object]:
    pre = pre.copy()
    post = post.copy()
    pre["Post"] = 0
    post["Post"] = 1
    df = pd.concat([pre, post], ignore_index=True)
    df["week_start"] = pd.to_datetime(df["week_start"])

    df = df.merge(pagerank[["Specialty", "pagerank_w"]], on="Specialty", how="inner")
    entity_mean = df.groupby("entity_id", observed=True)["y_mean"].mean()
    df = df[df["entity_id"].isin(entity_mean[entity_mean >= min_mean_y].index)].copy()

    df["Post"] = (df["week_start"] >= lockdown_week).astype(int)
    df["log_mae"] = np.log1p(df["residual_mae"].astype(float))
    df["log_y"] = np.log1p(df["y_mean"].astype(float))

    pr = df["pagerank_w"].astype(float)
    sd = float(pr.std(ddof=0))
    if sd == 0:
        raise SystemExit("PageRank variance is zero")
    df["PageRank_z"] = (pr - pr.mean()) / sd
    df["Post_Mod"] = df["Post"] * df["PageRank_z"]

    panel = df.set_index(["entity_id", "week_start"]).sort_index()
    weights = panel["y_mean"].astype(float).clip(lower=1e-6)

    mod = PanelOLS(
        panel["log_mae"],
        panel[["Post_Mod", "log_y"]],
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        weights=weights,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    return df, res


def format_results(res) -> str:
    lines = [
        "=" * 72,
        "NHS e-RS ASTGCRN + PageRank TWFE DiD (Main Analysis)",
        "=" * 72,
        "",
        "Outcome: log1p(ASTGCRN ASI-rate prediction residual MAE)",
        "Pre-train: pre-lockdown weeks | Inference: full window",
        "Moderator: specialty PageRank_z | Event: 2020-03-23 lockdown",
        "",
        res.summary.as_text(),
    ]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="ASTGCRN residual TWFE DiD")
    p.add_argument("--pre", type=Path, default=OUT_DIR / "panel_asi_residual_week_pre.csv")
    p.add_argument("--post", type=Path, default=OUT_DIR / "panel_asi_residual_week_post.csv")
    p.add_argument("--pagerank", type=Path, default=OUT_DIR / "specialty_pagerank.csv")
    p.add_argument("--lockdown-week", default="2020-03-23")
    p.add_argument("--min-mean-y", type=float, default=0.01)
    p.add_argument("--out-results", type=Path, default=OUT_DIR / "did_astgcrn_results.txt")
    p.add_argument("--out-panel", type=Path, default=OUT_DIR / "panel_asi_residual_merged.csv")
    args = p.parse_args()

    pre = pd.read_csv(args.pre)
    post = pd.read_csv(args.post)
    pagerank = pd.read_csv(args.pagerank)
    lockdown = pd.Timestamp(args.lockdown_week)

    merged, res = run_did(pre, post, pagerank, lockdown, args.min_mean_y)
    args.out_panel.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_panel, index=False, encoding="utf-8-sig")

    text = format_results(res)
    args.out_results.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote: {args.out_results}")
    print(f"wrote: {args.out_panel}")
    print(f"N={len(merged):,}, entities={merged['entity_id'].nunique():,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
