#!/usr/bin/env python3
"""
Build specialty co-referral partial-correlation network and PageRank (pre-lockdown).

Mirrors hospital pharmacy: nodes = specialties; edges from partial correlation of
weekly referral volume vectors across CCG-weeks, controlling for total referrals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "analysis" / "nhs_ers"


def partial_corr_matrix(X: np.ndarray, control: np.ndarray, min_abs_r: float = 0.05) -> np.ndarray:
    """Pairwise partial correlation controlling for a scalar control variable."""
    n, p = X.shape
    if n < p + 5:
        raise ValueError(f"Not enough observations ({n}) for {p} specialties")

    z = control.reshape(-1, 1)
    z = np.hstack([np.ones((n, 1)), z])

    def residualize(y: np.ndarray) -> np.ndarray:
        beta, _, _, _ = np.linalg.lstsq(z, y, rcond=None)
        return y - z @ beta

    R = np.eye(p, dtype=np.float64)
    resid = np.column_stack([residualize(X[:, j]) for j in range(p)])
    for i in range(p):
        for j in range(i + 1, p):
            xi, xj = resid[:, i], resid[:, j]
            si, sj = np.std(xi, ddof=1), np.std(xj, ddof=1)
            if si == 0 or sj == 0:
                r = 0.0
            else:
                r = float(np.corrcoef(xi, xj)[0, 1])
            if abs(r) < min_abs_r:
                r = 0.0
            R[i, j] = R[j, i] = r
    return R


def build_specialty_network(
    panel: pd.DataFrame,
    network_start: pd.Timestamp,
    network_end: pd.Timestamp,
    min_abs_r: float = 0.05,
    topk: int = 10,
    alpha: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pre = panel[(panel["week_start"] >= network_start) & (panel["week_start"] <= network_end)].copy()
    pre = pre[pre["referrals"] > 0]

    pivot = pre.pivot_table(
        index=["CCG_Code", "week_start"],
        columns="Specialty",
        values="referrals",
        aggfunc="sum",
        fill_value=0.0,
    )
    totals = pivot.sum(axis=1).values.astype(np.float64)
    X = pivot.values.astype(np.float64)
    specialties = list(pivot.columns)

    R = partial_corr_matrix(X, totals, min_abs_r=min_abs_r)
    np.fill_diagonal(R, 0.0)

    # directed weights: row-normalised positive partial correlations
    A = np.clip(R, 0.0, None)
    row_sum = A.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        A_dir = np.where(row_sum > 0, A / row_sum, 0.0)

    # optional top-k sparsification for PageRank stability
    n = A_dir.shape[0]
    if 0 < topk < n:
        B = np.zeros_like(A_dir)
        for i in range(n):
            row = A_dir[i].copy()
            row[i] = -1.0
            idx = np.argpartition(-row, kth=min(topk, n - 1))[:topk]
            B[i, idx] = A_dir[i, idx]
        A_dir = B

    G = nx.from_numpy_array(A_dir, create_using=nx.DiGraph)
    pr = nx.pagerank(G, alpha=alpha, weight="weight")
    pagerank = np.array([pr[i] for i in range(n)], dtype=np.float64)

    nodes = pd.DataFrame({"Specialty": specialties, "pagerank_w": pagerank})
    edges = []
    for i, src in enumerate(specialties):
        for j, dst in enumerate(specialties):
            w = float(A_dir[i, j])
            if w > 0:
                edges.append({"source": src, "target": dst, "weight": w, "partial_r": float(R[i, j])})
    edge_df = pd.DataFrame(edges)
    return nodes, edge_df


def main() -> int:
    p = argparse.ArgumentParser(description="Build specialty PageRank from pre-lockdown referrals")
    p.add_argument("--panel", type=Path, default=OUT_DIR / "panel_ccg_specialty_week.csv")
    p.add_argument("--network-start", default="2019-10-07")
    p.add_argument("--network-end", default="2020-03-16")
    p.add_argument("--min-abs-r", type=float, default=0.05)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--out-nodes", type=Path, default=OUT_DIR / "specialty_pagerank.csv")
    p.add_argument("--out-edges", type=Path, default=OUT_DIR / "specialty_network_edges.csv")
    args = p.parse_args()

    panel = pd.read_csv(args.panel, parse_dates=["week_start"])
    nodes, edges = build_specialty_network(
        panel,
        pd.Timestamp(args.network_start),
        pd.Timestamp(args.network_end),
        min_abs_r=args.min_abs_r,
        topk=args.topk,
    )
    args.out_nodes.parent.mkdir(parents=True, exist_ok=True)
    nodes.sort_values("pagerank_w", ascending=False).to_csv(args.out_nodes, index=False, encoding="utf-8-sig")
    edges.to_csv(args.out_edges, index=False, encoding="utf-8-sig")
    print(f"wrote: {args.out_nodes}  (n={len(nodes)})")
    print(f"wrote: {args.out_edges}  (edges={len(edges)})")
    print(nodes.nlargest(8, "pagerank_w")[["Specialty", "pagerank_w"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
