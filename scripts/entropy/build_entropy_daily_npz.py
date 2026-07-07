#!/usr/bin/env python3
"""
Build daily Shannon entropy sequences for GNN-based entropy forecasting:
  data: (T, N, 1) where
    T: consecutive calendar days
    N: department nodes (order from processed_atc1/dept_index.json)

Entropy (per day, per department):
  p_k = drug share; H = -sum(p_k * log p_k)

Low-volume filter (weekly):
  Aggregate daily volume to dept-week totals; use the 10th percentile as threshold q10.
  Keep only days in weeks with week_total >= q10; other days get entropy=0 and mask=0.

Outputs:
- ASTGCRN-master/data/ENTROPY_DAILY/ENTROPY_DAILY.npz  (data: float32)
- ASTGCRN-master/data/ENTROPY_DAILY/mask.npy          (T,N) 1=valid 0=filtered
- ASTGCRN-master/data/ENTROPY_DAILY/meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_dept_order(dept_index_json: Path) -> list[str]:
    dept_to_i = json.loads(dept_index_json.read_text(encoding="utf-8"))
    return [d for d, _i in sorted(dept_to_i.items(), key=lambda kv: kv[1])]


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
    df = df[df["用量"] > 0]
    return df


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Build ENTROPY_DAILY dataset npz")
    p.add_argument("--usage-long", type=Path, default=root / "processed" / "usage_long.csv.gz")
    p.add_argument("--dept-index", type=Path, default=root / "processed_atc1" / "dept_index.json")
    p.add_argument("--start", type=str, default="2023-01-01")
    p.add_argument("--end", type=str, default="2024-08-31")
    p.add_argument("--q", type=float, default=0.10, help="week_total quantile threshold for filtering (default 10%)")
    p.add_argument("--out-dataset", type=str, default="ENTROPY_DAILY")
    args = p.parse_args()

    start = pd.Timestamp(args.start).normalize()
    end = pd.Timestamp(args.end).normalize()
    dates = pd.date_range(start, end, freq="D")
    date_index = {pd.Timestamp(d).normalize(): i for i, d in enumerate(dates)}

    dept_order = _load_dept_order(args.dept_index)
    dept_index = {d: i for i, d in enumerate(dept_order)}

    df = _read_usage_long(args.usage_long)
    df = df[df["日期"].between(dates.min(), dates.max())]
    df = df[df["科室"].isin(dept_index.keys())]

    # day aggregation to (date, dept, drug)
    g = df.groupby(["日期", "科室", "材料编号"], observed=True, sort=False)["用量"].sum().reset_index()

    # entropy per (date, dept)
    # total per (date,dept)
    totals = g.groupby(["日期", "科室"], observed=True, sort=False)["用量"].sum().reset_index().rename(columns={"用量": "day_total"})
    g = g.merge(totals, on=["日期", "科室"], how="left")
    p_share = (g["用量"] / g["day_total"]).astype(float)
    g["entropy_term"] = -(p_share * np.log(p_share.clip(lower=1e-12)))
    ent = g.groupby(["日期", "科室"], observed=True, sort=False)[["entropy_term", "day_total"]].sum().reset_index()
    ent = ent.rename(columns={"entropy_term": "entropy"})

    # compute week_total for filtering
    ent["week_start"] = pd.to_datetime(ent["日期"]).dt.to_period("W").dt.start_time
    wk = ent.groupby(["科室", "week_start"], observed=True, sort=False)["day_total"].sum().reset_index().rename(columns={"day_total": "week_total"})
    q = float(args.q)
    if not (0.0 < q < 1.0):
        raise SystemExit("--q must be in (0, 1)")
    thr = float(wk["week_total"].quantile(q))
    wk["keep_week"] = (wk["week_total"] >= thr).astype(int)
    ent = ent.merge(wk[["科室", "week_start", "keep_week"]], on=["科室", "week_start"], how="left")
    ent["keep_week"] = ent["keep_week"].fillna(0).astype(int)

    # build dense arrays
    T = len(dates)
    N = len(dept_order)
    data = np.zeros((T, N, 1), dtype=np.float32)
    mask = np.zeros((T, N), dtype=np.int8)
    for row in ent.itertuples(index=False):
        t = date_index[pd.Timestamp(row.日期).normalize()]
        n = dept_index[str(row.科室)]
        if int(row.keep_week) == 1:
            data[t, n, 0] = float(row.entropy)
            mask[t, n] = 1

    out_root = root / "ASTGCRN-master" / "data" / args.out_dataset
    out_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_root / f"{args.out_dataset}.npz", data=data)
    np.save(out_root / "mask.npy", mask)
    (out_root / f"{args.out_dataset}.csv").write_text("from,to,cost\n", encoding="utf-8")
    meta = {
        "dataset": args.out_dataset,
        "window": {"start": str(dates.min().date()), "end": str(dates.max().date())},
        "shape_T_N_D": [int(data.shape[0]), int(data.shape[1]), int(data.shape[2])],
        "q": q,
        "week_total_threshold": thr,
        "notes": "entropy computed from full drug distribution; days in low-volume weeks are masked out (entropy=0, mask=0)",
    }
    (out_root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote: {out_root} shape={tuple(data.shape)} thr={thr:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

