#!/usr/bin/env python3
"""
Run ENTROPY_DAILY checkpoint inference; build department-week residual panels (pre/post).

Outcome is entropy prediction error (original scale):
- residual_mae: MAE averaged over horizon (B, N)
- y_mean: observed entropy averaged over horizon (B, N)

Split samples into pre/post by date; aggregate by week_start.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _build_panel(
    sample_start_dates: pd.DatetimeIndex,
    per_sample_mae: np.ndarray,
    per_sample_y: np.ndarray,
    dept_order: list[str],
) -> pd.DataFrame:
    # Each row in per_sample_* corresponds to a specific sample start date.
    # Do NOT reconstruct dates by assuming contiguous slicing; callers may pass
    # masked subsets (pre/post) that are no longer contiguous.
    if len(sample_start_dates) != per_sample_mae.shape[0]:
        raise ValueError(
            f"sample_start_dates length mismatch with per_sample_mae batch dimension"
        )
    week_start = pd.to_datetime(sample_start_dates).to_period("W").start_time
    n = per_sample_mae.shape[1]
    rows = []
    for b in range(per_sample_mae.shape[0]):
        ws = week_start[b]
        for j in range(n):
            rows.append((dept_order[j], str(ws.date()), float(per_sample_mae[b, j]), float(per_sample_y[b, j])))
    df = pd.DataFrame(rows, columns=["dept_code", "week_start", "residual_mae", "y_mean"])
    out = df.groupby(["dept_code", "week_start"], observed=True)[["residual_mae", "y_mean"]].mean().reset_index()
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Build entropy residual panels (pre/post)")
    p.add_argument("--checkpoint", type=Path, default=root / "ASTGCRN-master" / "pre-trained" / "ENTROPY_DAILY" / "ASTGCRN" / "1_Infobest_model0.pth")
    p.add_argument("--data-npz", type=Path, default=root / "ASTGCRN-master" / "data" / "ENTROPY_DAILY" / "ENTROPY_DAILY.npz")
    p.add_argument("--meta-json", type=Path, default=root / "ASTGCRN-master" / "data" / "ENTROPY_DAILY" / "meta.json")
    p.add_argument("--config", type=Path, default=root / "ASTGCRN-master" / "config" / "ENTROPY_DAILY_ASTGCRN.conf")
    p.add_argument("--dept-index", type=Path, default=root / "processed_atc1" / "dept_index.json")

    # split windows (by date)
    p.add_argument("--pre-start", type=str, default="2023-07-01")
    p.add_argument("--pre-end", type=str, default="2023-09-30")
    p.add_argument("--post-start", type=str, default="2023-10-01")
    p.add_argument("--post-end", type=str, default="2024-01-01")

    p.add_argument("--out-dir", type=Path, default=root / "analysis" / "did_entropy")
    args = p.parse_args()

    import configparser

    cfg = configparser.ConfigParser()
    cfg.read(args.config)

    class A:
        pass

    a = A()
    a.num_nodes = int(cfg["data"]["num_nodes"])
    a.input_dim = int(cfg["model"]["input_dim"])
    a.output_dim = int(cfg["model"]["output_dim"])
    a.embed_dim = int(cfg["model"]["embed_dim"])
    a.rnn_units = int(cfg["model"]["rnn_units"])
    a.num_layers = int(cfg["model"]["num_layers"])
    a.cheb_k = int(cfg["model"]["cheb_order"])
    a.horizon = int(cfg["data"]["horizon"])
    a.default_graph = True
    a.device = torch.device("cpu")

    import sys as _sys

    ast_root = (root / "ASTGCRN-master").resolve()
    if str(ast_root) not in _sys.path:
        _sys.path.append(str(ast_root))

    from models.ASTGCRN import ASTGCRN as Network  # type: ignore
    from lib.add_window import Add_Window_Horizon  # type: ignore
    from lib.normalization import StandardScaler  # type: ignore

    data = np.load(args.data_npz)["data"].astype(np.float32)
    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    start = pd.Timestamp(meta["window"]["start"]).normalize()
    end = pd.Timestamp(meta["window"]["end"]).normalize()
    dates = pd.date_range(start, end, freq="D")
    if data.shape[0] != len(dates):
        raise SystemExit("data time dimension T does not match meta window")

    mean = float(data.mean())
    std = float(data.std()) if float(data.std()) != 0.0 else 1.0
    scaler = StandardScaler(mean, std)
    data_norm = scaler.transform(data)

    lag = int(cfg["data"]["lag"])
    X, Y = Add_Window_Horizon(data_norm, window=lag, horizon=a.horizon, single=False)
    X_t = torch.from_numpy(X).float()
    Y_t = torch.from_numpy(Y).float()

    model = Network(a)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        pred = model(X_t, Y_t, teacher_forcing_ratio=0.0)

    pred_inv = scaler.inverse_transform(pred)
    y_inv = scaler.inverse_transform(Y_t)
    abs_err = torch.abs(pred_inv - y_inv)  # B,H,N,1
    per_mae = abs_err.mean(dim=(1, 3)).numpy()  # B,N
    per_y = y_inv.mean(dim=(1, 3)).numpy()  # B,N

    dept_to_i = json.loads(args.dept_index.read_text(encoding="utf-8"))
    dept_order = [d for d, _i in sorted(dept_to_i.items(), key=lambda kv: kv[1])]
    dept_order = dept_order[: per_mae.shape[1]]

    # assign each sample to its start date dates[i+lag]
    sample_start_dates = dates[lag : lag + per_mae.shape[0]]
    sample_start_dates = pd.to_datetime(sample_start_dates).normalize()

    pre_start = pd.Timestamp(args.pre_start).normalize()
    pre_end = pd.Timestamp(args.pre_end).normalize()
    post_start = pd.Timestamp(args.post_start).normalize()
    post_end = pd.Timestamp(args.post_end).normalize()

    pre_mask = (sample_start_dates >= pre_start) & (sample_start_dates <= pre_end)
    post_mask = (sample_start_dates >= post_start) & (sample_start_dates <= post_end)

    pre_panel = _build_panel(sample_start_dates[pre_mask], per_mae[pre_mask], per_y[pre_mask], dept_order)
    post_panel = _build_panel(sample_start_dates[post_mask], per_mae[post_mask], per_y[post_mask], dept_order)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_path = out_dir / "panel_entropy_week_pre.csv"
    post_path = out_dir / "panel_entropy_week_post.csv"
    pre_panel.to_csv(pre_path, index=False, encoding="utf-8-sig")
    post_panel.to_csv(post_path, index=False, encoding="utf-8-sig")
    print(f"wrote: {pre_path} rows={len(pre_panel)}")
    print(f"wrote: {post_path} rows={len(post_panel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

