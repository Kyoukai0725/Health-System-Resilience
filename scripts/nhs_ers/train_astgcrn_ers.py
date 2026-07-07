#!/usr/bin/env python3
"""
ASTGCRN for NHS e-RS: global pre-train on pre-lockdown ASI-rate trajectories,
then compute per-CCG×Specialty×Week prediction residuals (pre/post panels).

Parallel to hospital ENTROPY pipeline:
  - CCG ≈ department group (sample)
  - Specialty ≈ graph node
  - Outcome ≈ ASI rate predictability (residual MAE)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
AST_ROOT = ROOT / "ASTGCRN-master"
DATA_DIR = ROOT / "analysis" / "nhs_ers" / "astgcrn"
OUT_DIR = ROOT / "analysis" / "nhs_ers"

if str(AST_ROOT) not in sys.path:
    sys.path.insert(0, str(AST_ROOT))

from models.ASTGCRN import ASTGCRN  # noqa: E402


class PreWindowDataset(Dataset):
    """Sliding windows on pre-lockdown weeks for each CCG."""

    def __init__(self, X_norm: np.ndarray, pre_end: int, lag: int, horizon: int):
        self.items: list[tuple[int, int]] = []
        n_ccg, _, _ = X_norm.shape
        max_start = pre_end - lag - horizon
        if max_start < 0:
            raise ValueError(f"Not enough pre weeks ({pre_end}) for lag={lag}, horizon={horizon}")
        for ci in range(n_ccg):
            for start in range(max_start + 1):
                self.items.append((ci, start))
        self.X_norm = X_norm
        self.lag = lag
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ci, start = self.items[idx]
        x = self.X_norm[ci, start : start + self.lag]
        y = self.X_norm[ci, start + self.lag : start + self.lag + self.horizon]
        return (
            torch.from_numpy(x).unsqueeze(-1).float(),
            torch.from_numpy(y).float(),
            ci,
            start + self.lag,
        )


class AllWindowDataset(Dataset):
    """All valid sliding windows (for residual inference)."""

    def __init__(self, X_norm: np.ndarray, mask: np.ndarray, lag: int, horizon: int):
        self.items: list[tuple[int, int]] = []
        n_ccg, n_weeks, _ = X_norm.shape
        max_start = n_weeks - lag - horizon
        for ci in range(n_ccg):
            for start in range(max_start + 1):
                target_mask = mask[ci, start + lag : start + lag + horizon]
                if target_mask.sum() == 0:
                    continue
                self.items.append((ci, start))
        self.X_norm = X_norm
        self.lag = lag
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ci, start = self.items[idx]
        x = self.X_norm[ci, start : start + self.lag]
        y = self.X_norm[ci, start + self.lag : start + self.lag + self.horizon]
        return (
            torch.from_numpy(x).unsqueeze(-1).float(),
            torch.from_numpy(y).float(),
            ci,
            start + self.lag,
        )


def build_model(num_nodes: int, lag: int, horizon: int, embed_dim: int, rnn_units: int, device: torch.device):
    class ModelArgs:
        pass

    a = ModelArgs()
    a.num_nodes = num_nodes
    a.input_dim = 1
    a.output_dim = 1
    a.horizon = horizon
    a.embed_dim = embed_dim
    a.rnn_units = rnn_units
    a.num_layers = 1
    a.cheb_k = 2
    a.device = device
    a.default_graph = True
    return ASTGCRN(a), a


def train_model(
    model: ASTGCRN,
    train_ld: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
    ckpt_path: Path,
) -> ASTGCRN:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = nn.L1Loss()
    best_loss = float("inf")
    patience_cnt = 0

    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        for x, y, _, _ in train_ld:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            pred = model(x, None)[:, :, :, 0]
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        avg = total / max(count, 1)
        scheduler.step(avg)
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), ckpt_path)
            patience_cnt = 0
        else:
            patience_cnt += 1
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | loss={avg:.4f} | best={best_loss:.4f}")
        if patience_cnt >= patience:
            print(f"  Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    print(f"  Best train loss: {best_loss:.4f}")
    return model


def compute_residual_panels(
    model: ASTGCRN,
    X_raw: np.ndarray,
    X_norm: np.ndarray,
    mask: np.ndarray,
    infer_ds: AllWindowDataset,
    device: torch.device,
    mean: np.ndarray,
    std: np.ndarray,
    ccg_codes: list[str],
    specialties: list[str],
    weeks: list[str],
    lockdown_week: str,
    batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    infer_ld = DataLoader(infer_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    lockdown_ts = pd.Timestamp(lockdown_week)

    # accumulate per (ccg, specialty, week_start)
    acc: dict[tuple[int, int, int], list[float]] = {}
    y_acc: dict[tuple[int, int, int], list[float]] = {}

    model.eval()
    with torch.no_grad():
        for x, y, ci_b, start_b in infer_ld:
            x = x.to(device)
            pred_norm = model(x, None)[:, :, :, 0].cpu().numpy()
            y_norm = y.numpy()
            pred_raw = pred_norm * std + mean
            y_raw = y_norm * std + mean
            abs_err = np.abs(pred_raw - y_raw)

            bsz = x.size(0)
            ci_arr = ci_b.numpy() if torch.is_tensor(ci_b) else np.asarray(ci_b)
            start_arr = start_b.numpy() if torch.is_tensor(start_b) else np.asarray(start_b)

            for b in range(bsz):
                ci = int(ci_arr[b])
                ws = int(start_arr[b])
                for h in range(abs_err.shape[1]):
                    wi = ws + h
                    if wi >= len(weeks):
                        continue
                    for si in range(abs_err.shape[2]):
                        if mask[ci, wi, si] == 0:
                            continue
                        key = (ci, si, wi)
                        acc.setdefault(key, []).append(float(abs_err[b, h, si]))
                        y_acc.setdefault(key, []).append(float(y_raw[b, h, si]))

    rows = []
    for (ci, si, wi), errs in acc.items():
        rows.append(
            {
                "CCG_Code": ccg_codes[ci],
                "Specialty": specialties[si],
                "week_start": weeks[wi],
                "residual_mae": float(np.mean(errs)),
                "y_mean": float(np.mean(y_acc[(ci, si, wi)])),
                "entity_id": f"{ccg_codes[ci]}|{specialties[si]}",
            }
        )
    panel = pd.DataFrame(rows)
    panel["week_start"] = pd.to_datetime(panel["week_start"])

    pre = panel[panel["week_start"] < lockdown_ts].copy()
    post = panel[panel["week_start"] >= lockdown_ts].copy()
    return pre, post


def main() -> int:
    p = argparse.ArgumentParser(description="Train ASTGCRN on NHS e-RS and build residual panels")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--lag", type=int, default=8)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--embed-dim", type=int, default=10)
    p.add_argument("--rnn-units", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tensor = np.load(args.data_dir / "ers_tensor.npy").astype(np.float32)
    mask = np.load(args.data_dir / "ers_mask.npy")
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    spec_to_i = json.loads((args.data_dir / "specialty_index.json").read_text(encoding="utf-8"))
    specialties = [s for s, _ in sorted(spec_to_i.items(), key=lambda kv: kv[1])]
    ccg_df = pd.read_csv(args.data_dir / "ccg_index.csv")
    ccg_codes = ccg_df.sort_values("ccg_idx")["ccg_code"].astype(str).tolist()
    weeks = meta["weeks"]
    lockdown_week = meta["lockdown_week"]
    n_pre = int(meta["n_pre_weeks"])

    n_ccg, n_weeks, n_spec = tensor.shape
    print(f"Tensor: {n_ccg} CCGs × {n_weeks} weeks × {n_spec} specialties")

    pre_mask_t = np.zeros(n_weeks, dtype=bool)
    pre_mask_t[:n_pre] = True
    pre_vals = tensor[:, pre_mask_t]
    pre_active = pre_vals[mask[:, pre_mask_t] > 0]
    g_mean = float(pre_active.mean()) if pre_active.size else 0.0
    g_std = float(pre_active.std()) if pre_active.size and float(pre_active.std()) > 0 else 1.0
    X_norm = (tensor - g_mean) / g_std
    print(f"Normalizer (pre-lockdown active cells): mean={g_mean:.4f}, std={g_std:.4f}")

    train_ds = PreWindowDataset(X_norm, n_pre, args.lag, args.horizon)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    print(f"Pre-lockdown training windows: {len(train_ds)}")

    ckpt_path = args.out_dir / "astgcrn_ers_best.pt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, _ = build_model(n_spec, args.lag, args.horizon, args.embed_dim, args.rnn_units, device)
    model = model.to(device)

    print("\n=== Training Global ASTGCRN (pre-lockdown) ===")
    model = train_model(model, train_ld, device, args.epochs, args.lr, args.patience, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    infer_ds = AllWindowDataset(X_norm, mask, args.lag, args.horizon)
    print(f"\n=== Inference windows: {len(infer_ds)} ===")
    pre_panel, post_panel = compute_residual_panels(
        model,
        tensor,
        X_norm,
        mask,
        infer_ds,
        device,
        np.array(g_mean),
        np.array(g_std),
        ccg_codes,
        specialties,
        weeks,
        lockdown_week,
        args.batch_size,
    )

    pre_path = args.out_dir / "panel_asi_residual_week_pre.csv"
    post_path = args.out_dir / "panel_asi_residual_week_post.csv"
    pre_panel.to_csv(pre_path, index=False, encoding="utf-8-sig")
    post_panel.to_csv(post_path, index=False, encoding="utf-8-sig")
    print(f"wrote: {pre_path}  rows={len(pre_panel)}")
    print(f"wrote: {post_path}  rows={len(post_panel)}")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
