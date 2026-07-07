#!/usr/bin/env python3
"""
Build CCG × Specialty × Week panel from NHS e-RS Referrals + ASI CSV files.

Aggregates Priority and Clinic_Type to specialty level.
Outcome: ASI rate = ASIs / Referrals.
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


def load_event_files(
    directory: Path,
    prefix: str,
    value_col: str,
    start: pd.Period,
    end: pd.Period,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for fp in iter_month_files(directory, prefix, start, end):
        df = pd.read_csv(fp, dtype={"CCG_Code": "string", "Specialty": "string"})
        need = {"Week", "CCG_Code", "CCG_Name", "Specialty", value_col}
        missing = need.difference(df.columns)
        if missing:
            raise SystemExit(f"{fp.name} missing columns: {sorted(missing)}")
        df["week_start"] = df["Week"].map(parse_week_start)
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce").fillna(0.0)
        parts.append(df[["week_start", "CCG_Code", "CCG_Name", "Specialty", value_col]])
    if not parts:
        raise SystemExit("No files loaded; check date range.")
    return pd.concat(parts, ignore_index=True)


def aggregate_panel(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return (
        df.groupby(["week_start", "CCG_Code", "CCG_Name", "Specialty"], observed=True, sort=False)[value_col]
        .sum()
        .reset_index()
    )


def build_panel(
    start_month: str = "Oct19",
    end_month: str = "Jun22",
    min_weekly_referrals: float = 1.0,
) -> pd.DataFrame:
    start = month_tag_to_period(start_month)
    end = month_tag_to_period(end_month)

    refs_raw = load_event_files(
        DATA_ROOT / "Referrals_csv_files", "Referrals", "Referrals", start, end
    )
    asi_raw = load_event_files(
        DATA_ROOT / "ASI_csv_files", "ASIs", "ASIs", start, end
    )

    refs = aggregate_panel(refs_raw, "Referrals").rename(columns={"Referrals": "referrals"})
    asis = aggregate_panel(asi_raw, "ASIs").rename(columns={"ASIs": "asis"})

    panel = refs.merge(
        asis,
        on=["week_start", "CCG_Code", "CCG_Name", "Specialty"],
        how="outer",
    )
    panel["referrals"] = panel["referrals"].fillna(0.0)
    panel["asis"] = panel["asis"].fillna(0.0)
    panel["entity_id"] = panel["CCG_Code"].astype(str) + "|" + panel["Specialty"].astype(str)
    panel["asi_rate"] = np.where(panel["referrals"] > 0, panel["asis"] / panel["referrals"], np.nan)

    entity_mean_ref = panel.groupby("entity_id", observed=True)["referrals"].mean()
    keep_entities = entity_mean_ref[entity_mean_ref >= min_weekly_referrals].index
    panel = panel[panel["entity_id"].isin(keep_entities)].copy()
    panel = panel.sort_values(["entity_id", "week_start"]).reset_index(drop=True)
    return panel


def main() -> int:
    p = argparse.ArgumentParser(description="Build NHS e-RS CCG×Specialty weekly panel")
    p.add_argument("--start-month", default="Oct19")
    p.add_argument("--end-month", default="Jun22")
    p.add_argument("--min-weekly-referrals", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=OUT_DIR / "panel_ccg_specialty_week.csv")
    args = p.parse_args()

    panel = build_panel(args.start_month, args.end_month, args.min_weekly_referrals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"wrote: {args.out}")
    print(f"rows={len(panel):,}, entities={panel['entity_id'].nunique():,}, weeks={panel['week_start'].nunique()}")
    print(f"week range: {panel['week_start'].min().date()} – {panel['week_start'].max().date()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
