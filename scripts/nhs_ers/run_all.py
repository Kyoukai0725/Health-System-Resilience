#!/usr/bin/env python3
"""Run full NHS e-RS pipeline: ASTGCRN main analysis + raw ASI sensitivity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script: str, *extra: str) -> None:
    cmd = [sys.executable, str(HERE / script), *extra]
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> int:
    # Shared data prep
    run("build_panel.py")
    run("build_pagerank_network.py")

    # Main: ASTGCRN residual + DiD
    run("build_astgcrn_tensor.py")
    run("train_astgcrn_ers.py")
    run("run_did_astgcrn.py")

    # Sensitivity: raw ASI rate DiD
    run("run_did_analysis.py")

    # Adaptation mechanism (review.txt)
    run("build_adaptation_metrics.py")
    run("run_adaptation_analysis.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
