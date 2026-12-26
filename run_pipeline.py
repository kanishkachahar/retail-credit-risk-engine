"""
Master End-to-End Pipeline Runner for Retail Credit Risk & Underwriting Engine.

Executes all 7 core modeling stages (01–07) plus 2 post-pipeline reporting/chart
scripts (exposure_analysis.py and make_readme_charts.py) in a single command:
    .venv/bin/python run_pipeline.py
"""

import glob
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    "scripts/01_eda_and_leakage.py",
    "scripts/02_woe_iv_binning.py",
    "scripts/03_logistic_scorecard.py",
    "scripts/04_xgboost_challenger.py",
    "scripts/05_expected_loss_decision.py",
    "scripts/06_psi_csi_monitoring.py",
    "scripts/07_explainability_and_reason_codes.py",
    "scripts/exposure_analysis.py",
    "scripts/make_readme_charts.py",
]


def _build_env() -> dict:
    env = os.environ.copy()
    # On macOS without Homebrew libomp, reuse scikit-learn's bundled OpenMP dylib for XGBoost
    if sys.platform == "darwin" and not Path("/opt/homebrew/opt/libomp/lib/libomp.dylib").exists():
        matches = glob.glob(str(ROOT / ".venv/lib/python*/site-packages/sklearn/.dylibs"))
        if matches:
            existing = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{matches[0]}:{existing}" if existing else matches[0]
    return env


def main() -> None:
    t0 = time.time()
    env = _build_env()
    print("=" * 72)
    print("RUNNING 7 CORE PIPELINE STAGES + 2 REPORTING/CHART SCRIPTS")
    print("=" * 72)

    for script in STAGES:
        s0 = time.time()
        print(f"\n>>> Running {script} ...")
        res = subprocess.run([sys.executable, str(ROOT / script)], env=env, check=False)
        if res.returncode != 0:
            print(f"\n[FAILED] {script} exited with code {res.returncode}")
            sys.exit(res.returncode)
        print(f"<<< Completed {script} in {time.time() - s0:.1f}s")

    print("\n" + "=" * 72)
    print(f"ALL 7 CORE STAGES + 2 REPORTING SCRIPTS COMPLETED in {time.time() - t0:.1f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
