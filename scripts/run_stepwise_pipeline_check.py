"""Standalone runnable script executing every stepwise pipeline test and phase gate."""

from __future__ import annotations

import subprocess
import sys

STEPS = [
    ("Step 0-11 Phased Gates (Levels 0-11 + Live API)", [sys.executable, "scripts/run_phased_tests.py"]),
    ("Stepwise Hardcoded E2E All-Features Pipeline", [sys.executable, "-m", "pytest", "-v", "tests/phased/test_pipeline_stepwise_e2e.py"]),
    ("Full Unified Pytest Suite", [sys.executable, "-m", "pytest", "-v"]),
]


def main() -> int:
    for label, cmd in STEPS:
        print(f"\n==============================\nRUNNING: {label}\n==============================")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"[FAILED] {label} exited with code {proc.returncode}")
            return proc.returncode
        print(f"[PASSED] {label}")
    print("\nALL STEPWISE PIPELINE CHECKS AND FULL TEST SUITES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
