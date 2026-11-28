"""Phase-gated test runner: executes Levels 0 through 11 sequentially, halting on any failure."""

from __future__ import annotations

import subprocess
import sys

GATES = [
    ("Level 0 — Foundation & Contracts", ["tests/contract/test_schemas.py", "tests/unit/test_phase0_foundation.py", "tests/phased/test_all_levels_gated.py", "-k", "test_level0 or test_valid or test_requirements or test_supported or test_eval_case or test_agent or test_config or test_isolated or test_cli or test_budget"]),
    ("Level 1 — Extraction, Formats & Retrieval", ["tests/unit/test_phase1_documents.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase1 or test_lexical or test_cli_index or test_level1"]),
    ("Level 2 — Intake Interviewer & JSON Retry", ["tests/unit/test_phase2_3_4.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase2 or test_level2"]),
    ("Level 3 — Groundability Guard", ["tests/unit/test_phase2_3_4.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase3 or test_level3"]),
    ("Level 4 — Tool Registry, Generator & Linter", ["tests/unit/test_phase2_3_4.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase4 or test_level4"]),
    ("Level 5 — Generic Runner & Tool Execution", ["tests/unit/test_phase5_6_runner_evals.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase5 or test_level5"]),
    ("Level 6 — Eval Set, Expected Values & Holdout Split", ["tests/unit/test_phase5_6_runner_evals.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase6 or test_level6"]),
    ("Level 7 — Hybrid Judge & Adversarial Defenses", ["tests/adversarial/test_phase7_8_9_judge_opt_report.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase7 or test_level7"]),
    ("Level 8 — Critic & Regression Rollback", ["tests/adversarial/test_phase7_8_9_judge_opt_report.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase8 or test_level8"]),
    ("Level 9 — Honest Reporting & Budgets", ["tests/adversarial/test_phase7_8_9_judge_opt_report.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase8 or test_level9"]),
    ("Level 10 — Committed Demos & Tool Divergence", ["tests/integration/test_phase10_and_11.py", "tests/phased/test_all_levels_gated.py", "-k", "test_phase10 or test_level10"]),
    ("Level 11 — Unseen Rehearsal & End-to-End Integration", ["tests/integration/test_full_factory_pipeline.py", "tests/integration/test_phase10_and_11.py", "tests/phased/test_all_levels_gated.py", "-k", "test_end_to_end or test_phase11 or test_level11"]),
    ("Live API Gate — Gemini Generation, Judge & Embeddings", ["tests/integration/test_gemini_live.py"]),
]


def main() -> int:
    python_exe = sys.executable
    for name, pytest_args in GATES:
        print(f"\n=== GATE: {name} ===")
        cmd = [python_exe, "-m", "pytest", "-v", *pytest_args]
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"\n[STOPPED] Gate failed at: {name} (exit code {proc.returncode})")
            return proc.returncode
        print(f"[PASSED] {name} -> advancing to next phase level.")
    print("\nALL PHASE GATES (LEVELS 0-11 + LIVE API) PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
