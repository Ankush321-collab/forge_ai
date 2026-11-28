"""Unit tests for Phase 0 foundation: config, logging, CLI, and budget tracker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.config import BudgetConfig, load_config
from forgeai.llm import BudgetExhaustedError, BudgetTracker, MockLLMProvider
from forgeai.logging_utils import RunLogger, init_run_directories

runner = CliRunner()


@pytest.mark.unit
def test_config_loads_defaults_and_budget_override() -> None:
    cfg = load_config(
        config_path=Path("configs/default.yaml"),
        budget_config_path=Path("configs/review_budget.yaml"),
    )
    assert cfg.max_iterations == 3
    assert cfg.max_questions == 5
    assert cfg.budget.max_tokens == 300_000
    assert cfg.retrieval.chunk_size == 700


@pytest.mark.unit
def test_isolated_run_folder_and_structured_logs(tmp_path: Path) -> None:
    run_id, paths = init_run_directories(tmp_path, run_id="run_iso_01")
    assert run_id == "run_iso_01"
    assert paths.root.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.index_dir.is_dir()
    assert paths.iterations_dir.is_dir()

    logger = RunLogger(run_id, paths.log_file)
    logger.log("phase0", "smoke_event", iteration=0, payload={"ok": True})
    lines = paths.log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["run_id"] == "run_iso_01"
    assert parsed["iteration"] == 0
    assert parsed["stage"] == "phase0"
    assert parsed["payload"]["ok"] is True


@pytest.mark.unit
def test_cli_help_and_init_run_no_llm(tmp_path: Path) -> None:
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "ForgeAI" in help_res.stdout

    init_res = runner.invoke(app, ["init-run", "--output", str(tmp_path), "--run-id", "cli_test_run"])
    assert init_res.exit_code == 0
    assert (tmp_path / "cli_test_run" / "run_metadata.json").exists()
    assert (tmp_path / "cli_test_run" / "logs" / "events.jsonl").exists()


@pytest.mark.unit
def test_budget_tracker_enforces_call_limit() -> None:
    tracker = BudgetTracker(BudgetConfig(max_llm_calls=1, max_tokens=10_000, max_latency_seconds=60.0))
    provider = MockLLMProvider(tracker=tracker)
    provider.generate("hello")
    with pytest.raises(BudgetExhaustedError):
        provider.generate("second call exceeds max_llm_calls=1")
