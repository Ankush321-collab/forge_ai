"""Structured JSONL logging and isolated run workspace helpers."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def generate_run_id(prefix: str = "run") -> str:
    """Create a unique filesystem-safe run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:6]
    return f"{prefix}_{stamp}_{short_uid}"


@dataclass(frozen=True)
class RunPaths:
    """Standardized artifact directory layout for a factory run."""

    root: Path
    logs_dir: Path
    index_dir: Path
    iterations_dir: Path
    log_file: Path


def init_run_directories(output_dir: Path, run_id: str | None = None) -> tuple[str, RunPaths]:
    """Initialize an isolated run folder and return (run_id, RunPaths)."""
    resolved_id = run_id or generate_run_id()
    root = output_dir / resolved_id
    logs_dir = root / "logs"
    index_dir = root / "index"
    iterations_dir = root / "iterations"

    for directory in (root, logs_dir, index_dir, iterations_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return resolved_id, RunPaths(
        root=root,
        logs_dir=logs_dir,
        index_dir=index_dir,
        iterations_dir=iterations_dir,
        log_file=logs_dir / "events.jsonl",
    )


class RunLogger:
    """Append-only structured JSONL logger scoped to a run_id."""

    def __init__(
        self,
        run_id: str,
        log_file: Path,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.run_id = run_id
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._on_event = on_event

    def log(
        self,
        stage: str,
        event: str,
        iteration: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Write one structured JSON log line and notify any live listener."""
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "iteration": iteration,
            "stage": stage,
            "event": event,
            "payload": payload or {},
        }
        with self._lock, self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._on_event is not None:
            # Live UI listeners must never interrupt pipeline execution.
            with suppress(Exception):
                self._on_event(record)
