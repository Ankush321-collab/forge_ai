# ForgeAI Development Guide

## Architecture & Module Map

- `forgeai/config.py` — YAML + `.env` configuration (`ForgeAIConfig`, `RetrievalConfig`, `BudgetConfig`).
- `forgeai/llm.py` — Provider-agnostic `LLMProvider` (`GeminiProvider` with primary/backup key failover, `OllamaProvider`, `MockLLMProvider`) and thread-safe `BudgetTracker`.
- `forgeai/schemas/` — Versioned Pydantic v2 contracts (`1.0`).
- `forgeai/documents/` — Extraction (`PyMuPDF`, `python-docx`, `pandas`, MD/TXT), warning detection (`duplicate`, `empty`, `corrupt`, `unsupported`, `scanned_no_text`), overlapping chunker, and hybrid BM25 + dense cosine `HybridRetriever`.
- `forgeai/intake/` — Intake interviewer with hard 5-question cap and unattended assumption logging.
- `forgeai/grounding/` — Source Groundability Guard (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`, `OUT_OF_SCOPE`).
- `forgeai/registry/` — Sandboxed tool registry (`csv_lookup`, `calculator`, `current_date`, `weather_lookup`) enforcing `ToolPolicyError` for disabled tools.
- `forgeai/generator/` — Declarative YAML generator and prompt linter.
- `forgeai/runner/` — `GenericAgentRunner` with single-retry JSON contract enforcement and prompt-injection framing.
- `forgeai/evals/` — Auto-generated 20+ case evaluation suite with chunk-level fact validation and deduplication.
- `forgeai/judge/` — Hybrid judge with position-bias randomization, distinct judge model/prompt, verbosity-neutral scoring, citation verification, and input sanitization.
- `forgeai/optimizer/` — Failure classifier across 11 taxonomy labels and targeted patcher (<= 3 iterations).
- `forgeai/reporting/` — Honest Markdown + JSON final reporting.

## Running Tests

- Offline suite (CI default): `pytest -m "not live"`
- Live Gemini API smoke test: `pytest -m live`
- Lint & type check: `ruff check forgeai tests && mypy forgeai`
