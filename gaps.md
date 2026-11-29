# ForgeAI Gap Tracker (Updated)

## Resolved Core & Reliability Items
- **Tool implementations & schemas:** `csv_lookup`, `calculator`, `current_date`, and Open-Meteo `weather_lookup` are implemented in `forgeai/registry/tools.py` with strict argument validation (no `(0, 0)` weather coordinate default) and multi-step tool dispatch in `GenericAgentRunner`.
- **Calibrated thresholds & tool rationale:** `min_evidence_score` defaults to `0.25`; `tool_decisions` records why every tool was attached or omitted using word-boundary/phrase intent signals.
- **Eval schema & strict grounding:** `EvalCase` includes `expected_tools`, `expected_values`, `source_chunk_ids`, and `split` (`train` / `holdout`); validation enforces 6-category minimums, document/topic coverage, real chunk IDs, and strict token/numeric fact matching.
- **Eval anti-overfitting:** Stratified ~25% holdout (`eval_holdout.jsonl`) is never seen by the optimizer; `FinalReport` reports both `optimization_score` and `holdout_score`.
- **Optimizer safety & rollback:** Iteration 0 is baseline (up to 3 optimization iterations = 4 scorecards); automatic rollback triggers on non-improvement (`< min_score_improvement`) or any broken previously-passing case.
- **Stage failure & status gating:** Empty/unreadable corpora, stage errors, linter failures, fallback-only generation, and eval shortfalls set `run_status` to `failed` or `incomplete` instead of falsely reporting success.
- **Portable packaging & resources:** Prompts and default YAML configs are bundled inside `forgeai/resources/` via `importlib.resources`, and CSV tool data is copied into `<run_root>/data/` for relocated run portability.
- **Loader coverage & offline mode:** `.pdf`, `.docx`, `.csv`, `.md`, `.txt`, `.html`, `.json`, `.xlsx` loaders, BM25-only retrieval (`--retrieval-mode bm25`), `--dry-run`, `Makefile`, and `.env.example` are included.

## Remaining / Intentional Design Constraints
- **Product-wide output envelope:** All generated agents return a machine-validated JSON envelope (`answer`, `citations`, `confidence`, `refusal_reason`, `tool_evidence`) while formatting the `answer` text according to `requirements.output_expectations`.
- **Scanned PDFs:** Image-only PDFs are explicitly detected and flagged (`scanned_no_text` warning) rather than OCR'd.
- **Single-model environments:** When `model == judge_model`, self-preference defense relies primarily on deterministic contract, citation-alignment, expected-fact, and expected-value checks.
