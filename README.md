# ForgeAI — Unattended Agent Factory

ForgeAI is an unattended, source-grounded **agent factory**. Given a short brief and an unfamiliar document folder (`.pdf`, `.docx`, `.csv`, `.md`, `.txt`, `.html`, `.json`, `.xlsx`), it:

1. Extracts, inventories, chunks, and indexes the corpus with page/section/row traceability and explicit extraction warnings.
2. Interviews/extracts structured requirements (<= 5 clarifying questions) and applies interactive user answers directly to revise the structured requirements.
3. Verifies every capability claim against real retrieved chunks (**Groundability Guard**) and converts unsupported asks into mandatory refusal rules (re-running after human edits).
4. Generates a linted, declarative `agent_definition.yaml` with structured JSON output contract (`answer`, `citations`, `confidence`, `refusal_reason`, `tool_evidence`) and attaches only justified tools from an explicit registry (`csv_lookup`, `calculator`, `current_date`, `weather_lookup`).
5. Auto-generates and validates 20–30+ document-derived evaluation cases across 6 categories with stratified `train`/`holdout` splits.
6. Evaluates via a **Hybrid Judge** (deterministic contract/citation/value/tool checks + bias-defended LLM judge).
7. Runs an auditable **Targeted Optimizer** (<= 3 iterations) referencing failed `train` `case_id`s with automatic regression rollback.
8. Emits an honest `final_report.md` and `final_report.json` with `run_status` (`ready` | `incomplete` | `failed`), unresolved failures, and eval limitations.

## Quickstart

### Windows (PowerShell)
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
Copy-Item .env.example .env  # Add GEMINI_API_KEY or configure Ollama
```

### Linux / macOS (Bash)
```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env  # Add GEMINI_API_KEY or configure Ollama
```

### Build an Agent (Unattended)

```bash
# Using configured provider (.env / configs/default.yaml)
forgeai build \
  --brief ./demos/ship_spares/brief.md \
  --documents ./demos/ship_spares/documents \
  --output ./runs/review_run \
  --mode unattended \
  --max-questions 5 \
  --max-iterations 3 \
  --budget-config ./configs/review_budget.yaml

# Using local Ollama open model
forgeai build --config ./configs/ollama.yaml --brief ./incoming/brief.txt --documents ./incoming/documents --output ./runs/ollama_run --mode unattended
```

### Chat with Any Generated Agent

```bash
forgeai chat --agent ./demos/hr_policy/agent_definition.yaml
forgeai chat --agent ./demos/ship_spares/agent_definition.yaml -q "What is the stock and approval rule for SP-105?"
```

### Optional Web UI

```bash
pip install -e ".[ui]"
streamlit run forgeai/ui.py
```

## Committed Demonstrations

- [Demo A: Shore-Staff HR Policy Assistant](demos/hr_policy/final_report.md) (`tools: []`)
- [Demo B: Ship-Spares Procurement Assistant](demos/ship_spares/final_report.md) (`tools: [csv_lookup]`)

## Verification

```bash
ruff check forgeai tests scripts
mypy forgeai
python scripts/run_phased_tests.py
pytest -m "not live"
```
