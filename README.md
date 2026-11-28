# ForgeAI — Unattended Agent Factory

ForgeAI is an unattended, source-grounded **agent factory**. Given a short brief and an unfamiliar document folder (`.pdf`, `.docx`, `.csv`, `.md`, `.txt`), it:

1. Extracts, inventories, chunks, and indexes the corpus with page/section/row traceability and explicit extraction warnings.
2. Interviews/extracts structured requirements (<= 5 clarifying questions; non-blocking assumptions in unattended mode).
3. Verifies every capability claim against real retrieved chunks (**Groundability Guard**) and converts unsupported asks into mandatory refusal rules.
4. Generates a linted, declarative `agent_definition.yaml` and attaches only justified tools from an explicit registry (`csv_lookup`, `calculator`, `current_date`, `weather_lookup`).
5. Auto-generates and validates 20+ document-derived evaluation cases across 6 categories.
6. Evaluates via a **Hybrid Judge** (deterministic schema/citation/tool checks + bias-defended LLM judge).
7. Runs an auditable **Targeted Optimizer** (<= 3 iterations) referencing failed `case_id`s and stopping on budget or non-improvement.
8. Emits an honest `final_report.md` and `final_report.json` disclosing unresolved failures and eval limitations.

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
cp .env.example .env  # Add your GEMINI_API_KEY or configure Ollama
```

### Build an Agent (Unattended)

```bash
forgeai build \
  --brief ./demos/ship_spares/brief.md \
  --documents ./demos/ship_spares/documents \
  --output ./runs/review_run \
  --mode unattended \
  --max-questions 5 \
  --max-iterations 3 \
  --budget-config ./configs/review_budget.yaml
```

### Chat with Any Generated Agent

```bash
forgeai chat --agent ./demos/hr_policy/agent_definition.yaml
forgeai chat --agent ./demos/ship_spares/agent_definition.yaml -q "What is the stock and approval rule for SP-105?"
```

## Committed Demonstrations

- [Demo A: Shore-Staff HR Policy Assistant](demos/hr_policy/final_report.md) (`tools: []`)
- [Demo B: Ship-Spares Procurement Assistant](demos/ship_spares/final_report.md) (`tools: [csv_lookup]`)

## Verification

```bash
ruff check forgeai tests
mypy forgeai
pytest -m "not live"
```
