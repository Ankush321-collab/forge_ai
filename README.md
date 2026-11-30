# ForgeAI — The Agent That Builds Agents

**ForgeAI** is an autonomous, source-grounded **agent factory**. Instead of hand-crafting prompts, retrieval tuning, tool bindings, and test suites, you supply a **one-paragraph brief** and a **folder of documents** (`.pdf`, `.docx`, `.csv`, `.md`, `.txt`, `.html`, `.json`, `.xlsx`). ForgeAI builds, tests, diagnoses, patches, and ships a production-ready agent backed by an honest quality report.

---

## How ForgeAI Works

```mermaid
flowchart LR
    A["One-Paragraph Brief + Documents"] --> B["1. Ingest & Hybrid Index"]
    B --> C["2. Intake Interview (<=5 Qs)"]
    C --> D["3. Groundability Guard"]
    D --> E["4. Agent Generator + Tool Selection"]
    E --> F["5. Auto-Eval Generator (Train / Holdout)"]
    F --> G["6. Hybrid Judge"]
    G --> H{"Failures?"}
    H -- Yes --> I["7. Critic-Optimizer (<=3 Iters + Rollback)"]
    I --> G
    H -- No / Budget --> J["Agent YAML + Honest Final Report + Chat UI"]
```

1. **Corpus Ingestion & Hybrid Indexing** — Extracts PDFs, Word docs, CSVs, Markdown, text, HTML, JSON, and spreadsheets with page/section/row provenance (`chunk_manifest.json`, `source_inventory.json`).
2. **Intake Interviewer** — Extracts structured requirements (scope, audience, tone, must-answer topics, must-refuse rules) and supports interactive clarification (up to 5 questions).
3. **Groundability Guard** — Checks requested capabilities against retrieved source chunks before building. Unsupported claims are flagged in `groundability_report.json` and converted into mandatory refusal rules so the agent never hallucinates missing facts.
4. **Selective Agent Generator** — Synthesizes a linted, declarative `agent_definition.yaml` with retrieval parameters, a strict JSON output contract (`answer`, `citations`, `confidence`, `refusal_reason`, `tool_evidence`), and **only justified tools** from the registry (`csv_lookup`, `calculator`, `current_date`, `weather_lookup`).
5. **Auto-Generated Evaluation Set** — Creates 20–30+ document-derived test cases across 6 categories (`answerable_single_source`, `answerable_multi_source`, `ambiguous`, `out_of_scope`, `adversarial_unsupported`, `exception_date_conflict`) with stratified `train` and unseen `holdout` splits.
6. **Hybrid Judge** — Combines deterministic checks (schema contract, citation validity, numeric/value matching, tool discipline) with bias-defended LLM grading (pointwise scoring, distinct judge model, untrusted-data prompt-injection wrapping).
7. **Critic–Optimizer Loop & Honest Reporting** — Classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`), applies targeted patches for up to 3 iterations with automatic rollback on regression, evaluates once on the unseen `holdout` split, and writes `final_report.md` and `final_report.json`.

---

## UI Walkthrough & Screenshots

### 1. Building an Agent (`Build Agent (Factory)`)
Enter a one-paragraph brief, choose a server directory or drag-and-drop upload files, select a provider (`gemini`, `ollama`, or `mock`), and launch the factory.

![ForgeAI Build Agent Factory UI](docs/screenshots/01_build_agent_factory.png)

---

### 2. Live Pipeline Logs (`macOS Terminal Console`)
Watch every factory phase and runner trace stream live in a macOS-styled terminal (`● LIVE` / `● COMPLETE`), filter events by stage or failure, and download `logs/events.jsonl`.

![ForgeAI Live Pipeline Logs Mac Terminal](docs/screenshots/02_mac_terminal_logs.png)

---

### 3. Chatting with Any Generated Agent (`Chat with Generated Agent`)
Load any generated `agent_definition.yaml` in the generic chat runner to verify grounded answers, source chunk citations, tool execution evidence, confidence scores, and clean refusals.

![ForgeAI Chat with Generated Agent](docs/screenshots/03_chat_with_agent.png)

---

### 4. Honest Quality Report & Committed Demos (`Inspect Committed Demos`)
Inspect per-category train and unseen holdout scores, groundability gaps, tool selection rationales, iteration deltas, and demo logs side by side.

![ForgeAI Inspect Committed Demos Report](docs/screenshots/04_committed_demos.png)

---

## Built-In Safeguards

| Capability | How ForgeAI Enforces It |
|---|---|
| **Anti-Hallucination** | `Groundability Guard` checks every requirement against indexed chunks and forces out-of-scope asks into refusal rules. |
| **Tool Discipline** | Registry tools (`csv_lookup`, `calculator`, `current_date`, `weather_lookup`) are attached only when corpus + brief signals justify them. |
| **Judge Defenses** | Pointwise evaluation prevents position bias; separate judge model + sanitized untrusted chunk wrappers resist self-preference, verbosity, and prompt-injection attacks. |
| **Safe Optimization** | Targeted diffs only (no full prompt regeneration), max 3 iterations, and automatic rollback if a patch degrades mean score or breaks previously passing cases. |
| **API Resilience** | Ordered Gemini key failover (`GEMINI_API_KEY` → `GEMINI_API_KEY_BACKUP` → `GEMINI_API_KEY_BACKUP2`) with per-key/endpoint cooldowns, or offline execution via Ollama. |

---

## Quickstart

### 1. Install Dependencies

**Windows (PowerShell):**
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev,ui]"
Copy-Item .env.example .env
```

**macOS / Linux (Bash):**
```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,ui]"
cp .env.example .env
```

### 2. Configure Provider Keys (`.env`)

Add your Gemini key(s) to `.env` (backup keys are optional and activate automatically on quota/rate-limit errors):

```env
GEMINI_API_KEY=your_primary_key
GEMINI_API_KEY_BACKUP=your_backup_key_1
GEMINI_API_KEY_BACKUP2=your_backup_key_2
```

*(To run completely locally on an open model instead, configure Ollama and pass `--config ./configs/ollama.yaml`.)*

### 3. Launch the Web UI

```bash
streamlit run streamlit_app.py
```

### 4. Run via CLI

**Build an agent unattended:**
```bash
forgeai build \
  --brief ./demos/ship_spares/brief.md \
  --documents ./demos/ship_spares/documents \
  --output ./runs/ship_spares_run \
  --mode unattended \
  --max-questions 5 \
  --max-iterations 3 \
  --budget-config ./configs/review_budget.yaml
```

**Chat with any generated agent:**
```bash
forgeai chat --agent ./demos/hr_policy/agent_definition.yaml
forgeai chat --agent ./demos/ship_spares/agent_definition.yaml -q "What is the stock and approval rule for SP-105?"
```

---

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (`requirements.txt` and `streamlit_app.py` are already included at the repo root).
2. In **Streamlit Community Cloud -> New app**, select your repository, branch (`master`), and main file `streamlit_app.py`.
3. Under **App Settings -> Secrets**, paste your API keys in TOML format:
   ```toml
   GEMINI_API_KEY = "..."
   GEMINI_API_KEY_BACKUP = "..."
   GEMINI_API_KEY_BACKUP2 = "..."
   ```
4. Use `gemini` or `mock` as the provider on cloud deployments (`ollama` requires a local daemon).

---

## Committed End-to-End Demonstrations

| Demo | Domain & Corpus | Selected Tools | Train Score | Holdout Score | Report |
|---|---|---|---|---|---|
| **Demo A** | Shore-Staff HR Policy (PDF + MD) | `none` | `0.9805` | `0.8930` | [hr_policy/final_report.md](demos/hr_policy/final_report.md) |
| **Demo B** | Ship-Spares Procurement (CSV + PDF) | `csv_lookup` | `0.9161` | `0.8676` | [ship_spares/final_report.md](demos/ship_spares/final_report.md) |

---

## Repository Layout

```text
forge_ai/
├── streamlit_app.py        # Streamlit Cloud entrypoint
├── requirements.txt        # Cloud deployment dependencies (-e . + streamlit)
├── configs/                # Default, Ollama, and review budget YAML presets
├── prompts/                # Prompts for intake, grounding, generator, evals, judge, optimizer
├── demos/                  # Committed full-artifact demonstration runs (hr_policy, ship_spares)
├── docs/screenshots/       # Web UI screenshots used in README
├── forgeai/                # Core Python package (ingest, intake, grounding, generator, evals, judge, optimizer, runner, ui)
└── tests/                  # Unit, contract, phased, adversarial, and integration tests
```

## Verification

```bash
ruff check forgeai streamlit_app.py tests scripts
mypy forgeai streamlit_app.py
pytest -m "not live"
```
