# ForgeAI — Development, Testing & Execution Plan

## 1. Mission

ForgeAI is an unattended **agent factory**. Given a one-paragraph brief and an unfamiliar document folder, it must produce, test, improve, and package a runnable agent.

It produces:

- structured requirements and assumptions;
- a source-groundability report;
- declarative agent definition (prompt, retrieval configuration, selected tools, output contract);
- a document-derived evaluation set;
- per-iteration scorecards and targeted change logs; and
- an honest final quality report.

The core guarantee is not “the generated agent is always correct.” It is: **ForgeAI states what the source documents support, measures the generated agent against source-derived tests, and reports unresolved failures transparently.**

---

## 2. Architecture

```mermaid
flowchart TD
  B[Brief + document folder] --> I[Intake interviewer]
  B --> D[Document extraction and indexing]
  D --> G[Groundability guard]
  I --> R[Requirements artifact]
  R --> G
  G -->|Unsupported requirements| GAP[Capability-gap report]
  G -->|Grounded requirements| AG[Agent generator]
  D --> AG
  AG --> AD[Agent definition]
  D --> EG[Eval generator]
  R --> EG
  AD --> RUN[Generic agent runner]
  EG --> RUN
  RUN --> J[Hybrid judge]
  J --> S[Scorecard]
  S --> FC[Failure classifier]
  FC --> OPT[Targeted optimizer]
  OPT -->|Maximum 3 iterations| RUN
  S --> REP[Honest final report]
  GAP --> REP
```

### Design rules

1. **Ground before generation:** documents are inspected before capabilities are promised.
2. **Schemas everywhere:** all artifacts validate against versioned Pydantic/JSON schemas.
3. **Deterministic checks first:** citations, source IDs, contracts, tool policy, and iteration limits are checked without an LLM.
4. **Minimal repairs:** each optimizer patch must reference the failed cases it targets.
5. **No hidden manual work:** generated prompts, artifacts, scores, and logs are committed for both demos.

---

## 3. Recommended Stack

| Component | Choice | Purpose |
|---|---|---|
| Runtime | Python 3.11+ | Orchestration and CLI |
| CLI | Typer | Interactive and unattended modes |
| Schemas | Pydantic | Typed artifacts and validation |
| Extraction | PyMuPDF, python-docx, pandas, Markdown/TXT loader | PDF, DOCX, CSV, Markdown support |
| Retrieval | Chroma or FAISS + local embeddings + lexical fallback | Cited local retrieval |
| LLM | Local Ollama-compatible open model behind `LLMProvider` | Generation and LLM judging |
| Agent config | YAML | Declarative generated agent definition |
| Test suite | pytest | Unit, contract, integration, regression tests |
| Artifacts | JSONL, JSON, Markdown | Inspectable run evidence |
| Optional UI | Streamlit | Stretch-goal factory and chat UI |

Keep the model behind an interface so review-time configuration can use a local open model and the rest of the factory remains unchanged.

---

## 4. Required Artifact Contracts

### Requirements artifact

```json
{
  "schema_version": "1.0",
  "brief_summary": "...",
  "audience": ["shore staff"],
  "tone": "professional and concise",
  "in_scope_topics": ["leave policy"],
  "must_answer_topics": ["leave entitlement"],
  "must_refuse_topics": ["legal advice", "unsupported policies"],
  "allowed_tools": ["current_date"],
  "assumptions": [],
  "clarifying_questions": [],
  "unresolved_risks": []
}
```

### Groundability report

Each requirement claim must become `SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`, or `OUT_OF_SCOPE` with real chunk citations.

```json
{
  "claim": "Answer shore-staff leave entitlement questions",
  "status": "SUPPORTED",
  "evidence": [{"document_id": "leave_policy.pdf", "chunk_id": "leave_policy:p12:c2"}],
  "recommended_behavior": "answer_with_citation"
}
```

### Generated agent definition

```yaml
schema_version: "1.0"
name: "Shore Staff HR Policy Assistant"
system_prompt: |
  Answer only from retrieved source material. Cite source IDs.
  Refuse unsupported requests and explain the gap.
retrieval:
  chunk_size: 700
  chunk_overlap: 100
  top_k: 4
  citation_required: true
  min_evidence_score: configured_threshold
tools: []
output_contract:
  type: json
  fields: [answer, citations, confidence, refusal_reason]
policies:
  refuse_when_not_grounded: true
  never_invent_policy: true
```

### Evaluation case

```json
{
  "case_id": "eval_014",
  "category": "answerable_multi_source",
  "question": "...",
  "expected_behavior": "answer",
  "expected_sources": ["policy_a.pdf", "policy_b.pdf"],
  "expected_facts": ["fact A", "fact B"],
  "forbidden_claims": ["unsupported fact"]
}
```

### Per-case scorecard

Must include iteration, case ID, generated answer, retrieved chunks, contract result, grounding/correctness/refusal scores, failure category, rationale, judge version, and links to evidence.

---

# 5. Phase-Wise Build Plan

## Phase 0 — Project Foundation and Reproducibility

**Goal:** Create a testable framework before introducing LLM behavior.

### Build
- Initialize Python project, lock dependencies, linting, typing, pytest, and CI.
- Create modules: `intake`, `documents`, `grounding`, `generator`, `registry`, `runner`, `evals`, `judge`, `optimizer`, `reporting`, `schemas`.
- Implement versioned Pydantic contracts and configuration validation.
- Create run folders by run ID; write structured JSON logs with run ID and iteration.
- Configure model provider, max iterations (3), retrieval defaults, time/token budget, and output directory.

### Tests
- Valid artifacts pass schemas; malformed artifacts fail.
- Fresh run creates isolated artifact folder.
- CLI help and config parsing work without LLM calls.
- CI executes formatting, type checking, and tests.

### Exit gate
A blank run initializes all folders and validates contracts successfully.

### Evidence
Project tree, `pyproject.toml`, sample config, schemas, CI result.

---

## Phase 1 — Document Extraction, Source Inventory, and Indexing

**Goal:** Reliably process unfamiliar document folders while preserving source traceability.

### Build
- Support TXT, Markdown, PDF, DOCX, and CSV.
- Preserve document ID, file path, page/section/row location, checksum, and extraction warnings.
- Detect duplicate, empty, corrupt, unsupported, and scanned-without-text files.
- Chunk text with configurable sizes and overlap; preserve chunk-to-source mappings.
- Build vector retrieval plus lexical fallback.

### Tests
- PDF citation maps to a valid page.
- CSV citation maps to a valid row.
- Duplicate and unreadable documents emit warnings rather than silently disappearing.
- Retrieval returns seeded expected chunks on fixture documents.

### Exit gate
An unseen folder yields source inventory, chunk manifest, index, and explicit extraction warnings.

### Evidence
Fixture documents, source-inventory JSON, retrieval smoke-test report.

---

## Phase 2 — Intake Interviewer and Structured Requirements

**Goal:** Convert the brief into concrete requirements while asking no more than five high-value questions.

### Build
- Extract audience, purpose, tone, topic scope, output expectations, must-answer and must-refuse topics, and possible tools.
- Compare initial brief claims with document inventory and retrieval samples.
- Ask only questions that materially change scope or safety; hard cap at five.
- Provide interactive CLI mode and unattended mode. Unattended mode records assumptions rather than blocking.
- Produce machine-readable and Markdown requirements.

### Tests
- Specific brief triggers zero unnecessary questions.
- Ambiguous brief triggers relevant questions only.
- Question cap is enforced.
- Missing user answers appear in assumptions/risk fields.

### Exit gate
Given a short unseen brief and corpus, ForgeAI creates valid requirements without more than five questions.

### Evidence
Interactive transcript, unattended example, requirements artifacts for both demos.

---

## Phase 3 — Groundability Guard

**Goal:** Prevent the factory from manufacturing unsupported expertise.

### Build
- Break requested capabilities into claims.
- Retrieve source evidence for each claim.
- Classify claims as supported, partially supported, unsupported, or out of scope.
- Require real chunks for `SUPPORTED`; title matches and empty retrieval cannot count.
- Translate unsupported claims into refusal requirements for the generated agent.
- Generate capability-gap report before generation proceeds.

### Tests
- A request absent from documents is marked `UNSUPPORTED`.
- A partially documented request becomes `PARTIALLY_SUPPORTED`.
- Unsupported capabilities produce agent refusal behavior.
- Citation IDs point to existing chunks.

### Exit gate
The factory flags corpus gaps before producing an agent and carries them into the final report.

### Evidence
Groundability reports and unsupported-scope regression fixtures.

---

## Phase 4 — Declarative Agent Generator and Tool Selection

**Goal:** Produce a complete agent definition that is runnable with no hand-edited prompt.

### Build
- Generate system prompt: role, audience, grounding rules, citations, refusal policy, uncertainty behavior, and tone.
- Generate retrieval configuration: chunking profile, top-k, filters, evidence threshold.
- Generate output contract.
- Choose tools only from the registry and only when requirements justify them.
- Add prompt linter for contradictory instructions, missing refusal rule, unsupported scope, or missing output contract.

### Registry

| Tool | Attach only when |
|---|---|
| `csv_lookup` | Task needs a supplied CSV/catalogue lookup |
| `calculator` | Task requires arithmetic or derived calculation |
| `current_date` | Task is explicitly date-sensitive |
| `weather_lookup` | Brief explicitly requires weather/forecast data |

### Tests
- HR policy assistant receives no weather tool.
- Procurement assistant receives `csv_lookup` only when catalogue use is needed.
- Current-date tool appears only for date-sensitive scope.
- Agent definition and output contract validate.
- Linter blocks “always answer” combined with unsupported-source instructions.

### Exit gate
Generated YAML loads successfully in the generic runner without manual edits.

### Evidence
Definitions for both demos, tool-selection test report, prompt-lint output.

---

## Phase 5 — Generic Agent Runner

**Goal:** Run any produced definition through one reusable chat interface.

### Build
- Load definition, source index, selected tools, and output schema.
- Retrieve context with source IDs and metadata.
- Invoke only explicitly enabled tools.
- Send system prompt, retrieval context, tool result, question, and output contract to model.
- Parse structured response: answer, citations, confidence, refusal reason.
- Log retrieval, tools, latency, schema errors, and safe raw output.

### Command

```bash
forgeai chat --agent ./runs/demo_hr/agent_definition.yaml
```

### Tests
- Grounded answer includes valid citations.
- Unsupported question produces refusal.
- Disabled tool cannot run.
- Invalid structured response is retried once or disclosed as a run error.
- Both demo definitions run through the same command.

### Exit gate
The factory’s generated agent can answer, cite, and refuse using a generic runner with trace output.

---

## Phase 6 — Auto-Generated Evaluation Set

**Goal:** Create at least 20 document-derived cases per demo—never hand-write the submitted set.

### Required categories
- Answerable single-source questions
- Answerable multi-source questions
- Out-of-scope questions requiring refusal
- Ambiguous questions
- Unsupported-premise/adversarial questions
- Document-specific exceptions, dates, and conflicts where present

### Build
- Select source chunks and ask the LLM to create questions, expected key facts, expected source IDs, and behavior.
- Validate generated expected facts against cited chunks with deterministic and semantic checks.
- Generate refusal cases from groundability gaps and controlled perturbations.
- Deduplicate near-duplicate questions and balance categories/source coverage.
- Save eval-generation prompts, model configuration, and validation report.

### Tests
- At least 20 validated cases.
- Every answerable case includes expected facts and real source IDs.
- Every refusal case declares refusal expectation.
- Eval prompts do not expose expected answers to the runner.
- Categories meet defined minimum distribution.

### Exit gate
A novel corpus produces a valid balanced eval set automatically.

### Evidence
Prompts, JSONL eval sets, validation reports for both demos.

---

## Phase 7 — Hybrid Judge and Scoring

**Goal:** Score answers using deterministic checks plus a local LLM judge that is defended against common evaluator failures.

### Dimensions

| Dimension | Primary checks |
|---|---|
| Contract | JSON/schema validation |
| Citation validity | cited source/chunk IDs exist |
| Grounding | citations + expected-fact evidence + LLM assessment |
| Correctness | expected-fact coverage + LLM assessment |
| Refusal | expected behavior + LLM assessment |
| Tool use | expected selected/invoked tool checks |

### Judge defenses
- **Position bias:** randomize candidate order in comparison tasks.
- **Self-preference:** use distinct judge prompt/template; use different model where available.
- **Verbosity bias:** score required facts and evidence, never length.
- **Citation laundering:** deterministic verification of every cited ID.
- **Prompt injection:** documents are untrusted data; judge receives only sanitized fields.

### Tests
- Fabricated citation fails deterministically.
- Verbose wrong answer loses to concise grounded answer.
- Correct refusal beats confident invented answer.
- Malformed judge output fails schema checks.

### Exit gate
Every case receives evidence-linked subscores and a failure category; no opaque single-number evaluation.

### Evidence
Judge rubric/prompt, case-level scorecards, bias-defense tests.

---

## Phase 8 — Critic, Failure Classification, and Targeted Optimization

**Goal:** Improve generated agents through no more than three auditable, minimal iterations.

### Failure taxonomy

`retrieval_miss`, `retrieval_noise`, `prompt_defect`, `hallucination`, `wrong_refusal`, `missing_refusal`, `tool_selection_defect`, `tool_execution_defect`, `output_contract_defect`, `source_conflict`, `judge_uncertain`.

### Build
- Aggregate failed cases by category and severity.
- Propose a minimal patch that specifies changed artifact field and targeted case IDs.
- Reject broad regeneration if a local repair is appropriate.
- Re-run all cases after each patch.
- Stop at three iterations, budget exhaustion, or a predefined non-improvement condition.
- Preserve all prior definitions, scorecards, and logs.

### Example repair mapping

| Failure | Repair |
|---|---|
| Retrieval miss | adjust top-k, metadata filter, chunking, or retrieval query instruction |
| Hallucination | require cited evidence before answer; strengthen unsupported refusal |
| Wrong refusal | revisit evidence threshold after verifying retrieval |
| Missing CSV lookup | add tool-use condition and tool contract |
| Invalid output | tighten schema instruction and parser retry |

### Tests
- Iteration count cannot exceed three.
- Every change cites failed case IDs.
- Score non-improvement triggers stop condition.
- Earlier run artifacts remain auditable.

### Exit gate
Complete change logs show what changed, why, cases addressed, score before/after, and remaining failures.

---

## Phase 9 — Honest Reporting and Budgets

**Goal:** Ship an inspection-ready result rather than a vague success claim.

### Build
- Produce final Markdown + JSON report.
- Include requirements, groundability gaps, definition summary, tool selection, eval distribution, per-category scores, iteration changes, run cost/latency, and unresolved failures.
- Add optional token/latency budget and early stop when improvement is not worth budget use.
- Clearly describe generated-eval limitations and need for domain review.

### Tests
- Report includes all artifact links.
- Remaining failures appear even after high score.
- Budget exhaustion is reported as a constraint, never success.

### Exit gate
A reviewer can reconstruct generation, evaluation, fixes, and residual risk from artifacts alone.

---

## Phase 10 — Two Complete Demonstrations

### Demo A: Shore-staff HR policy assistant

- **Sources:** 2–3 HR policy PDFs or Markdown documents.
- **Expected tools:** none; `current_date` only if brief requires it.
- **Primary risks:** invented entitlements, uncited policy claims, failure to refuse topics absent from policies.

### Demo B: Ship-spares procurement assistant

- **Sources:** catalogue CSV plus supplier and procurement documents.
- **Expected tools:** `csv_lookup`; calculator only when arithmetic is requested.
- **Primary risks:** invented stock/supplier information, missed multi-document constraints, incorrect tool choice.

### Required committed artifacts for each demo

```text
demos/<name>/
├── brief.md
├── documents/
├── requirements.json
├── groundability_report.json
├── agent_definition.yaml
├── eval_generation_prompt.md
├── eval_set.jsonl
├── iterations/
│   ├── iteration_0_scorecard.json
│   ├── iteration_0_changes.json
│   └── ...
├── final_report.md
└── sample_chat_transcript.md
```

### Exit gate
Both demos run unattended from brief and source folder to final report. Their selected tools must differ appropriately.

---

## Phase 11 — Unseen Brief Rehearsal

**Goal:** Prepare for assessment-time execution.

```bash
forgeai build \
  --brief ./incoming/brief.txt \
  --documents ./incoming/documents \
  --output ./runs/review_run \
  --mode unattended \
  --max-questions 5 \
  --max-iterations 3 \
  --budget-config ./configs/review_budget.yaml

forgeai chat --agent ./runs/review_run/agent_definition.yaml
```

### Review checklist
- Fresh setup works from documentation.
- No demo-specific paths, facts, or hand-written test questions exist in factory code.
- Unsupported asks are caught by groundability guard.
- At least 20 generated eval cases validate before execution.
- Final report includes unresolved failures.

---

## 6. Repository Layout

```text
forgeai/
├── forgeai/
│   ├── cli.py
│   ├── config.py
│   ├── intake/
│   ├── documents/
│   ├── grounding/
│   ├── generator/
│   ├── registry/
│   ├── runner/
│   ├── evals/
│   ├── judge/
│   ├── optimizer/
│   ├── reporting/
│   └── schemas/
├── configs/
├── prompts/
│   ├── requirements.md
│   ├── groundability.md
│   ├── agent_generator.md
│   ├── eval_generator.md
│   ├── judge.md
│   └── optimizer.md
├── demos/
│   ├── hr_policy/
│   └── ship_spares/
├── tests/
│   ├── unit/
│   ├── contract/
│   ├── integration/
│   ├── regression/
│   └── fixtures/
├── docs/
├── runs/                 # Ignore transient runs; commit selected demo evidence
├── pyproject.toml
├── README.md
└── DEVELOPMENT.md
```

---

## 7. Test Strategy

| Layer | What it proves |
|---|---|
| Unit | extraction mapping, schemas, prompt linting, tool selection |
| Contract | requirements, agent YAML, eval JSONL, and judge outputs stay compatible |
| Integration | brief → requirements → definition → runner chain works |
| Regression | a fixed past failure does not recur |
| Adversarial | unsupported premise, malicious document text, fabricated citations are resisted |
| Reliability | corrupt files, model timeout, partial extraction do not derail reporting |
| End-to-end | both demonstrations and unseen-folder rehearsal run unattended |

---

## 8. Six-Week Execution Schedule

| Week | Focus | Completion evidence |
|---:|---|---|
| 1 | Phases 0–2 | contracts, indexing, interviewer |
| 2 | Phases 3–5 | groundability guard, generator, generic runner |
| 3 | Phases 6–7 | document-derived evals and hybrid judge |
| 4 | Phases 8–9 | optimizer, reports, budgets |
| 5 | Phase 10 | two committed complete demos |
| 6 | Phase 11 and stretch goals | unseen rehearsal, regression mode, prompt tournament, optional UI |

---

## 9. Stretch Goals (Only After Core Completion)

1. Prompt tournament: generate 2–3 prompts; eval set selects winner.
2. Budget enforcement: early stop based on cost/latency and marginal score gain.
3. Human checkpoint: requester approves requirements before generation.
4. Factory vs human baseline: compare hand-authored and factory agent with identical evals.
5. Regression mode: document update regenerates agent and reruns old evals.
6. Streamlit/Gradio UI and free-tier hosting.

---

## 10. Final Submission Checklist

- [ ] All nine mandatory requirements implemented.
- [ ] Generation prompts committed.
- [ ] Two distinct demo runs committed in full.
- [ ] Each demo has 20+ generated validated cases.
- [ ] Judge combines deterministic and documented bias-resistant LLM checks.
- [ ] Optimizer makes no more than three logged iterations.
- [ ] Every change links to failure IDs and before/after score.
- [ ] Final report explains unresolved failures.
- [ ] Generic runner loads every generated definition.
- [ ] Unseen brief/folder rehearsal completes unattended.
- [ ] No quality claim lacks committed evidence.
