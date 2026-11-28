Gaps to fix
Tool implementations are never scheduled. The registry lists four tools, but no phase builds csv_lookup, calculator, current_date or the open-meteo weather_lookup. Nothing says how a small open model calls them (tool-call format, parsing, failure handling). Add this to Phase 4 or 5.
Placeholder values in the agent definition. min_evidence_score: configured_threshold needs a real, calibrated default. Also add a positive test that a weather brief does get the weather tool, not only that the HR agent doesn't.
The eval schema has no expected_tools field. Phase 7 scores "tool use" against expected tools, and Demo B depends on CSV lookups, but the evaluation case schema can't express that. Add expected_tools and expected_values for numeric or row answers.
Eval overfitting. The optimizer patches against the same cases it is scored on. Generate about 30–40 cases and hold out 20–30% that the optimizer never sees. Report both scores. This makes your honest-reporting claim much stronger.
Self-preference defense is weak with one model. "Different model where available" will likely not apply on a reviewer's laptop. Lean on deterministic checks (expected-fact matching, citation ID verification) and say so in the report. Also, position bias only matters in pairwise comparison, so state that your pointwise judge avoids it by design and that only the prompt tournament needs randomization.
Optimizer safety rules are vague. Define the "non-improvement condition" numerically. Add automatic rollback if a patch lowers the overall score or breaks previously passing cases. Clarify that iteration 0 is the baseline, so you get 3 optimization iterations and 4 scorecards.
Missing deliverable: document synthesis prompts. The assignment says that if you use LLM-synthesized documents, you must commit the synthesis prompts. Your demo folder structure has eval_generation_prompt.md but no document_synthesis_prompt.md.
Review-day reliability is underspecified. The factory runs unattended on an unseen corpus with a small model. Add these safeguards:
JSON repair and retry for every pipeline stage (Phase 5 only covers the runner).
Per-stage timeouts and a total wall-clock limit.
A BM25-only retrieval mode that works if embeddings or Chroma fail to install.
A one-command setup (Makefile or Docker) and a --dry-run smoke test.


Smaller points
Budget enforcement is listed twice. The Phase 11 command uses --budget-config, but stretch goal #2 is "budget enforcement". Make a basic budget (token and time cap) core, and make the marginal-gain early stop the stretch part.
File formats. Consider adding .xlsx, .html and .json loaders in case the unseen folder contains them. Scanned PDFs are only flagged, which is fine unless you add optional OCR.
Circular validation. The same small model generates the evals and helps validate them. Your deterministic substring and number checks against cited chunks carry the weight here, so keep them strict.