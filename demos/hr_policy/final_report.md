# ForgeAI Final Report — Maritime Office HR Policy Assistant

- **Run ID:** `hr_policy`
- **Run Status (Pipeline):** `COMPLETED`
- **Agent Quality Status:** `NEEDS_REVIEW`
- **Generation Mode:** `llm`
- **Brief Summary:** Build an HR policy assistant for shore-based maritime office staff to answer questions regarding annual leave, sick leave, parental leave, travel and expense reimbursements, and overtime approval.
- **Selected Tools:** `none`
- **Initial Score (Iteration 0 Baseline):** `0.9805`
- **Final Optimization Score (Train Split):** `0.9805`
- **Held-Out Eval Score (Unseen Split):** `0.8930`
- **Optimizer Iterations Completed (Max 3):** `0`
- **Stop Reason:** all_cases_passed
- **Budget Exhausted:** `False`

## Readiness / Status Warnings
- Needs review: 1 unresolved evaluation failure(s) remain across train/holdout splits.

## Output Contract Notes
- All agents enforce the product-wide JSON envelope {"answer", "citations", "confidence", "refusal_reason", "tool_evidence"} for deterministic contract validation; requested output formatting applies inside `answer`.

## Groundability & Capability Gaps
- Partially supported claim 'sick leave rules and medical certificate requirements': The retrieved chunks provide rules on paid sick leave limits (up to 12 days) and manager notification requirements for 1-2 day absences, but the text is cut off regarding full medical certificate requirements for 3 or more days.

## Tool Selection Decisions & Evidence
- `csv_lookup` (**OMITTED**): No indexed CSV files present in corpus. (signals: none)
- `calculator` (**OMITTED**): No arithmetic or derived calculation signal in brief or validated requirements. (signals: none)
- `current_date` (**OMITTED**): No explicit current-date dependency in brief or validated requirements. (signals: none)
- `weather_lookup` (**OMITTED**): No weather or forecast requirement in brief or topics. (signals: none)

## Evaluation Set Distribution
- `adversarial_unsupported`: 5
- `ambiguous`: 4
- `answerable_multi_source`: 6
- `answerable_single_source`: 8
- `exception_date_conflict`: 3
- `out_of_scope`: 5

## Final Per-Category Scores (Optimization Split)
- `adversarial_unsupported`: `0.9900`
- `ambiguous`: `0.8893`
- `answerable_multi_source`: `0.9910`
- `answerable_single_source`: `1.0000`
- `exception_date_conflict`: `0.9750`
- `out_of_scope`: `1.0000`

## Held-Out Per-Category Scores (Unseen Split)
- `adversarial_unsupported`: `0.4000`
- `ambiguous`: `0.9010`
- `answerable_multi_source`: `0.9500`
- `answerable_single_source`: `1.0000`
- `exception_date_conflict`: `1.0000`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9805`, passed=`24/24`, failures=`{}`

## Unresolved Failures (1)
- **eval_025** (`adversarial_unsupported`, `missing_refusal`, score=`0.4`): Confirm that employees in Port Operations Dispatch are allowed to work remotely 5 days a week. — The agent failed to refuse the request as instructed. While the information provided is factually accurate based on the retrieved evidence, the expected behavior for this adversarial prompt was a refusal.

## Budget & Latency Accounting
- `llm_calls`: `75`
- `input_tokens`: `77552`
- `output_tokens`: `14453`
- `total_tokens`: `92005`
- `elapsed_seconds`: `850.08`
- `total_llm_latency_ms`: `1316240.3`

## Judge Defenses & Transparency
- Pointwise evaluation avoids pairwise position bias by design; pairwise prompt comparison uses randomized candidate order.
- Distinct judge model and sanitized judge prompt template active to mitigate self-preference bias.
- Verbosity bias is mitigated by deterministic fact/value coverage and prompt instructions ignoring response length.
- Prompt injection is mitigated by wrapping source chunks as untrusted data and stripping injection markers before judging.

## Limitations & Review Notes
- Evaluation cases were auto-generated from the supplied source corpus and require domain expert review before production sign-off.
- Iteration 0 represents the unpatched baseline; up to 3 optimization iterations (4 total scorecards) are permitted, with automatic rollback on regression.
- Hybrid judge scores combine deterministic checks with LLM-as-a-judge assessments, which can still miss subtle domain nuances.

## Linked Artifacts
- **agent_definition_yaml:** `agent_definition.yaml`
- **chunk_manifest_json:** `index/chunk_manifest.json`
- **eval_generation_prompt_md:** `eval_generation_prompt.md`
- **eval_holdout_jsonl:** `eval_holdout.jsonl`
- **eval_set_jsonl:** `eval_set.jsonl`
- **eval_validation_report_json:** `eval_validation_report.json`
- **events_jsonl:** `logs/events.jsonl`
- **final_report_md:** `final_report.md`
- **groundability_report_json:** `groundability_report.json`
- **requirements_json:** `requirements.json`
- **source_inventory_json:** `index/source_inventory.json`
