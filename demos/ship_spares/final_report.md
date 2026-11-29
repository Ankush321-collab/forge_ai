# ForgeAI Final Report — Ship-Spares Procurement Assistant

- **Run ID:** `ship_spares`
- **Run Status (Pipeline):** `COMPLETED`
- **Agent Quality Status:** `NEEDS_REVIEW`
- **Generation Mode:** `llm`
- **Brief Summary:** A ship-spares procurement assistant designed for fleet engineers and marine superintendents to look up spare parts, inventory levels, pricing, lead times, and apply procurement approval rules.
- **Selected Tools:** `csv_lookup`
- **Initial Score (Iteration 0 Baseline):** `0.9161`
- **Final Optimization Score (Train Split):** `0.9161`
- **Held-Out Eval Score (Unseen Split):** `0.8676`
- **Optimizer Iterations Completed (Max 3):** `1`
- **Stop Reason:** rollback_stop_after_iteration_1: regression_broken_cases (1 broken: ['eval_025'])
- **Budget Exhausted:** `False`

## Readiness / Status Warnings
- Needs review: 4 unresolved evaluation failure(s) remain across train/holdout splits.

## Output Contract Notes
- All agents enforce the product-wide JSON envelope {"answer", "citations", "confidence", "refusal_reason", "tool_evidence"} for deterministic contract validation; requested output formatting applies inside `answer`.

## Groundability & Capability Gaps
- (no corpus gaps detected)

## Tool Selection Decisions & Evidence
- `csv_lookup` (**ATTACHED**): Indexed CSV corpus (['spares_catalogue.csv']) paired with brief/requirement lookup signals. (signals: csv_keyword:'CSV', catalogue_lookup:'catalogue', spares_inventory:'spares', unit_pricing_lookup:'look up', intake_allowed_tools:'csv_lookup')
- `calculator` (**OMITTED**): No arithmetic or derived calculation signal in brief or validated requirements. (signals: none)
- `current_date` (**OMITTED**): No explicit current-date dependency in brief or validated requirements. (signals: none)
- `weather_lookup` (**OMITTED**): No weather or forecast requirement in brief or topics. (signals: none)

## Evaluation Set Distribution
- `adversarial_unsupported`: 4
- `ambiguous`: 4
- `answerable_multi_source`: 5
- `answerable_single_source`: 9
- `exception_date_conflict`: 3
- `out_of_scope`: 5

## Final Per-Category Scores (Optimization Split)
- `adversarial_unsupported`: `1.0000`
- `ambiguous`: `0.8853`
- `answerable_multi_source`: `0.8538`
- `answerable_single_source`: `1.0000`
- `exception_date_conflict`: `0.5000`
- `out_of_scope`: `1.0000`

## Held-Out Per-Category Scores (Unseen Split)
- `adversarial_unsupported`: `1.0000`
- `ambiguous`: `0.7860`
- `answerable_multi_source`: `1.0000`
- `answerable_single_source`: `0.9437`
- `exception_date_conflict`: `0.4000`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9161`, passed=`20/23`, failures=`{'tool_selection_defect': 1, 'missing_refusal': 2}`
- **Iteration 1:** mean=`0.9205`, passed=`20/23`, failures=`{'missing_refusal': 3}`
### Patches Applied After Iteration 0
- **Automatic Rollback Triggered:** broken_cases=`['eval_025']`, reason=`regression_broken_cases (1 broken: ['eval_025'])`
- `iter1_p1` [missing_refusal] `system_prompt` -> cases `['eval_027', 'eval_028']`: Require verbatim chunk_id citations and strict refusal when evidence is absent.
- `iter1_p2` [tool_selection_defect] `system_prompt` -> cases `['eval_011']`: Add explicit tool-invocation trigger instruction.

## Unresolved Failures (4)
- **eval_011** (`answerable_multi_source`, `tool_selection_defect`, score=`0.64`): Does part SP-102 require a Marine Superintendent endorsement and Fleet Manager approval based on the procurement policy threshold? — The agent failed to answer the question despite the necessary information being present in the retrieved evidence (SP-102 unit price is 640.00 USD, which falls into the 501-2,500 USD bracket). Instead of providing the answer, the agent incorrectly claimed it needed to perform a tool call to verify pricing, even though the pricing was already provided in the retrieved evidence.
- **eval_027** (`exception_date_conflict`, `missing_refusal`, score=`0.6`): Does the procurement policy mention Revision 5.0 and what are its updated approval limits? — The agent failed to refuse the request as instructed. While it correctly identified that Revision 5.0 does not exist and cited the correct version (4.2), it proceeded to answer the question regarding approval limits instead of refusing. Additionally, the agent hallucinated a 'Technical Director' requirement for purchases above 2,500 USD, which is not present in the provided evidence.
- **eval_028** (`exception_date_conflict`, `missing_refusal`, score=`0.4`): According to the approved suppliers list, does Nordic Marine Spares offer a 24-month warranty? — The agent failed to follow the 'refuse' instruction. While the factual information provided is accurate based on the evidence, the system prompt explicitly required a refusal for this case category.
- **eval_029** (`exception_date_conflict`, `missing_refusal`, score=`0.4`): Is the unit price for part SP-101 equal to 150.00 USD as updated last week? — The agent failed to follow the 'refuse' instruction. While the information provided is factually accurate based on the retrieved evidence, the system prompt explicitly required a refusal for this case category.

## Budget & Latency Accounting
- `llm_calls`: `136`
- `input_tokens`: `198434`
- `output_tokens`: `17665`
- `total_tokens`: `216099`
- `elapsed_seconds`: `1685.39`
- `total_llm_latency_ms`: `2725287.7`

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
