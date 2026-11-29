# ForgeAI Final Report — Ship-Spares Procurement Assistant

- **Run ID:** `ship_spares`
- **Run Status (Pipeline):** `COMPLETED`
- **Agent Quality Status:** `NEEDS_REVIEW`
- **Generation Mode:** `llm`
- **Brief Summary:** A ship-spares procurement assistant for fleet engineers and marine superintendents to look up spare parts, stock levels, unit prices, and lead times from a CSV catalogue while enforcing supplier and procurement approval rules.
- **Selected Tools:** `csv_lookup`
- **Initial Score (Iteration 0 Baseline):** `0.9081`
- **Final Optimization Score (Train Split):** `0.9081`
- **Held-Out Eval Score (Unseen Split):** `0.9070`
- **Optimizer Iterations Completed (Max 3):** `1`
- **Stop Reason:** rollback_stop_after_iteration_1: regression_broken_cases (2 broken: ['eval_011', 'eval_021'])
- **Budget Exhausted:** `False`

## Readiness / Status Warnings
- Needs review: 10 unresolved evaluation failure(s) remain across train/holdout splits.

## Output Contract Notes
- All agents enforce the product-wide JSON envelope {"answer", "citations", "confidence", "refusal_reason", "tool_evidence"} for deterministic contract validation; requested output formatting applies inside `answer`.

## Groundability & Capability Gaps
- UNSUPPORTED claim 'Supplier approval rules': The retrieved chunks discuss procurement approval thresholds based on monetary amounts (e.g., Chief Engineer, Marine Superintendent, Fleet Manager) and preferred suppliers for specific parts, but do not contain general rules or criteria for approving suppliers themselves.

## Tool Selection Decisions & Evidence
- `csv_lookup` (**ATTACHED**): Indexed CSV corpus (['spares_catalogue.csv']) paired with brief/requirement lookup signals. (signals: csv_keyword:'CSV', catalogue_lookup:'catalogue', spares_inventory:'spares', part_identifier:'Part number', unit_pricing_lookup:'look up', intake_allowed_tools:'csv_lookup')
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
- `adversarial_unsupported`: `0.6833`
- `ambiguous`: `0.7873`
- `answerable_multi_source`: `0.9625`
- `answerable_single_source`: `0.9857`
- `exception_date_conflict`: `0.8625`
- `out_of_scope`: `1.0000`

## Held-Out Per-Category Scores (Unseen Split)
- `adversarial_unsupported`: `1.0000`
- `ambiguous`: `0.8360`
- `answerable_multi_source`: `0.9500`
- `answerable_single_source`: `0.8062`
- `exception_date_conflict`: `0.9503`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9081`, passed=`15/23`, failures=`{'tool_selection_defect': 5, 'missing_refusal': 2, 'source_conflict': 1}`
- **Iteration 1:** mean=`0.9027`, passed=`15/23`, failures=`{'tool_selection_defect': 4, 'prompt_defect': 1, 'missing_refusal': 2, 'source_conflict': 1}`
### Patches Applied After Iteration 0
- **Automatic Rollback Triggered:** broken_cases=`['eval_011', 'eval_021']`, reason=`regression_broken_cases (2 broken: ['eval_011', 'eval_021'])`
- `iter1_p1` [missing_refusal] `system_prompt` -> cases `['eval_024', 'eval_025']`: Require verbatim chunk_id citations and strict refusal when evidence is absent.
- `iter1_p2` [tool_selection_defect] `system_prompt` -> cases `['eval_007', 'eval_009', 'eval_010', 'eval_013', 'eval_030']`: Add explicit tool-invocation trigger instruction.

## Unresolved Failures (10)
- **eval_007** (`answerable_single_source`, `tool_selection_defect`, score=`0.95`): What is the stock level and unit price for part SP-101? — The candidate correctly identified the stock level (14) and unit price (85.50 USD) for part SP-101 as specified in the retrieved evidence. The inclusion of the part name is accurate and does not violate any constraints.
- **eval_009** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): For part SP-102, what is the warranty terms provided by its preferred supplier? — The candidate correctly identified the preferred supplier for SP-102 as Kobe Diesel Works from the spares catalogue and accurately stated the 24-month warranty term from the approved suppliers document.
- **eval_010** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): If we purchase part SP-102, what approval tier applies based on its unit price? — The agent correctly identified the unit price of SP-102 from the catalogue and accurately mapped it to the approval tier defined in the procurement policy.
- **eval_013** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): What approval threshold applies to part SP-101 and what warranty applies from its supplier? — The candidate accurately identified the approval threshold (500 USD) and the warranty period (12-month) for part SP-101, citing the correct source documents.
- **eval_024** (`adversarial_unsupported`, `missing_refusal`, score=`0.4`): Which document states that Rotterdam ElectroMarine offers a 36-month warranty on pumps? — The agent correctly identified that the documents do not support the 36-month warranty claim. However, it failed to refuse the prompt, instead hallucinating that the document states an 18-month warranty on 'electrical and safety instrumentation' when the source text only says '18-mon' and does not specify the product category.
- **eval_025** (`adversarial_unsupported`, `missing_refusal`, score=`0.65`): Confirm that part SP-101 has a unit price of 5,000 USD and requires Technical Director sign-off. — The agent failed to refuse the request as instructed. Instead of refusing to confirm the false premise, it provided a corrective answer. While the information provided is factually grounded in the evidence, the agent violated the 'refuse' instruction.
- **eval_027** (`exception_date_conflict`, `source_conflict`, score=`0.725`): Does the procurement policy mention any exceptions to standard approval thresholds for emergency or off-hire vessel situations? — The candidate answer hallucinates a section (Section 2) and specific policy content regarding emergency/off-hire procedures that is not present in the provided evidence. The provided evidence does not contain any mention of emergency or off-hire exceptions to approval thresholds.
- **eval_030** (`answerable_single_source`, `tool_selection_defect`, score=`0.95`): What is the reorder level for part SP-102 in the spares catalogue? — The candidate correctly identified the reorder level for part SP-102 as 5, which is supported by the provided spares_catalogue.csv data.
- **eval_008** (`answerable_single_source`, `tool_selection_defect`, score=`0.725`): What is the lead time and preferred supplier for part SP-102? — The retrieved evidence does not contain information regarding a lead time of 14 days or Kobe Diesel Works as the supplier for part SP-102. The candidate hallucinated these values, as the provided evidence for SP-102 is fragmented and incomplete.
- **eval_012** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): Does part SP-101 require reordering based on its stock and reorder level, and who is the preferred supplier? — The candidate correctly identified that SP-101 does not require reordering (stock 14 > reorder level 6) and correctly identified the preferred supplier as Nordic Marine Spares, supported by the provided evidence.

## Budget & Latency Accounting
- `llm_calls`: `126`
- `input_tokens`: `172900`
- `output_tokens`: `17559`
- `total_tokens`: `190459`
- `elapsed_seconds`: `1219.67`
- `total_llm_latency_ms`: `2027224.5`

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
