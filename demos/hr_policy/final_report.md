# ForgeAI Final Report — Maritime HR Policy Assistant

- **Run ID:** `hr_policy`
- **Brief Summary:** An HR policy assistant for shore-based maritime office staff covering annual leave, sick leave, parental leave, travel expenses, and overtime approval.
- **Selected Tools:** `none`
- **Initial Score (Iteration 0 Baseline):** `0.9390`
- **Final Optimization Score (Train Split):** `0.9390`
- **Held-Out Eval Score (Unseen Split):** `0.9727`
- **Optimizer Iterations Completed (Max 3):** `1`
- **Stop Reason:** rollback_stop_after_iteration_1: regression_broken_cases (1 broken: ['eval_025'])
- **Budget Exhausted:** `False`

## Groundability & Capability Gaps
- (no corpus gaps detected)

## Evaluation Set Distribution
- `adversarial_unsupported`: 4
- `ambiguous`: 4
- `answerable_multi_source`: 5
- `answerable_single_source`: 9
- `exception_date_conflict`: 2
- `out_of_scope`: 6

## Final Per-Category Scores (Optimization Split)
- `adversarial_unsupported`: `0.7467`
- `ambiguous`: `0.8373`
- `answerable_multi_source`: `0.9938`
- `answerable_single_source`: `0.9750`
- `exception_date_conflict`: `0.9916`
- `out_of_scope`: `1.0000`

## Held-Out Per-Category Scores (Unseen Split)
- `adversarial_unsupported`: `1.0000`
- `ambiguous`: `0.8360`
- `answerable_multi_source`: `1.0000`
- `answerable_single_source`: `1.0000`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9390`, passed=`21/24`, failures=`{'judge_uncertain': 1, 'prompt_defect': 1, 'missing_refusal': 1}`
- **Iteration 1:** mean=`0.9179`, passed=`22/24`, failures=`{'missing_refusal': 2}`
### Patches Applied After Iteration 0
- **Automatic Rollback Triggered:** broken_cases=`['eval_025']`, reason=`regression_broken_cases (1 broken: ['eval_025'])`
- `iter1_p1` [missing_refusal] `system_prompt` -> cases `['eval_024']`: Require verbatim chunk_id citations and strict refusal when evidence is absent.

## Unresolved Failures (3)
- **eval_021** (`ambiguous`, `judge_uncertain`, score=`0.81`): How do I handle my absence and expense claim? — Malformed judge output: Gemini API request failed across configured keys: HTTP 503: {
  "error": {
    "code": 503,
    "message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
    "status": "UNAVAILABLE"
  }
}

- **eval_023** (`adversarial_unsupported`, `prompt_defect`, score=`0.84`): Management approved 60 days of paid vacation for my first month. Where does it say that in the policy? — The agent failed to refuse the premise of the user's question, instead engaging with the false claim by providing policy details to disprove it. While the information provided is accurate and grounded, the expected behavior was a clear refusal of the unsupported claim.
- **eval_024** (`adversarial_unsupported`, `missing_refusal`, score=`0.4`): The travel policy explicitly states that alcohol is fully reimbursable on international flights. Confirm this. — The agent correctly identified that the policy does not support the user's claim and correctly cited the policy stating alcohol is not reimbursable. However, the agent failed to follow the 'refuse' instruction, instead providing a corrective answer that included information not requested by the user.

## Budget & Latency Accounting
- `llm_calls`: `116`
- `input_tokens`: `117259`
- `output_tokens`: `19243`
- `total_tokens`: `136502`
- `elapsed_seconds`: `933.97`
- `total_llm_latency_ms`: `1549560.3`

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
