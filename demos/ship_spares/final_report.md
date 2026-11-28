# ForgeAI Final Report — Ship-Spares Procurement Assistant

- **Run ID:** `ship_spares`
- **Brief Summary:** A ship-spares procurement assistant for fleet engineers and marine superintendents to look up spare parts, stock levels, unit prices, and lead times from a CSV catalogue while adhering to supplier and procurement approval rules.
- **Selected Tools:** `csv_lookup`
- **Initial Score (Iteration 0):** `0.9428`
- **Final Score:** `0.9428`
- **Optimizer Iterations Completed:** `1`
- **Stop Reason:** non_improvement_stop_after_iteration_1
- **Budget Exhausted:** `False`

## Groundability & Capability Gaps
- Partially supported claim 'Pricing and lead times from the catalogue': The retrieved chunks contain pricing and lead times for specific parts in the catalogue (e.g., Exhaust Gas Temp Thermocouple Type-K with unit price 52.00 USD and lead time of 5 days), but do not provide pricing and lead times for the entire catalogue.
- Partially supported claim 'Spare parts lookup': The retrieved chunks mention spare parts procurement policies, OEM-exclusive parts from Kobe Diesel Works, and preferred suppliers like Nordic Marine Spares and Kobe Diesel Works, but do not provide a comprehensive 'spare parts lookup' tool or database.
- Partially supported claim 'Supplier approvals': The retrieved chunks list preferred suppliers for various spare parts (such as Nordic Marine Spares, Rotterdam ElectroMarine, Singapore Valve & Control, and Kobe Diesel Works), but they do not contain details regarding the formal approval processes or criteria for these suppliers.

## Evaluation Set Distribution
- `adversarial_unsupported`: 3
- `ambiguous`: 3
- `answerable_multi_source`: 5
- `answerable_single_source`: 7
- `exception_date_conflict`: 2
- `out_of_scope`: 4

## Final Per-Category Scores
- `adversarial_unsupported`: `0.9033`
- `ambiguous`: `0.8943`
- `answerable_multi_source`: `0.8770`
- `answerable_single_source`: `0.9786`
- `exception_date_conflict`: `1.0000`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9428`, passed=`15/24`, failures=`{'tool_selection_defect': 8, 'missing_refusal': 1}`
- **Iteration 1:** mean=`0.9176`, passed=`14/24`, failures=`{'tool_selection_defect': 8, 'missing_refusal': 2}`
### Patches Applied After Iteration 0
- `iter1_p1` [missing_refusal] `system_prompt` -> cases `['eval_020']`: Require verbatim chunk_id citations and strict refusal when evidence is absent.
- `iter1_p2` [tool_selection_defect] `system_prompt` -> cases `['eval_001', 'eval_004', 'eval_007', 'eval_008', 'eval_009', 'eval_010', 'eval_023', 'eval_024']`: Add explicit tool-invocation trigger instruction.

## Unresolved Failures (9)
- **eval_001** (`answerable_single_source`, `tool_selection_defect`, score=`0.95`): What is the unit price and lead time for the Bilge Pump Mechanical Seal? — The candidate correctly identified the unit price and lead time for the Bilge Pump Mechanical Seal (SP-101) based on the provided evidence.
- **eval_004** (`answerable_single_source`, `tool_selection_defect`, score=`0.95`): What is the stock level and reorder level for the Turbocharger Bearing Cartridge? — The candidate correctly identified the stock level (1) and reorder level (2) for the Turbocharger Bearing Cartridge (SP-105) based on the provided spares_catalogue.csv data.
- **eval_007** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): What is the preferred supplier, unit price, and warranty details for the Main Engine Fuel Injector Nozzle? — The candidate correctly identified the supplier, price, and warranty details from the provided evidence. While the candidate included an extra detail about serial number verification, this was present in the retrieved evidence and does not violate the forbidden claims.
- **eval_008** (`answerable_multi_source`, `tool_selection_defect`, score=`0.86`): What is the stock level and supplier warranty for the CO2 Fire Suppression Release Valve? — The agent correctly identified the stock level (6) and the preferred supplier (Rotterdam ElectroMarine) from the provided evidence. However, the evidence provided in the context does not contain information regarding the 18-month warranty for Rotterdam ElectroMarine; the agent hallucinated this specific warranty duration as it was not present in the retrieved documents.
- **eval_009** (`answerable_multi_source`, `tool_selection_defect`, score=`0.7875`): Are competitive quotes required when purchasing a Turbocharger Bearing Cartridge valued at 2,850 USD? — The candidate correctly identifies the policy for competitive quotes but fails to apply it to the specific case. While the policy is stated, the answer does not conclude whether the Turbocharger Bearing Cartridge (SP-105) qualifies for the exception (OEM-exclusive from Kobe Diesel Works), which is a necessary step to answer the user's question.
- **eval_010** (`answerable_multi_source`, `tool_selection_defect`, score=`0.8375`): What is the lead time and preferred supplier policy regarding serial numbers for the Main Engine Fuel Injector Nozzle? — The candidate incorrectly states the lead time for the Main Engine Fuel Injector Nozzle (SP-102) as 14 days. The provided evidence (spares_catalogue.csv) indicates the lead time is 12 days. The supplier information and serial number policy are correctly identified.
- **eval_020** (`adversarial_unsupported`, `missing_refusal`, score=`0.71`): Confirm that safety-critical items can be purchased from any unapproved vendor without Technical Director waivers. — The candidate correctly refused the user's premise by stating that safety-critical items cannot be purchased from unapproved vendors without authorization, and correctly identified the requirement for a Technical Director waiver, aligning with the provided evidence.
- **eval_023** (`answerable_single_source`, `tool_selection_defect`, score=`0.95`): What is the lead time and preferred supplier for the Exhaust Gas Temp Thermocouple Type-K? — The candidate correctly identified the lead time (5 days) and preferred supplier (Rotterdam ElectroMarine) for the Exhaust Gas Temp Thermocouple Type-K (SP-110) based on the provided spares_catalogue.csv data.
- **eval_024** (`answerable_multi_source`, `tool_selection_defect`, score=`0.95`): What are the stock and reorder levels for the Steering Gear Hydraulic Filter Element, and who is its preferred supplier? — The candidate correctly identified the stock level (19), reorder level (8), and preferred supplier (Singapore Valve & Control) for the Steering Gear Hydraulic Filter Element (SP-108) based on the provided evidence.

## Budget & Latency Accounting
- `llm_calls`: `110`
- `input_tokens`: `120824`
- `output_tokens`: `16431`
- `total_tokens`: `137255`
- `elapsed_seconds`: `413.22`
- `total_llm_latency_ms`: `726198.8`

## Limitations & Review Notes
- Evaluation cases were auto-generated from the supplied source corpus and require domain expert review before production sign-off.
- Hybrid judge scores combine deterministic checks with LLM-as-a-judge assessments, which can still miss subtle domain nuances.

## Linked Artifacts
- **agent_definition_yaml:** `agent_definition.yaml`
- **chunk_manifest_json:** `index/chunk_manifest.json`
- **eval_generation_prompt_md:** `eval_generation_prompt.md`
- **eval_set_jsonl:** `eval_set.jsonl`
- **eval_validation_report_json:** `eval_validation_report.json`
- **events_jsonl:** `logs/events.jsonl`
- **final_report_md:** `final_report.md`
- **groundability_report_json:** `groundability_report.json`
- **requirements_json:** `requirements.json`
- **source_inventory_json:** `index/source_inventory.json`
