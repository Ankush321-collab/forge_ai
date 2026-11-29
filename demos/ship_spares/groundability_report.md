# Source Groundability Report

Evaluated 10 claim(s): 9 supported, 0 partially supported, 1 unsupported/out-of-scope.

## Claim Verification
- **SUPPORTED** — Part number and name details (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c3)
  - Rationale: The retrieved chunks from the spares catalogue contain explicit part numbers and name details (e.g., SP-101 Bilge Pump Mechanical Seal, SP-102 Main Engine Fuel Injector Nozzle, etc.).
- **SUPPORTED** — Stock availability (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain comprehensive stock availability data for multiple parts in the spares catalogue.
- **SUPPORTED** — Unit price and lead time in days (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks explicitly contain unit prices (unit_price_usd) and lead times in days (lead_time_days) for multiple parts in the spares catalogue.
- **SUPPORTED** — Procurement approval routing based on purchase order value (behavior: `answer_with_citation`, evidence: procurement_policy.pdf:p1:c1)
  - Rationale: The retrieved chunk explicitly details the approval thresholds and routing based on single purchase order values, detailing specific approval chains for orders up to 500 USD, 501 USD to 2,500 USD, and above 2,500 USD.
- **SUPPORTED** — Preferred supplier information (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks explicitly contain preferred supplier information for multiple parts listed in the spares catalogue.
- **SUPPORTED** — Spare parts catalogue lookup (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c2)
  - Rationale: The retrieved chunks include spares catalogue information containing part numbers, names, categories, and suppliers, which directly supports a spare parts catalogue lookup.
- **SUPPORTED** — Stock levels and reorder levels (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1)
  - Rationale: The retrieved chunks from spares_catalogue.csv directly contain stock levels and reorder levels for various parts.
- **SUPPORTED** — Unit prices and lead times (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c2)
  - Rationale: The retrieved chunks in spares_catalogue.csv explicitly contain unit prices (unit_price_usd) and lead times (lead_time_days) for various spare parts.
- **UNSUPPORTED** — Supplier approval rules (behavior: `refuse_and_explain_gap`, evidence: none)
  - Rationale: The retrieved chunks discuss procurement approval thresholds based on monetary amounts (e.g., Chief Engineer, Marine Superintendent, Fleet Manager) and preferred suppliers for specific parts, but do not contain general rules or criteria for approving suppliers themselves.
- **SUPPORTED** — Procurement approval thresholds (behavior: `answer_with_citation`, evidence: procurement_policy.pdf:p1:c1)
  - Rationale: The retrieved chunk explicitly details procurement approval thresholds for single purchase orders, including specific monetary tiers and required approvals.

## Capability Gaps
- UNSUPPORTED claim 'Supplier approval rules': The retrieved chunks discuss procurement approval thresholds based on monetary amounts (e.g., Chief Engineer, Marine Superintendent, Fleet Manager) and preferred suppliers for specific parts, but do not contain general rules or criteria for approving suppliers themselves.

## Forced Refusal Topics
- Supplier approval rules
