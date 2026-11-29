# Source Groundability Report

Evaluated 9 claim(s): 9 supported, 0 partially supported, 0 unsupported/out-of-scope.

## Claim Verification
- **SUPPORTED** — Part numbers and names (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2)
  - Rationale: The retrieved chunks from the spares catalogue contain explicit part numbers and names (e.g., SP-101 Bilge Pump Mechanical Seal, SP-102 Main Engine Fuel Injector Nozzle, SP-104 Lube Oil Purifier Bowl Gasket Kit, etc.).
- **SUPPORTED** — Stock counts (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain stock counts for multiple parts listed in the spares catalogue.
- **SUPPORTED** — Unit prices and lead times (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c2)
  - Rationale: The retrieved chunks from the spares catalogue contain explicit unit prices (unit_price_usd) and lead times (lead_time_days) for various parts.
- **SUPPORTED** — Procurement approval thresholds and preferred suppliers (behavior: `answer_with_citation`, evidence: procurement_policy.pdf:p1:c1, approved_suppliers.pdf:p1:c1, spares_catalogue.csv:r1-10:c4, spares_catalogue.csv:r1-10:c1)
  - Rationale: The retrieved chunks directly contain detailed information regarding procurement approval thresholds (single purchase order limits involving Chief Engineer, Marine Superintendent, Fleet Manager, and Technical Director) as well as preferred suppliers with their port hubs, warranties, and payment terms.
- **SUPPORTED** — Spare parts lookup (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c2)
  - Rationale: The retrieved chunks contain spares catalogue information suitable for spare parts lookup, specifically referencing part details like SP-104 and SP-105.
- **SUPPORTED** — Stock levels (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain detailed inventory stock levels and part information for multiple spare parts in the spares_catalogue.
- **SUPPORTED** — Unit prices (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain multiple unit prices in USD for various spare parts (e.g., unit_price_usd fields for SP-101 through SP-110).
- **SUPPORTED** — Lead times (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks explicitly contain lead time details (lead_time_days) for various parts in the spares catalogue.
- **SUPPORTED** — Supplier and procurement approval rules (behavior: `answer_with_citation`, evidence: procurement_policy.pdf:p1:c1, approved_suppliers.pdf:p1:c1)
  - Rationale: The retrieved chunks provide detailed information regarding procurement approval thresholds (Single Purchase Order) as well as approved marine suppliers and preferred suppliers for spare parts.

## Capability Gaps
- (none)

## Forced Refusal Topics
- (none)
