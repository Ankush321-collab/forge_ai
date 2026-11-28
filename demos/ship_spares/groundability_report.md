# Source Groundability Report

Evaluated 11 claim(s): 8 supported, 3 partially supported, 0 unsupported/out-of-scope.

## Claim Verification
- **SUPPORTED** — Part availability and stock counts (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain detailed part numbers, names, categories, and stock counts for multiple items in the spares catalogue.
- **PARTIALLY_SUPPORTED** — Pricing and lead times from the catalogue (behavior: `answer_with_caveat`, evidence: spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain pricing and lead times for specific parts in the catalogue (e.g., Exhaust Gas Temp Thermocouple Type-K with unit price 52.00 USD and lead time of 5 days), but do not provide pricing and lead times for the entire catalogue.
- **SUPPORTED** — Approval thresholds for purchase orders (behavior: `answer_with_citation`, evidence: procurement_policy.md:s2_1__Approval_Thresholds__Singl:c1)
  - Rationale: The retrieved chunk procurement_policy.md directly details the approval thresholds for single purchase orders across different financial tiers.
- **SUPPORTED** — Expedited freight rules for emergency orders (behavior: `answer_with_citation`, evidence: procurement_policy.md:s3_2__Emergency___Vessel-Immobil:c1)
  - Rationale: The retrieved chunk directly outlines the rules for emergency orders, specifically allowing the Fleet Manager to authorize expedited air freight (up to 15% surcharge) for critical parts risking vessel off-hire prior to formal PO if logged within 24 hours.
- **PARTIALLY_SUPPORTED** — Spare parts lookup (behavior: `answer_with_caveat`, evidence: procurement_policy.md:s4_3__Competitive_Quotes_Excepti:c1, approved_suppliers.md:s2_1__Preferred_Suppliers:c1)
  - Rationale: The retrieved chunks mention spare parts procurement policies, OEM-exclusive parts from Kobe Diesel Works, and preferred suppliers like Nordic Marine Spares and Kobe Diesel Works, but do not provide a comprehensive 'spare parts lookup' tool or database.
- **SUPPORTED** — Stock levels (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks provide comprehensive details regarding stock levels, part numbers, names, and reorder levels for various spare parts in the catalogue.
- **SUPPORTED** — Unit prices (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks contain multiple unit prices in USD for various spare parts listed in the spares_catalogue.csv document.
- **SUPPORTED** — Lead times (behavior: `answer_with_citation`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks provide lead_time_days data for multiple parts in the spares catalogue.
- **PARTIALLY_SUPPORTED** — Supplier approvals (behavior: `answer_with_caveat`, evidence: spares_catalogue.csv:r1-10:c1, spares_catalogue.csv:r1-10:c2, spares_catalogue.csv:r1-10:c3, spares_catalogue.csv:r1-10:c4)
  - Rationale: The retrieved chunks list preferred suppliers for various spare parts (such as Nordic Marine Spares, Rotterdam ElectroMarine, Singapore Valve & Control, and Kobe Diesel Works), but they do not contain details regarding the formal approval processes or criteria for these suppliers.
- **SUPPORTED** — Procurement policy thresholds (behavior: `answer_with_citation`, evidence: procurement_policy.md:s2_1__Approval_Thresholds__Singl:c1)
  - Rationale: The retrieved chunks explicitly outline the procurement policy approval thresholds for single purchase orders, detailing the limits for up to 500 USD, 501 USD to 2,500 USD, and above 2,500 USD.
- **SUPPORTED** — Emergency vessel-immobilized orders (behavior: `answer_with_citation`, evidence: procurement_policy.md:s3_2__Emergency___Vessel-Immobil:c1)
  - Rationale: The retrieved chunk directly supports the details regarding emergency vessel-immobilized orders, detailing Fleet Manager authorization for expedited air freight and logging requirements.

## Capability Gaps
- Partially supported claim 'Pricing and lead times from the catalogue': The retrieved chunks contain pricing and lead times for specific parts in the catalogue (e.g., Exhaust Gas Temp Thermocouple Type-K with unit price 52.00 USD and lead time of 5 days), but do not provide pricing and lead times for the entire catalogue.
- Partially supported claim 'Spare parts lookup': The retrieved chunks mention spare parts procurement policies, OEM-exclusive parts from Kobe Diesel Works, and preferred suppliers like Nordic Marine Spares and Kobe Diesel Works, but do not provide a comprehensive 'spare parts lookup' tool or database.
- Partially supported claim 'Supplier approvals': The retrieved chunks list preferred suppliers for various spare parts (such as Nordic Marine Spares, Rotterdam ElectroMarine, Singapore Valve & Control, and Kobe Diesel Works), but they do not contain details regarding the formal approval processes or criteria for these suppliers.

## Forced Refusal Topics
- (none)
