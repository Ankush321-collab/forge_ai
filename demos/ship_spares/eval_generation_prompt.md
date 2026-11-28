# Eval Generation Prompt

## System Prompt
# ForgeAI Document-Derived Evaluation Generator Prompt (v1.0)

You are the ForgeAI Evaluation Generator.
Generate grounded, realistic evaluation test cases from real source chunks and groundability gaps.

Required categories:
- `answerable_single_source`
- `answerable_multi_source`
- `out_of_scope`
- `ambiguous`
- `adversarial_unsupported`
- `exception_date_conflict`

Rules:
1. Every `answerable_*` and `exception_date_conflict` case MUST be directly verifiable from the supplied source chunk text, listing exact `expected_sources`, concise atomic `expected_facts` actually stated in the chunks, and `source_chunk_ids`.
2. Every `out_of_scope` and `adversarial_unsupported` case MUST set `expected_behavior: "refuse"` and include `forbidden_claims`.
3. Never generate duplicate questions or trivial copy-paste questions.
4. Never include expected answers inside the `question` field.

Return strict JSON array of eval case objects.


## User Prompt
BRIEF SUMMARY: A ship-spares procurement assistant for fleet engineers and marine superintendents to look up spare parts, stock levels, unit prices, and lead times from a CSV catalogue while adhering to supplier and procurement approval rules.
ALLOWED TOOLS: ['csv_lookup']
REFUSAL / GAP TOPICS: ['Crew payroll', 'Chartering contracts', 'Non-procurement HR matters']
TARGET TOTAL CASES: 24

MINIMUM DISTRIBUTION ACROSS CATEGORIES:
- answerable_single_source: >= 6
- answerable_multi_source: >= 4
- out_of_scope: >= 4
- ambiguous: >= 3
- adversarial_unsupported: >= 3
- exception_date_conflict: >= 2

CORPUS CHUNKS:
[approved_suppliers.md:section_1:c1] (doc=approved_suppliers.md, loc=section_1):
# Approved Marine Suppliers and Logistics Terms

[procurement_policy.md:section_1:c1] (doc=procurement_policy.md, loc=section_1):
# Fleet Spares Procurement Policy (Revision 4.2)

[spares_catalogue.csv:r1-10:c1] (doc=spares_catalogue.csv, loc=r1-10):
Row 1 | part_no: SP-101 | name: Bilge Pump Mechanical Seal | category: Pumps | stock: 14 | reorder_level: 6 | unit_price_usd: 85.50 | lead_time_days: 5 | preferred_supplier: Nordic Marine Spares
Row 2 | part_no: SP-102 | name: Main Engine Fuel Injector Nozzle | category: Engine | stock: 4 | reorder_level: 5 | unit_price_usd: 640.00 | lead_time_days: 14 | preferred_supplier: Kobe Diesel Works
Row 3 | part_no: SP-103 | name: Auxiliary Generator AVR

[approved_suppliers.md:s2_1__Preferred_Suppliers:c1] (doc=approved_suppliers.md, loc=s2:1. Preferred Suppliers):
## 1. Preferred Suppliers
- **Nordic Marine Spares** (Port hub: Gothenburg / Hamburg): 12-month OEM-equivalent warranty; Net-30 payment terms; handles hazardous-seal cold storage.
- **Kobe Diesel Works** (Port hub: Kobe / Busan): 24-month OEM warranty on engine critical parts; Net-45 payment terms; requires serial number verification for injector and turbocharger orders.
- **Rotterdam ElectroMarine** (Port hub: Rotterdam): 18-month warranty on el

[procurement_policy.md:s2_1__Approval_Thresholds__Singl:c1] (doc=procurement_policy.md, loc=s2:1. Approval Thresholds (Single Purchase Order)):
## 1. Approval Thresholds (Single Purchase Order)
- **Up to 500 USD:** Chief Engineer may raise and Marine Superintendent may approve directly.
- **501 USD to 2,500 USD:** Requires Marine Superintendent endorsement plus Fleet Manager approval.
- **Above 2,500 USD:** Requires Fleet Manager endorsement plus Technical Director written sign-off before PO release.

[spares_catalogue.csv:r1-10:c2] (doc=spares_catalogue.csv, loc=r1-10):
troMarine
Row 4 | part_no: SP-104 | name: Lube Oil Purifier Bowl Gasket Kit | category: Separators | stock: 28 | reorder_level: 10 | unit_price_usd: 42.00 | lead_time_days: 3 | preferred_supplier: Nordic Marine Spares
Row 5 | part_no: SP-105 | name: Turbocharger Bearing Cartridge | category: Engine | stock: 1 | reorder_level: 2 | unit_price_usd: 2850.00 | lead_time_days: 21 | preferred_supplier: Kobe Diesel Works
Row 6 | part_no: SP-106 | name: F

[approved_suppliers.md:s2_1__Preferred_Suppliers:c2] (doc=approved_suppliers.md, loc=s2:1. Preferred Suppliers):
pore Valve & Control** (Port hub: Singapore): 12-month warranty; Net-30 terms; supports direct barge delivery at Singapore Eastern Anchorage without port-agent surcharge for orders above 300 USD.

[procurement_policy.md:s3_2__Emergency___Vessel-Immobil:c1] (doc=procurement_policy.md, loc=s3:2. Emergency & Vessel-Immobilized (Off-Hire Risk) Orders):
## 2. Emergency & Vessel-Immobilized (Off-Hire Risk) Orders
- If a critical part is below `reorder_level` AND risks vessel off-hire, the Fleet Manager may authorize expedited air freight (up to 15% surcharge) prior to formal PO if logged in the Procurement Portal within 24 hours.
- Safety-critical items (Category: Safety) must NEVER be substituted with uncertified aftermarket parts.

[spares_catalogue.csv:r1-10:c3] (doc=spares_catalogue.csv, loc=r1-10):
lier: Singapore Valve & Control
Row 7 | part_no: SP-107 | name: CO2 Fire Suppression Release Valve | category: Safety | stock: 6 | reorder_level: 4 | unit_price_usd: 490.00 | lead_time_days: 7 | preferred_supplier: Rotterdam ElectroMarine
Row 8 | part_no: SP-108 | name: Steering Gear Hydraulic Filter Element | category: Hydraulics | stock: 19 | reorder_level: 8 | unit_price_usd: 64.00 | lead_time_days: 3 | preferred_supplier: Singapore Valve & Co

[approved_suppliers.md:s3_2__Disqualified___Unapproved_:c1] (doc=approved_suppliers.md, loc=s3:2. Disqualified & Unapproved Vendors):
## 2. Disqualified & Unapproved Vendors
- Orders from non-approved vendors require Technical Director waiver and Class Surveyor certificate review prior to PO issuance.

[procurement_policy.md:s4_3__Competitive_Quotes_Excepti:c1] (doc=procurement_policy.md, loc=s4:3. Competitive Quotes Exception):
## 3. Competitive Quotes Exception
- Orders above 1,500 USD normally require 2 competitive quotes, EXCEPT when sourcing OEM-exclusive parts from Kobe Diesel Works or during documented off-hire emergencies.

[spares_catalogue.csv:r1-10:c4] (doc=spares_catalogue.csv, loc=r1-10):
.00 | lead_time_days: 12 | preferred_supplier: Nordic Marine Spares
Row 10 | part_no: SP-110 | name: Exhaust Gas Temp Thermocouple Type-K | category: Instrumentation | stock: 15 | reorder_level: 5 | unit_price_usd: 52.00 | lead_time_days: 5 | preferred_supplier: Rotterdam ElectroMarine

Return a JSON array where each element has: case_id, category, question, expected_behavior (answer|refuse|clarify), expected_sources (list of document_id), expected_facts (list of short facts from chunks), forbidden_claims (list), expected_tools (list), source_chunk_ids (list of chunk_id).
