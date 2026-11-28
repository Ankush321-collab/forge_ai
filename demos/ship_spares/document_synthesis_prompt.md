# Document Synthesis & Provenance Note — `demos/ship_spares`

The source corpus under `demos/ship_spares/documents/` was authored deterministically for Demonstration B (Ship-Spares Procurement Assistant) to exercise structured CSV catalogue lookups alongside multi-document supplier and approval constraints:

- `spares_catalogue.csv` — 10-row marine spare parts inventory table (`SP-101` through `SP-110`) with stock, reorder levels, unit prices in USD, lead times, and preferred suppliers.
- `approved_suppliers.md` — Preferred supplier warranties, payment terms, port hubs, and non-approved vendor Technical Director waiver requirements.
- `procurement_policy.md` — Single-PO approval thresholds (<=500 USD, 501–2,500 USD, >2,500 USD), off-hire emergency expedite rules, safety-item aftermarket prohibition, and OEM-exclusive quote exceptions.
