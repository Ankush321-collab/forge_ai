# Document Synthesis & Provenance Note — `demos/hr_policy`

The source corpus under `demos/hr_policy/documents/` was authored deterministically for Demonstration A (Shore-Staff HR Policy Assistant) without hidden manual prompt tuning:

- `leave_and_benefits_policy.pdf` — Generated programmatically via PyMuPDF (`pymupdf`) containing two pages covering permanent shore-staff annual leave entitlement (24 days, 5-day Q1 carryover, pro-rata 2.0 days/month), sick leave (12 days, medical note at >=3 days), parental leave (16 weeks primary / 4 weeks secondary), bereavement leave (5 days), and explicit executive sabbatical exclusion.
- `travel_and_expenses.md` — Authored Markdown policy specifying flight class rules, hotel caps (180 USD standard / 240 USD Tier-1 ports), 65 USD meal per diem, alcohol exclusion, and 14/30-day receipt submission windows.
- `remote_and_overtime_policy.md` — Authored Markdown policy covering 90-day probation hybrid eligibility (2 days/week), on-site operational roles, and 1.5x/2.0x overtime rules.
