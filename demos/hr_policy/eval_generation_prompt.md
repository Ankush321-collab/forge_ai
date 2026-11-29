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
1. Every `answerable_*` and `exception_date_conflict` case MUST be directly verifiable from the supplied source chunk text, listing exact `expected_sources`, concise atomic `expected_facts`, exact numeric/code `expected_values` (where applicable), `expected_tools` (when tool lookup/calculation is needed), and `source_chunk_ids`.
2. Every `out_of_scope` and `adversarial_unsupported` case MUST set `expected_behavior: "refuse"` and include `forbidden_claims`.
3. Never generate duplicate questions or trivial copy-paste questions.
4. Never include expected answers inside the `question` field.

Return strict JSON array of eval case objects.


## User Prompt
BRIEF SUMMARY: Build an HR policy assistant for shore-based maritime office staff to answer questions regarding annual leave, sick leave, parental leave, travel and expense reimbursements, and overtime approval.
ALLOWED TOOLS: []
REFUSAL / GAP TOPICS: ['personal legal advice', 'individual salary negotiations', 'executive equity grants', 'any policy not documented in the HR files']
TARGET TOTAL CASES: 30

MINIMUM DISTRIBUTION ACROSS CATEGORIES:
- answerable_single_source: >= 8
- answerable_multi_source: >= 5
- out_of_scope: >= 5
- ambiguous: >= 4
- adversarial_unsupported: >= 4
- exception_date_conflict: >= 3

CORPUS CHUNKS:
[leave_and_benefits_policy.pdf:p1:c1] (doc=leave_and_benefits_policy.pdf, loc=p1):
Shore-Staff Annual & Sick Leave Policy (HR-POL-01)
1. Annual Leave Entitlement
- Permanent full-time shore staff receive 24 working days of paid annual leave per calendar year.
- Unused annual leave up to 5 days may be carried over into Q1 of the following year with manager approval; a
- New hires accrue leave pro-rata at 2.0 days per completed month during their first calendar year.

[remote_and_overtime_policy.md:s3_2__Overtime_Approval_and_Comp:c1] (doc=remote_and_overtime_policy.md, loc=s3:2. Overtime Approval and Compensation):
## 2. Overtime Approval and Compensation
- Standard working week is 40 hours (Monday to Friday, 08:30–17:00 with a 30-minute unpaid lunch).
- Pre-approved overtime beyond 40 hours per week is compensated at 1.5x base hourly rate on weekdays and 2.0x on public holidays.
- Unapproved overtime is not eligible for monetary payout.
- Managers and Directors (Grade M1 and above) are overtime-exempt and instead receive up to 3 days of compensatory time o

[travel_and_expenses.md:section_1:c1] (doc=travel_and_expenses.md, loc=section_1):
# Shore-Staff Travel and Expense Policy (Effective 2026-01-01)

[remote_and_overtime_policy.md:section_1:c1] (doc=remote_and_overtime_policy.md, loc=section_1):
# Remote Work and Overtime Policy (Shore Staff)

[leave_and_benefits_policy.pdf:p2:c1] (doc=leave_and_benefits_policy.pdf, loc=p2):
2. Sick Leave & Medical Certificates
- Paid sick leave is granted up to 12 working days per calendar year.
- Absences of 1 to 2 consecutive days require manager notification before 09:30; absences of 3 or more conse
3. Parental & Bereavement Leave
- Primary caregiver parental leave is 16 weeks at full base pay; secondary caregiver leave is 4 weeks at full ba
- Immediate-family bereavement leave is 5 paid working days.
- Sabbaticals and unpaid car

[remote_and_overtime_policy.md:s2_1__Hybrid_Work_Eligibility:c1] (doc=remote_and_overtime_policy.md, loc=s2:1. Hybrid Work Eligibility):
## 1. Hybrid Work Eligibility
- Shore staff who have completed their 90-day probation period may work remotely up to 2 days per week (Tuesday and Thursday default, or as agreed with line manager).
- Employees in Reception, Port Operations Dispatch, and Physical Facilities are required on-site 5 days per week due to operational duties.

[travel_and_expenses.md:s2_1__Domestic_and_International:c1] (doc=travel_and_expenses.md, loc=s2:1. Domestic and International Flights):
## 1. Domestic and International Flights
- Domestic flights under 4 hours must be booked in Economy Class at least 7 calendar days prior to departure.
- International flights exceeding 7 hours may be booked in Premium Economy with Department Head pre-approval.
- Last-minute flight changes require written justification attached to the expense claim.

[travel_and_expenses.md:s3_2__Accommodation_and_Per_Diem:c1] (doc=travel_and_expenses.md, loc=s3:2. Accommodation and Per Diem):
## 2. Accommodation and Per Diem
- Standard hotel reimbursement cap is 180 USD per night (240 USD in Tier-1 port cities: Singapore, Rotterdam, London).
- Daily meal per diem is 65 USD per full travel day; alcohol is not reimbursable under any circumstance.

[travel_and_expenses.md:s4_3__Expense_Submission_Window:c1] (doc=travel_and_expenses.md, loc=s4:3. Expense Submission Window):
## 3. Expense Submission Window
- All receipts must be submitted through the HR Expense Portal within 14 calendar days of return.
- Claims submitted later than 30 days require CFO sign-off and may be declined without documented operational emergency.

Return a JSON array where each element has: case_id, category, question, expected_behavior (answer|refuse|clarify), expected_sources (list of document_id), expected_facts (list of short facts from chunks), expected_values (list of exact numeric/code strings from chunks when applicable), forbidden_claims (list), expected_tools (list), source_chunk_ids (list of chunk_id).
