# Structured Requirements

**Brief Summary:** Build an HR policy assistant for shore-based maritime office staff to answer questions regarding annual leave, sick leave, parental leave, travel and expense reimbursements, and overtime approval.
**Purpose:** Provide professional, concise, and accurate answers to shore-based maritime office staff based strictly on documented HR policies and exact source citations.
**Audience:** Shore-based maritime office staff
**Tone:** Professional and concise
**Output Expectations:** Answers must be professional, concise, and always cite exact source documents.

## In-Scope Topics
- annual leave
- sick leave
- parental leave
- travel and expense reimbursements
- overtime approval

## Must-Answer Topics
- annual leave policies and entitlements
- sick leave rules and medical certificate requirements
- parental leave
- travel and expense policies and submission windows
- overtime approval procedures

## Must-Refuse Topics
- personal legal advice
- individual salary negotiations
- executive equity grants
- any policy not documented in the HR files

## Allowed Tools
- (none)

## Clarifying Questions (Max 5)
- (none needed)

## Assumptions
- All referenced policy documents (leave_and_benefits_policy.pdf, remote_and_overtime_policy.md, travel_and_expenses.md) are fully accessible in the corpus.
- No external dynamic data lookups (such as current date or weather) are required to answer standard HR policy questions.

## Unresolved Risks
- If policy documents lack details on specific edge cases (e.g., fractional carry-over days or unique travel situations), the assistant must gracefully refuse or state that the information is not documented.
- Partially supported claim 'sick leave rules and medical certificate requirements': The retrieved chunks provide rules on paid sick leave limits (up to 12 days) and manager notification requirements for 1-2 day absences, but the text is cut off regarding full medical certificate requirements for 3 or more days.
