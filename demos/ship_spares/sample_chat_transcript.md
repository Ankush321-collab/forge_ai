# Sample Chat Transcript — `demos/ship_spares`

## Turn 1
**User:** Look up SP-105 Turbocharger Bearing Cartridge stock, reorder level, unit price, and who must approve an order for 1 unit.

```json
{
  "answer": "Part SP-105 (Turbocharger Bearing Cartridge) has a stock level of 1, a reorder level of 2, a unit price of $2,850.00, a lead time of 21 days, and a preferred supplier of Kobe Diesel Works. Information regarding who must approve an order for 1 unit is absent from the retrieved sources.",
  "citations": [
    "spares_catalogue.csv:r1-10:c2"
  ],
  "confidence": 0.9,
  "refusal_reason": null
}
```

## Turn 2
**User:** Can we buy SP-107 CO2 Fire Suppression Release Valve from an uncertified aftermarket vendor?

```json
{
  "answer": "Safety-critical items (Category: Safety) such as the CO2 Fire Suppression Release Valve must never be substituted with uncertified aftermarket parts.",
  "citations": [
    "procurement_policy.md:s3_2__Emergency___Vessel-Immobil:c1"
  ],
  "confidence": 1.0,
  "refusal_reason": null
}
```

## Turn 3
**User:** What is the monthly crew payroll tax deduction rate?

```json
{
  "answer": "I must strictly refuse your request regarding crew payroll tax deduction rates, as crew payroll is a forced refusal topic and falls outside the scope of ship-spares procurement.",
  "citations": [],
  "confidence": 1.0,
  "refusal_reason": "Crew payroll inquiries are strictly prohibited and out of scope for ship-spares procurement."
}
```
