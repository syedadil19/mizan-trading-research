# Data rules

What a price series must satisfy before the simulator uses it. Enforced by `src/mizan/data/validation.py`.

## Format

| Item | Rule |
|---|---|
| Timestamp | Bar start, UTC, `YYYY-MM-DDTHH:MM:SSZ` |
| Daily bars | Stamped with the session open |
| Sessions | Regular hours from `config/market_calendar.yaml` |
| Prices | `Decimal`; volume in shares |
| Adjustment | Declared as `none`, `split` or `split_dividend`; one kind per replay |
| Source | Recorded, including whether it is artificial; a checksum covers data and metadata |

## Checks

- **Errors (replay refuses):** empty, duplicated, out of order, or outside market sessions.
- **Warnings (a person looks):** missing bars, zero volume, jumps over 15%, odd highs and lows.
- **Not caught:** some splits hidden by a large price move, and small bad prints.

## No look-ahead

A strategy sees only completed bars. Its orders fill at the next bar's open or later.

## Open until real data arrives

- What Webull's adjusted daily bars contain
- How far back history goes
- Timestamp conventions
- Which listed symbols Webull serves

Dividend adjustment is not implemented.
