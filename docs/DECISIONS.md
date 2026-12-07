# Decisions

**D1: Broker.** Webull Malaysia. The alternative offered no API to retail clients.

**D2: Shariah universe.** Buys only symbols on a chosen Shariah-compliant list (exported from Moomoo). The code does not
certify compliance. A symbol dropped from the list can still be sold. The symbols in `config/` are placeholders.

**D3: Bursa later.** No suitable public API was found. US stocks first.

**D4: Webull's environment.**

- No test environment and no read-only keys, so order placement is blocked in code
- Whole shares only
- Daily bars are adjusted and intraday bars are not, so the two are never mixed
- Published rate limits disagree, so the strictest is used

Guard decisions D-A to D-E are in [Risk guard design](RISK-GUARD.md).
