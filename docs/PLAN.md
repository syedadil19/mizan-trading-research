# Plan

## Phases

| Phase | Goal | Status |
|---|---|---|
| P0 Setup | Environment and first account query | Waiting for account approval |
| P1 Data | Validated price bars | Built, tested on artificial data only |
| P2 Simulation | Order engine and risk guard | Built and tested |
| P3 Paper | Simulated trading on real data | Not started |
| P4 Evaluation | Out-of-sample report, net of costs | Method built, no real report yet |
| P5 Live | Small, supervised rollout | **Locked** |

## Gates before live trading

All are required.

1. Out-of-sample report accepted, with drawdown within limit
2. Broker confirms API eligibility
3. Real-time market data confirmed
4. Price history, adjustments, fees and FX verified
5. Clean order reconciliation through the paper period
6. Kill switch, emergency exit and limits tested
7. Pre-order checks tested
8. Live switch designed, reviewed and tested
9. Broker reports the symbol tradable before each order
10. Local clock checked against broker time
11. Real order responses verified against our assumptions (including duplicate order ids)
12. Real rate limits measured
13. Unreadable order data makes the guard refuse safely

## The live switch

Live orders need both a reviewed code change and a confirmation for each run. A configuration file alone can never
enable them.

## Known limits

- No real broker data or orders yet
- Webull has no read-only key, so read-only is enforced by this code only
- The kill switch can only be called from inside the running program
- Good-till-cancelled orders and dividends are not modelled
- Buying power does not subtract unfilled buys (exposure limits do)

## Next

1. Account approval, then read-only checks of data, orders and limits
2. Real price data
3. Read adapter for orders, tested on recorded responses
4. Paper period, then the evaluation report
