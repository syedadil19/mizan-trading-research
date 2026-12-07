# Walk-forward evaluation

Code: `src/mizan/analytics/`. Demo (artificial data): `python scripts/walk_forward_demo.py`.

Use `evaluate(...)` for any result you mean to rely on: it records the experiment and runs the luck test.

## Method

1. Choose parameters on a training window.
2. Test that choice on the following window, which it has not seen.
3. Score net of costs, then move forward and repeat.

## Protection against fooling yourself

- **Luck test:** the whole process is repeated on shuffled data to see how often chance does as well.
- **Benchmark:** compared with buy and hold at the same level of investment.
- **Experiment ledger:** counts every variation tried and adjusts the result for it.
- **Checklist:** artificial data, ignored warnings or missing costs fail the report.

## Luck test calibration

On random daily data (60 datasets), p ≤ 0.05 occurred 3.3% of the time and p ≤ 0.10 5.0%, so there is no gross
inflation. Intraday data has not been calibrated.

## Limits

- Runs made outside `evaluate` are not counted.
- Today's stock list applied to past years gives optimistic results.
- A few test windows in one market period is weak evidence.
- Passing the checklist is not a recommendation to trade.
