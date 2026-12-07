# Risk guard design

Code: `src/mizan/risk/`. Not yet verified against a real broker.

The **list** is the guard's record of orders not yet proven finished. An **exit** is a sell sent by `flatten`, the
emergency exit.

## Key decisions

| # | Decision | Trade-off |
|---|---|---|
| D-A | The monitor never cancels a sell | A failed kill must be run again |
| D-B | An unanswered order is never assumed lost | Its shares stay reserved until checked |
| D-C | The emergency exit cancels no sell | With a stop in place, exiting takes two steps |
| D-E | Day orders only | Stops are placed again each session |

## 1. Six rules

1. Only `kill()` and `cancel_order()` cancel a sell.
2. An order stays on the list until proven finished, and counts against limits while there.
3. An order id is never sent twice.
4. Orders are sized only from fresh broker reads. A failed read means no order.
5. `flatten` halts, reads once, and sells the free shares.
6. Anything not done is reported.

### Daily-loss limit

- **L1** Every full account read checks it, and a breach refuses the buy.
- **L2** Two breaches in a row, at least 2 s apart, halt trading.
- **L3** A two-part read starts only if both parts fit the rate limit.
- **L4** The monitor reads only if nothing was checked for 10 s.
- **L5** A sell also reads the balance when a check is overdue.

## 2. Rate limits

Webull's published figures disagree, so the strictest is used. Part of the budget is kept for sells, and part of that
for `kill` and `flatten`. There are no automatic retries.

## 3. Fault testing

A simulated broker loses replies, delays orders, fails reads and saves, crashes and restarts. General checks then judge
every run. See [Testing](TESTING.md).

## Failing closed

- A state that cannot be saved blocks new orders, also after a restart.
- An unreadable state file is never overwritten.
- If the disk fails, `kill` and `flatten` still work; other orders are refused.
- A block is lifted only by hand, with a reason, after the broker answers.

## Known limits

- A sale between two account reads can hide a loss for one check.
- After lost state, only the broker refusing a duplicate order id prevents a second exit.
- Class shares such as `BRK.B` are not yet sold by the emergency exit.
