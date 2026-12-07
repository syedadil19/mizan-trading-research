# Implementation steps

Late November to early December 2026.

## 1. Foundations

| Step | Delivered |
|---|---|
| Research | Broker chosen: Webull Malaysia OpenAPI |
| Skeleton | Broker interface, order validation, stock universe |
| Read-only adapter | Every order method raises |
| Simulator | Fills, gaps, partial fills, settlement |
| First risk guard | Limits, halt, kill switch, emergency exit |
| Data and research | Bar validation, replay, walk-forward testing |

## 2. Decision to rebuild the guard

Reviews kept finding new faults beside each fix, mostly where the bot cancelled a stop order and then sold. The design
was simplified: one list of orders, and the emergency exit cancels no sell. A fault simulator was built first and found
four known faults of the old guard.

## 3. Rebuild, beside the old guard

| Step | Delivered |
|---|---|
| Stages 0 and 1 | Old tests listed; a replay where limits actually apply |
| Stage 2 | Written rules the broker must obey |
| Stage 3 | When a day order may be treated as expired |
| Stage 4 | Rate limiter |
| Stage 5 | Order list and saved state |
| 6a | Design answers written down |
| 6b | Order list rules |
| 6c | Block on a state that cannot be saved |
| 6d | Every broker request counted |
| 6e | Checks over simulated faults |
| 6f | Start-up and order sending |
| 6g | Order sizing from fresh reads |
| 6h | Daily-loss limit and monitor |
| 6i | Replay runs either guard, same results |

## 4. Switch to the new guard

| Step | Delivered |
|---|---|
| 4a | One cancel path |
| 4b | Resting buys cancelled while halted |
| 4c | Kill switch |
| 4d | Emergency exit |
| 4e | An unreadable state file blocks orders and is never overwritten |
| 4f | New guard becomes the default |
| 4g | Old guard removed; each of its 177 tests moved, replaced or dropped for a stated reason |

## 5. Review of the removal

Four rules could be broken without any test failing. Tests were added for each, and the smaller findings fixed. The
last of those fixes have not been reviewed again.

## Lessons

- A test proves little until you have seen it fail.
- Independent review found faults that were not expected.
- Simplifying the design removed more bugs than patching it.
