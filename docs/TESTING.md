# Testing

```
python -m pytest
```

| Layer | What it checks |
|---|---|
| `tests/unit/` | Each rule of the guard, simulator, data and research code |
| `tests/chaos/` | The guard against random combinations of failures |
| `scripts/mutation_check.py` | Breaks the code on purpose; a test should fail |
| `scripts/null_calibration.py` | False alarms of the luck test |

Random fault runs:

```
python scripts/chaos_new_guard.py plain 0 500
```

`mutation_check.py` edits source files in place. Run it only on a throwaway copy.

Names such as "review #5" in test files refer to review rounds.

## What testing does not show

- Nothing has met the real broker; the tests use our own simulator.
- A check that never fires may simply be weak.
- Artificial data says nothing about a trading strategy.
