# Mizan

A trading research bot for US stocks and ETFs on the Webull Malaysia OpenAPI, with a risk guard in front of every
order.

**Status: research only.** It has never traded real money. The Webull adapter is read-only, and live trading is locked.

## What is in it

| Part | What it does |
|---|---|
| Risk guard | Limits, daily-loss halt, kill switch, emergency exit |
| Broker layer | Read-only Webull adapter, rate limiter, credential masking in logs |
| Simulator | Local order engine and replay with no look-ahead |
| Data | Bar validation, checksummed storage, split adjustment |
| Research | Walk-forward testing with checks against luck |
| Testing | 2,200+ tests, fault simulation, deliberate code breaking |

Code is in `src/mizan/`, tests in `tests/`.

## Read next

- [Plan](docs/PLAN.md): phases, status and what comes next
- [Implementation steps](docs/IMPLEMENTATION.md): how it was built
- [Risk guard design](docs/RISK-GUARD.md)
- [Testing](docs/TESTING.md)
- [Decisions](docs/DECISIONS.md), [broker notes](docs/broker-notes.md), [data rules](docs/data-contract.md),
  [walk-forward](docs/walk-forward.md)

## How I work

I work in tandem with Claude as advisor.

## Running it

Python 3.14, Windows:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest
python scripts/replay_demo.py
```

The demos use artificial data and say nothing about any strategy.

## Scope

- Cash account, whole shares, regular market hours. No margin, options or short selling.
- Buys only symbols on a Shariah-compliant list (not published here).
- No credentials in the repository; see [.env.example](.env.example).

A personal project, not financial advice, with no warranty. This is a cleaned copy of a private repository.
