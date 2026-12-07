"""Pipeline demo: synthetic bars -> validator -> replay (strategy -> risk guard -> simulator) -> metrics.

    python scripts/replay_demo.py            # through the rebuilt guard (the only one since 4g)

SYNTHETIC DATA ONLY. The numbers printed here prove that the plumbing runs; they say NOTHING about any
strategy, and must never be quoted as performance. Real bars arrive with the Webull keys (phase P1 proper).
"""
from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mizan.analytics.metrics import benchmark_return, compute_metrics  # noqa: E402
from mizan.data.bars import Timeframe  # noqa: E402
from mizan.data.synthetic import generate_series  # noqa: E402
from mizan.execution.replay import DEFAULT_GUARD, GUARDS, run_replay  # noqa: E402
from mizan.execution.sim_broker import SimBroker  # noqa: E402
from mizan.risk.presets import for_capital  # noqa: E402
from mizan.risk.session import load_calendar  # noqa: E402
from mizan.strategy.baseline import BuyAndHold, SmaCrossover  # noqa: E402

CAPITAL = Decimal(100_000)


def main(argv: Sequence[str] = ()) -> int:
    use_guard = argv[0] if argv else DEFAULT_GUARD
    if len(argv) > 1 or use_guard not in GUARDS:
        print(f"usage: replay_demo.py [{'|'.join(GUARDS)}]")
        return 2
    print("=" * 78)
    print(" SYNTHETIC DATA: this demo exercises the code. It is NOT evidence about any strategy.")
    print("=" * 78)
    calendar = load_calendar()
    sim_cfg = yaml.safe_load((ROOT / "config" / "paper.yaml").read_text(encoding="utf-8"))["sim"]
    series = {s: generate_series(s, Timeframe.D1, date(2026, 1, 5), date(2026, 12, 31), calendar, seed=7, start_price=p)
              for s, p in (("NVDA", 120.0), ("AAPL", 200.0))}
    strategies = {"buy & hold (40% invested)": BuyAndHold(list(series), Decimal("0.4")),
                  "SMA 5/20 on NVDA": SmaCrossover("NVDA", 5, 20, 40)}
    print(f"guard: {use_guard}")
    print("(buy & hold keeps 60% in cash; the benchmark is 100% invested, gross of costs, so they differ by design)")
    print(f"{'strategy':26} {'orders':>6} {'fills':>5} {'rejected':>8} {'return':>9} {'max DD':>8} {'fees':>6}")
    for name, strategy in strategies.items():
        sim = SimBroker.from_config(CAPITAL, sim_cfg)
        risk = for_capital(series, CAPITAL, calendar, account_queries_per_window=10_000)
        result = run_replay(series, strategy, sim, risk, allow_synthetic=True, use_guard=use_guard)
        m = compute_metrics(result.start_equity, result.equity_curve, result.fills)
        print(f"{name:26} {result.orders_submitted:>6} {m.n_fills:>5} {len(result.rejections):>8} "
              f"{m.total_return:>9.2%} {m.max_drawdown:>8.2%} {m.fees_paid:>6}")
    print(f"{'benchmark (100% invested)':26} {'':>6} {'':>5} {'':>8} {benchmark_return(series):>9.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
