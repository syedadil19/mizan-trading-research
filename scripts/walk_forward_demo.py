"""Walk-forward demo on ARTIFICIAL data: a planted-edge series (the harness should find it) next to a pure
random walk (it should not), each followed by the permutation test and an experiment-ledger entry. Reports go
to output/ (git-ignored).

    python scripts/walk_forward_demo.py

Both series are flagged synthetic, so every report is stamped NOT EVIDENCE. The point is to see that the
harness separates a real signal from noise and discloses trials, overfitting gap, luck (permutation p-value)
and the experiment count. Real data arrives with the Webull keys.
"""
from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mizan.analytics.multiple_testing import ExperimentLedger, evaluate  # noqa: E402
from mizan.analytics.walk_forward import WalkForwardConfig, write_report  # noqa: E402
from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, ts_from_datetime  # noqa: E402
from mizan.data.synthetic import generate_series  # noqa: E402
from mizan.data.universe import UniverseSnapshot  # noqa: E402
from mizan.execution.sim_broker import SimBroker  # noqa: E402
from mizan.risk.presets import for_capital  # noqa: E402
from mizan.risk.session import load_calendar  # noqa: E402
from mizan.strategy.baseline import SmaCrossover  # noqa: E402

CAPITAL = Decimal(100_000)
CALENDAR = load_calendar()
PERMUTATIONS = 99          # the checklist requires at least this many
DEMO_UNIVERSE = UniverseSnapshot(frozenset({"NVDA"}), "2026-11-24", "0" * 64, "demo stand-in")


def planted_edge(n: int = 360, leg: int = 30, step: float = 0.012) -> BarSeries:
    """Zig-zag legs with momentum inside each leg and no net drift: a trend-follower has a real edge here."""
    days = CALENDAR.trading_days(date(2026, 3, 2), date(2027, 12, 31))[:n]
    bars, price = [], 100.0
    for i, day in enumerate(days):
        o, c = price, round(price * (1 + (step if (i // leg) % 2 == 0 else -step)), 2)
        bars.append(Bar(ts_from_datetime(CALENDAR.session_open_close(day)[0]), Decimal(str(o)),
                        Decimal(str(max(o, c))), Decimal(str(min(o, c))), Decimal(str(c)), Decimal(1_000_000)))
        price = c
    return BarSeries("NVDA", Timeframe.D1, Adjustment.NONE, tuple(bars), source="planted-edge", is_synthetic=True)


def main() -> int:
    sim_cfg = yaml.safe_load((ROOT / "config" / "paper.yaml").read_text(encoding="utf-8"))["sim"]
    datasets = {
        "planted-edge": planted_edge(),
        "random-walk": generate_series("NVDA", Timeframe.D1, date(2026, 1, 5), date(2027, 12, 31), CALENDAR, seed=7),
    }
    config = WalkForwardConfig(CAPITAL, warmup=40, train_len=90, test_len=60)
    grid = {"fast": [2, 3, 5], "slow": [5, 10, 40]}
    ledger_path = ROOT / "output" / "demo_experiments.jsonl"
    ledger_path.unlink(missing_ok=True)               # the DEMO ledger starts fresh each run; a real one never does
    ledger = ExperimentLedger(ledger_path)
    common = dict(sim_factory=lambda cap: SimBroker.from_config(cap, sim_cfg),
                  risk_factory=lambda syms, cap: for_capital(syms, cap, CALENDAR, max_daily_loss=cap,
                                                             account_queries_per_window=100_000,
                                                             max_order_notional=cap, max_position_notional=cap,
                                                             max_total_exposure=cap),
                  config=config)
    factory = lambda fast, slow: SmaCrossover("NVDA", fast, slow, 100)  # noqa: E731
    print("=" * 78)
    print(" ARTIFICIAL DATA: reports are stamped NOT EVIDENCE. This shows the harness works, nothing more.")
    print("=" * 78)
    for name, series in datasets.items():
        # evaluate() records the experiment, runs the permutation test with a derived seed and attaches both
        report = evaluate({"NVDA": series}, factory, grid, strategy_id="sma-crossover", strategy_version="1",
                          universe=DEMO_UNIVERSE, ledger=ledger, n_permutations=PERMUTATIONS, allow_synthetic=True,
                          notes=["The universe here is a stand-in for the demo, not the Shariah snapshot."], **common)
        path = write_report(report, ROOT / "output" / f"walk_forward_{name}.md")
        gap = report.in_sample_gap
        print(f"{name:13} folds={len(report.folds)} trials={report.total_trials:>3} "
              f"OOS return={report.oos_total_return:>7.2%} max DD={report.oos_max_drawdown:>6.2%} "
              f"exposure={report.mean_exposure:>4.0%} excess vs matched B&H={report.mean_timing_excess:>7.2%} "
              f"in-sample gap={'n/a' if gap is None else format(gap, '.2%'):>6}  "
              f"permutation p={report.null_test.p_value:.3f}  -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
