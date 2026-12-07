"""Shared fixtures for the walk-forward and multiple-testing tests (``tests`` is on pythonpath)."""
import atexit
import hashlib
import shutil
import tempfile
from datetime import date
from decimal import Decimal as D
from pathlib import Path

from mizan.analytics.multiple_testing import ExperimentLedger
from mizan.analytics.walk_forward import WalkForwardConfig, run_walk_forward
from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, ts_from_datetime
from mizan.data.universe import UniverseSnapshot
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.risk.session import load_calendar
from mizan.strategy.baseline import SmaCrossover

CAL = load_calendar()
UNIVERSE_DIR = Path(tempfile.mkdtemp(prefix="mizan-test-universe-"))     # stands in for data/universe/
atexit.register(shutil.rmtree, UNIVERSE_DIR, True)
_LIST = UNIVERSE_DIR / "test_universe.csv"
_LIST.write_text("\n".join(["ticker,company,market", "NVDA,n,US", "AAPL,a,US", "MSFT,m,US", ""]), encoding="utf-8")
UNIVERSE = UniverseSnapshot(frozenset({"NVDA", "AAPL", "MSFT"}), "2026-11-24",
                            hashlib.sha256(_LIST.read_bytes()).hexdigest(), str(_LIST))
CAP = D(100_000)
LOOSE = dict(max_order_notional=D(10**7), max_position_notional=D(10**7), max_total_exposure=D(10**7),
             account_queries_per_window=100_000)


def risk_factory(symbols, capital):
    return for_capital(symbols, capital, CAL, max_daily_loss=capital, **LOOSE)


def costed_sim(capital):
    return SimBroker(capital, slippage_bps=D(5))


def free_sim(capital):
    return SimBroker(capital)


def flat_series(prices, symbol="NVDA", start=date(2026, 11, 30), volume=1_000_000):
    days = CAL.trading_days(start, date(2027, 6, 1))[: len(prices)]
    bars = tuple(Bar(ts_from_datetime(CAL.session_open_close(d)[0]), D(str(p)), D(str(p)), D(str(p)), D(str(p)),
                     D(volume)) for d, p in zip(days, prices, strict=True))
    return BarSeries(symbol, Timeframe.D1, Adjustment.NONE, bars, source="test-fixture", is_synthetic=False)


def trend_series(n=360, leg=30, step=0.012, start=100.0, symbol="NVDA"):
    """Deterministic zig-zag with real momentum inside each leg and ~zero net drift: a PLANTED edge."""
    days = CAL.trading_days(date(2026, 3, 2), date(2027, 12, 31))[:n]
    bars, p = [], start
    for i, d in enumerate(days):
        up = (i // leg) % 2 == 0
        o, c = p, round(p * (1 + (step if up else -step)), 2)
        bars.append(Bar(ts_from_datetime(CAL.session_open_close(d)[0]), D(str(o)), D(str(max(o, c))),
                        D(str(min(o, c))), D(str(c)), D(1_000_000)))
        p = c
    return BarSeries(symbol, Timeframe.D1, Adjustment.NONE, tuple(bars), source="planted-edge-fixture",
                     is_synthetic=False)


def sma_factory(qty=100, symbol="NVDA"):
    return lambda fast, slow: SmaCrossover(symbol, fast, slow, qty)


GRID = {"fast": [2, 3], "slow": [5, 40]}
CFG = WalkForwardConfig(CAP, warmup=40, train_len=90, test_len=60)
# a cheap configuration for tests that run the procedure many times
SMALL_GRID = {"fast": [2], "slow": [5, 10]}
SMALL_CFG = WalkForwardConfig(CAP, warmup=12, train_len=40, test_len=30)


def scratch_ledger():
    """A fresh, empty experiment ledger of its own (in the temporary directory)."""
    return ExperimentLedger(Path(tempfile.mkdtemp(dir=UNIVERSE_DIR)) / "experiments.jsonl")


def walk(series, **kw):
    args = dict(strategy_factory=sma_factory(), param_grid=GRID, sim_factory=costed_sim,
                risk_factory=risk_factory, config=CFG, strategy_id="sma", strategy_version="1")
    args.update(kw)
    return run_walk_forward({s.symbol: s for s in series}, args.pop("strategy_factory"), args.pop("param_grid"),
                            **args)
