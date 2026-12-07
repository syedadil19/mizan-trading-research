"""Research findings from advisor review #4: replay, simulator, report disclosure, benchmark, universe."""
from dataclasses import replace
from decimal import Decimal as D

import pytest
from helpers_wf import (
    CAL,
    CAP,
    SMALL_CFG,
    SMALL_GRID,
    UNIVERSE,
    costed_sim,
    flat_series,
    free_sim,
    risk_factory,
    trend_series,
    walk,
)

from mizan.analytics.metrics import compute_metrics
from mizan.analytics.walk_forward import EvidencePolicy, WalkForwardConfig
from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.data.bars import Bar
from mizan.data.universe import UniverseSnapshot, load_snapshot
from mizan.execution.replay import ReplayDataError, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.strategy.baseline import BuyAndHold

TINY = WalkForwardConfig(D(10_000), warmup=1, train_len=4, test_len=4)


class Idle:
    def on_step(self, ctx):
        return []


class OneShare:
    def __init__(self):
        self.done = False

    def on_step(self, ctx):
        if self.done:
            return []
        self.done = True
        return [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(1))]


def hold(factory, prices, **kw):
    args = dict(strategy_factory=factory, param_grid={}, sim_factory=free_sim, config=TINY)
    args.update(kw)
    return walk([flat_series(prices)], **args)


def checks(report):
    return {c.name.split(" (")[0]: c for c in report.checks}


FALLING = [200 - 4 * i for i in range(17)]
RISING = [100 + 2 * i for i in range(17)]


# ---------------- 12: the benchmark and checklist ----------------
def test_a_run_that_never_trades_passes_no_performance_check_even_on_a_falling_market():
    r = hold(Idle, FALLING, config=replace(TINY, min_fills=0), policy=EvidencePolicy(min_folds=1, min_oos_orders=0))
    assert r.filled_orders == 0 and r.mean_excess_vs_benchmark > D("0.05")            # "beats" a falling market...
    c = checks(r)
    for name in ("profitable in at least 60% of folds", "beats buy & hold at the same exposure, net of costs",
                 "max drawdown within 20%"):
        assert not c[name].passed and "no filled orders" in c[name].detail           # ...but that counts for nothing


def test_buying_a_single_share_does_not_beat_the_benchmark_by_staying_in_cash():
    r = hold(OneShare, FALLING)
    assert r.filled_orders > 0 and r.mean_exposure < D("0.05")
    assert r.mean_excess_vs_benchmark > D("0.05")                                    # old comparison: a big "win"
    assert abs(r.mean_timing_excess) < D("0.002")                                    # matched exposure: nothing


def test_matched_benchmark_is_exposure_times_the_net_round_trip_exactly():
    r = hold(lambda: BuyAndHold(["NVDA"], D("0.5")), RISING, sim_factory=costed_sim)
    f = r.folds[0]
    slip = D("0.0005")
    assert f.matched_benchmark == f.exposure * ((1 + f.benchmark) * (1 - slip) / (1 + slip) - 1)
    assert f.timing_excess == f.oos_return - f.matched_benchmark and D("0.3") < f.exposure < D("0.7")


def test_partial_fills_are_one_order_not_many_trades():
    sim = SimBroker(D(100_000), max_participation=D("0.02"))
    sim.on_bar("NVDA", Bar("t0", D(100), D(100), D(100), D(100), D(100)))
    sim.place_order(OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10)))
    for i in range(1, 6):                                                            # 2 shares a bar: 5 fills
        sim.on_bar("NVDA", Bar(f"t{i}", D(100), D(100), D(100), D(100), D(100)))
    m = compute_metrics(D(100_000), [("t5", D(100_000))], sim.fills)
    assert (m.n_fills, m.n_filled_orders) == (5, 1)
    assert compute_metrics(D(1), [("t", D(1))], []).n_filled_orders == 0
    r = hold(lambda: BuyAndHold(["NVDA"], D("0.5")), [100] * 17, policy=EvidencePolicy(min_oos_orders=len(range(3)) + 1))
    assert r.filled_orders == 3 and not checks(r)["at least 4 filled out-of-sample orders"].passed


# ---------------- 13: replay, simulator, disclosure ----------------
def test_the_manual_stop_run_shows_what_the_morning_reset_hides():
    prices = [100, 100, 100, 100, 100, 80, 70, 60, 50]     # the fall starts while it still wants to buy more

    def tight(symbols, capital):
        return for_capital(symbols, capital, CAL, max_daily_loss=D(100), max_order_notional=capital,
                           max_position_notional=capital, max_total_exposure=capital, account_queries_per_window=10**5)

    class Rebuy:                                      # keeps averaging down every morning it is allowed to
        def on_step(self, ctx):
            held = sum(p.quantity for p in ctx.account.positions)
            return [] if held >= 90 else [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(30))]

    r = hold(Rebuy, prices, risk_factory=tight, config=WalkForwardConfig(D(10_000), warmup=1, train_len=3, test_len=5))
    f = r.folds[0]
    assert f.halts >= 1 and f.oos_return != f.oos_return_manual_stop
    assert r.oos_total_return != r.oos_total_return_manual_stop and "halt left on" in r.to_markdown()


def test_the_volume_cap_is_per_symbol_per_bar_not_per_order():
    sim = SimBroker(D(100_000), max_participation=D("0.1"))
    sim.on_bar("NVDA", Bar("t0", D(100), D(100), D(100), D(100), D(100)))
    for _ in range(5):
        sim.place_order(OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10)))
    sim.on_bar("NVDA", Bar("t1", D(100), D(100), D(100), D(100), D(100)))          # cap: 10 shares in total
    assert sum(f.quantity for f in sim.fills) == D(10) and len(sim.open_orders()) == 4
    sim.on_bar("NVDA", Bar("t2", D(100), D(100), D(100), D(100), D(100)))
    assert sum(f.quantity for f in sim.fills) == D(20)


def test_liquidation_rounds_like_a_fill_and_flags_positions_bigger_than_a_bar_allows():
    sim = SimBroker(D(100_000), slippage_bps=D(7), max_participation=D("0.1"))
    sim.on_bar("NVDA", Bar("t0", D(100), D(100), D(100), D(100), D(10_000)))
    sim.place_order(OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(500)))
    sim.on_bar("NVDA", Bar("t1", D(100), D(100), D(100), D(100), D(10_000)))
    cash = sim.account_state().cash
    assert sim.liquidation_value({"NVDA": D("33.33")}) == cash + 500 * D("33.30")    # 33.306669 rounds DOWN
    assert sim.positions_over_volume_cap() == []
    sim.on_bar("NVDA", Bar("t2", D(100), D(100), D(100), D(100), D(1000)))           # thin bar: 100 shares allowed
    assert sim.positions_over_volume_cap() == ["NVDA: holding 500, one bar allows 100"]


def test_the_report_flags_a_liquidation_the_market_could_not_absorb():
    thin = flat_series([100] * 17, volume=100_000)
    bars = thin.bars[:7] + tuple(replace(b, volume=D(200)) for b in thin.bars[7:])   # thin from fold 0's last bar
    r = walk([replace(thin, bars=bars)], strategy_factory=lambda: BuyAndHold(["NVDA"], D("0.5")), param_grid={},
             sim_factory=lambda c: SimBroker(c, max_participation=D("0.01")),
             config=WalkForwardConfig(D(100_000), warmup=1, train_len=3, test_len=4))
    assert any("liquidation exceeds the volume cap" in flag for f in r.folds for flag in f.flags)
    assert "Caveats by fold" in r.to_markdown()


def test_every_assumption_behind_a_result_is_written_in_the_report():
    r = walk([trend_series(n=160, leg=20)], param_grid=SMALL_GRID, config=SMALL_CFG, universe=UNIVERSE)
    text = r.to_markdown()
    for must in ("Objective: total_return_objective", "slippage_bps=5", "max_participation=None",
                 "max_daily_loss=100000", "max_order_qty=10000", "sources planted-edge-fixture",
                 f"`{r.data_fingerprint[:12]}`", "snapshot of 2026-11-24", "using today's list on past data is a bias",
                 f"`{r.experiment_id[:12]}`", "halt(s) in the reset run", "mean exposure", "| halts |"):
        assert must in text, must


# ---------------- 5: replay does not treat a missing bar as a fresh price ----------------
class BuyAt:
    def __init__(self, step, symbol):
        self.step, self.symbol = step, symbol

    def on_step(self, ctx):
        return [OrderRequest(self.symbol, Side.BUY, OrderType.MARKET, D(1))] if ctx.step == self.step else []


def test_an_order_for_a_symbol_with_missing_bars_is_refused_as_stale():
    full = flat_series([100] * 12)
    other = flat_series([50] * 12, symbol="AAPL")
    gappy = replace(other, bars=other.bars[:3] + other.bars[9:])
    sim = SimBroker(D(10_000))
    r = run_replay({"NVDA": full, "AAPL": gappy}, BuyAt(6, "AAPL"), sim, risk_factory(["NVDA", "AAPL"], D(10_000)))
    assert "stale price for AAPL" in r.rejections[0][2] and sim.fills == []
    ok = run_replay({"NVDA": full, "AAPL": gappy}, BuyAt(2, "AAPL"), SimBroker(D(10_000)),
                    risk_factory(["NVDA", "AAPL"], D(10_000)))
    assert ok.rejections == []                                                      # it had just printed


def test_a_held_symbol_that_stops_printing_leaves_a_warning_instead_of_a_silent_baseline():
    full = flat_series([100] * 12)
    other = flat_series([50] * 12, symbol="AAPL")
    stops = replace(other, bars=other.bars[:4])
    r = run_replay({"NVDA": full, "AAPL": stops}, BuyAt(1, "AAPL"), SimBroker(D(10_000)),
                   risk_factory(["NVDA", "AAPL"], D(10_000)))
    assert r.final_positions == {"AAPL": D(1)}
    assert r.warnings and "cannot set baseline" in r.warnings[0] and "AAPL" in r.warnings[0]


# ---------------- 11: data defects reach the report ----------------
def test_validator_warnings_and_cross_symbol_gaps_are_listed_and_must_be_acknowledged():
    s = flat_series([400] * 8 + [100] * 9)                                          # an unadjusted 4:1 split
    r = walk([s], strategy_factory=Idle, param_grid={}, sim_factory=free_sim, config=replace(TINY, min_fills=0))
    assert any("possible_split" in w for w in r.data_warnings)
    c = checks(r)["data warnings resolved or acknowledged"]
    assert not c.passed and c.required and "NOT acknowledged" in c.detail
    assert "possible_split" in r.to_markdown() and "**NOT acknowledged**" in r.to_markdown()
    ack = walk([s], strategy_factory=Idle, param_grid={}, sim_factory=free_sim, config=replace(TINY, min_fills=0),
               acknowledge_warnings=r.warnings_digest)
    assert checks(ack)["data warnings resolved or acknowledged"].passed and "Acknowledged" in ack.to_markdown()
    a = flat_series([100] * 17)
    b = flat_series([50] * 12, symbol="AAPL")
    both = walk([a, b], strategy_factory=Idle, param_grid={}, sim_factory=free_sim, config=replace(TINY, min_fills=0))
    assert any("AAPL: data stops" in w for w in both.data_warnings)
    clean = walk([a], strategy_factory=Idle, param_grid={}, sim_factory=free_sim, config=replace(TINY, min_fills=0))
    assert clean.data_warnings == () and checks(clean)["data warnings resolved or acknowledged"].passed


def test_skipping_validation_is_recorded_and_fails_the_checklist():
    r = hold(Idle, RISING, config=replace(TINY, min_fills=0), validate=False)
    assert not r.validated and not checks(r)["data was validated"].passed
    assert "The data was NOT validated" in r.to_markdown()


# ---------------- 14: the universe ----------------
def test_symbols_outside_the_snapshot_are_refused_for_data_and_for_the_risk_universe():
    narrow = UniverseSnapshot(frozenset({"AAPL"}), "2026-11-24", "0" * 64, "t")
    with pytest.raises(ReplayDataError, match="not on the universe snapshot of 2026-11-24: NVDA"):
        hold(Idle, RISING, universe=narrow, config=replace(TINY, min_fills=0))

    def sneaky(symbols, capital):
        return risk_factory(list(symbols) + ["TSLA"], capital)

    with pytest.raises(ReplayDataError, match="TSLA"):
        hold(Idle, RISING, universe=UNIVERSE, risk_factory=sneaky, config=replace(TINY, min_fills=0))
    ok = hold(Idle, RISING, universe=UNIVERSE, config=replace(TINY, min_fills=0))
    assert checks(ok)["universe enforced"].passed and ok.universe is UNIVERSE


def test_load_snapshot_records_date_and_file_hash(tmp_path):
    import hashlib

    p = tmp_path / "u.csv"
    p.write_text("ticker,company,market\nNVDA,N,US\n", encoding="utf-8")
    snap = load_snapshot("2026-11-24", p)
    assert snap.tickers == {"NVDA"} and snap.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert snap.snapshot_date == "2026-11-24"
    for bad in ("yesterday", "2026-13-01", ""):
        with pytest.raises(ValueError):
            load_snapshot(bad, p)


# ---------------- cleanup items ----------------
def test_the_in_sample_gap_compares_per_bar_so_unequal_windows_do_not_fake_overfitting():
    steady = [str((D(100) * D("1.01") ** i).quantize(D("0.01"))) for i in range(30)]    # the same drift everywhere
    r = hold(lambda: BuyAndHold(["NVDA"], D("0.9")), steady,
             config=WalkForwardConfig(CAP, warmup=1, train_len=18, test_len=5))
    raw = r.mean_train_return - r.mean_oos_return
    assert raw > D("0.08")                                       # unequal windows: the naive difference is large
    assert abs(r.in_sample_gap) < D("0.02")


def test_a_factory_that_hands_out_one_shared_strategy_is_refused():
    shared = BuyAndHold(["NVDA"])
    with pytest.raises(ValueError, match="same object twice"):
        hold(lambda: shared, RISING)
