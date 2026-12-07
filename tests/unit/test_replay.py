"""Replay engine, baseline strategies, metrics, presets and the history view."""
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D

import pytest

from mizan.analytics.metrics import benchmark_return, compute_metrics, max_drawdown
from mizan.brokers.base import OrderRequest, OrderStatus, OrderType, Side
from mizan.data.bars import (
    Adjustment,
    Bar,
    BarSeries,
    Timeframe,
    datetime_from_ts,
    ts_from_datetime,
)
from mizan.data.synthetic import generate_series
from mizan.execution.replay import ReplayDataError, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.risk.session import NY, load_calendar
from mizan.strategy.base import BarHistory, StepContext
from mizan.strategy.baseline import BuyAndHold, SmaCrossover

CAL = load_calendar()
LOOSE = dict(max_order_notional=D(10**7), max_position_notional=D(10**7), max_total_exposure=D(10**7),
             max_daily_loss=D(10**7), account_queries_per_window=100_000)


def risk(symbols, capital=100_000, **kw):
    return for_capital(symbols, D(capital), CAL, **{**LOOSE, **kw})


def flat_series(symbol, prices, start=date(2026, 11, 30), volume=1_000_000, **kw):
    """Daily series of flat bars (open=high=low=close) on consecutive trading days, with chosen prices."""
    days = CAL.trading_days(start, date(2027, 3, 1))[: len(prices)]
    bars = tuple(Bar(ts_from_datetime(CAL.session_open_close(d)[0]), D(str(p)), D(str(p)), D(str(p)), D(str(p)),
                     None if volume is None else D(volume)) for d, p in zip(days, prices, strict=True))
    return BarSeries(symbol, Timeframe.D1, Adjustment.NONE, bars, source="test-fixture", is_synthetic=False, **kw)


def synth(symbols=("NVDA",), tf=Timeframe.D1, start=date(2026, 3, 2), end=date(2026, 9, 30), seed=7):
    return {s: generate_series(s, tf, start, end, CAL, seed=seed) for s in symbols}


class Spy:
    """Records what the engine hands the strategy, and optionally places orders from a script."""

    def __init__(self, script=None):
        self.script, self.seen = script or {}, []

    def on_step(self, ctx):
        self.seen.append(ctx)
        return self.script.get(ctx.step, [])


# ---------------- no look-ahead ----------------
def test_the_strategy_only_ever_sees_bars_that_ended_before_the_step():
    series = synth()
    spy = Spy()
    run_replay(series, spy, SimBroker(D(100_000)), risk(series), allow_synthetic=True)
    assert len(spy.seen) == len(series["NVDA"])
    for ctx in spy.seen:
        hist = ctx.history["NVDA"]
        assert len(hist) == ctx.step                                      # exactly the bars before this one
        if hist:
            assert datetime_from_ts(hist[-1].ts) < ctx.now                # strictly earlier than "now"
        with pytest.raises(IndexError):
            hist[ctx.step]                                                # the current bar is unreachable
        with pytest.raises(IndexError):
            hist[len(hist)]
        assert len(hist[:]) == ctx.step                                   # slices cannot reach forward either


def test_an_order_decided_after_bar_k_minus_1_fills_at_the_open_of_bar_k_not_earlier():
    s = flat_series("NVDA", [100, 110, 121, 121])
    order = OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10))
    sim = SimBroker(D(100_000))
    run_replay({"NVDA": s}, Spy({1: [order]}), sim, risk(["NVDA"]), allow_synthetic=True)   # decided at step 1
    assert [(f.ts, f.price) for f in sim.fills] == [(s.bars[1].ts, D(110))]                # filled at bar 1's open


def test_orders_cannot_be_placed_before_the_first_bar_exists():
    s = flat_series("NVDA", [100, 110])
    sim = SimBroker(D(100_000))
    result = run_replay({"NVDA": s}, Spy({0: [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(1))]}), sim,
                        risk(["NVDA"]), allow_synthetic=True)
    assert sim.fills == [] and "no market price" in result.rejections[0][2]               # no price yet: refused


def test_orders_submitted_after_the_last_bar_of_a_day_are_timed_for_the_next_open():
    series = synth(tf=Timeframe.M5, start=date(2026, 11, 23), end=date(2026, 11, 25))
    submit_times = []

    class Probe:
        def on_step(self, ctx):
            submit_times.append(ctx.now.astimezone(NY))
            return []

    run_replay(series, Probe(), SimBroker(D(100_000)), risk(series), allow_synthetic=True)
    day_starts = [t for t in submit_times if (t.hour, t.minute) == (9, 30)]
    assert len(day_starts) == 3 and all(t.second == 0 for t in submit_times)
    assert max(t.hour * 60 + t.minute for t in submit_times) == 15 * 60 + 55             # nothing at or after 16:00


# ---------------- arithmetic on a tiny, hand-checkable run ----------------
def test_hand_checked_buy_and_hold_numbers():
    s = flat_series("NVDA", [100, 110, 121])
    sim = SimBroker(D(10_000), settlement_sessions=0)
    result = run_replay({"NVDA": s}, BuyAndHold(["NVDA"], D("0.5")), sim, risk(["NVDA"], 10_000), allow_synthetic=True)
    # decided after bar 0 (close 100): 5,000 / 100 = 50 shares; filled at bar 1's OPEN of 110.
    assert [(f.quantity, f.price) for f in result.fills] == [(D(50), D(110))]
    assert [e for _, e in result.equity_curve] == [D(10_000), D(10_000), D(10_550)]      # 4,500 cash + 50 * mark
    m = compute_metrics(result.start_equity, result.equity_curve, result.fills)
    assert (m.start_equity, m.end_equity, m.total_return) == (D(10_000), D(10_550), D("0.055"))
    assert m.max_drawdown == 0 and m.n_fills == 1 and m.fees_paid == 0
    assert m.turnover == D(5_500) / ((D(10_000) * 3 + D(10_550)) / 4)
    assert benchmark_return({"NVDA": s}) == D("0.21")                                    # 100 -> 121


def test_a_losing_run_reports_its_drawdown_exactly():
    s = flat_series("NVDA", [100, 100, 80, 90])
    result = run_replay({"NVDA": s}, BuyAndHold(["NVDA"], D("0.5")), SimBroker(D(10_000), settlement_sessions=0),
                        risk(["NVDA"], 10_000), allow_synthetic=True)
    m = compute_metrics(result.start_equity, result.equity_curve, result.fills)
    assert [e for _, e in result.equity_curve] == [D(10_000), D(10_000), D(9_000), D(9_500)]
    assert m.max_drawdown == D("0.1") and m.total_return == D("-0.05")


def test_metric_helpers_edge_cases():
    assert max_drawdown([D(1), D(2), D(1), D(3), D("1.5")]) == D("0.5")
    assert max_drawdown([D(1), D(2), D(3)]) == 0 and max_drawdown([]) == 0
    with pytest.raises(ValueError):
        compute_metrics(D(0), [("t", D(1))], [])
    with pytest.raises(ValueError):
        benchmark_return({})
    two = {"A": flat_series("AAPL", [100, 110]), "B": flat_series("NVDA", [50, 40])}
    assert benchmark_return(two) == D("-0.05")                                           # (+10% and -20%) / 2


# ---------------- sessions, expiry, halts ----------------
def test_each_session_is_started_and_ended_and_day_orders_expire():
    series = synth(start=date(2026, 11, 23), end=date(2026, 12, 4))
    never_fills = [OrderRequest("NVDA", Side.BUY, OrderType.LIMIT, D(1), limit_price=D("1.00"))]
    sim = SimBroker(D(100_000))
    run_replay(series, Spy({k: never_fills for k in range(1, 9)}), sim, risk(series, max_price_deviation=D(1)),
               allow_synthetic=True)
    cancelled = [e for e in sim.events if e.status is OrderStatus.CANCELLED]
    assert cancelled and sim.open_orders() == []                           # none left over: every session expired them


def test_replay_counts_sessions_and_timeline_matches_the_calendar():
    series = synth(start=date(2026, 11, 23), end=date(2026, 12, 4))
    result = run_replay(series, Spy(), SimBroker(D(100_000)), risk(series), allow_synthetic=True)
    assert result.sessions == len(CAL.trading_days(date(2026, 11, 23), date(2026, 12, 4))) == 9
    assert len(result.equity_curve) == 9


class Recorder:
    def __init__(self, script):
        self.script, self.halts = script, []

    def on_step(self, ctx):
        self.halts.append(ctx.halted)
        return self.script.get(ctx.step, [])


def crash_run(auto_reset):
    s = flat_series("NVDA", [100, 100, 100, 70, 70, 70, 70])
    strat = Recorder({1: [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(50))]})
    result = run_replay({"NVDA": s}, strat, SimBroker(D(10_000), settlement_sessions=0),
                        risk(["NVDA"], 10_000, max_daily_loss=D(300)), allow_synthetic=True,
                        auto_reset_daily_loss_halt=auto_reset)
    return s, strat, result


def test_a_daily_loss_halt_is_recorded_and_resumes_next_morning_when_modelled_that_way():
    s, strat, result = crash_run(auto_reset=True)
    assert [ts for ts, _ in result.halts] == [s.bars[3].ts]                # tripped on the crash day
    assert strat.halts[:4] == [None, None, None, None]                     # not halted before the monitor saw the loss
    assert strat.halts[4:] == [None, None, None]                           # operator reset each morning, baseline rebased


def test_a_daily_loss_halt_can_instead_stay_on_like_a_manual_stop():
    s, strat, result = crash_run(auto_reset=False)
    assert len(result.halts) == 1 and strat.halts[4:] and all(h and h.startswith("daily loss") for h in strat.halts[4:])


def test_guard_rejections_are_reported_with_their_reasons():
    series = synth()
    result = run_replay(series, BuyAndHold(["NVDA"], D("0.9")), SimBroker(D(100_000)),
                        for_capital(series, D(100_000), CAL, account_queries_per_window=100_000), allow_synthetic=True)
    assert result.fills == [] and result.orders_submitted == 1
    ts, symbol, why = result.rejections[0]
    assert symbol == "NVDA" and "max_order_notional" in why and ts == series["NVDA"].bars[1].ts


# ---------------- determinism, merging, intraday ----------------
def test_two_runs_give_identical_results():
    def run():
        series = synth(("NVDA", "AAPL"))
        sim = SimBroker(D(100_000), slippage_bps=D(5))
        return run_replay(series, SmaCrossover("NVDA", 5, 20, 40), sim, risk(series), allow_synthetic=True)

    def shape(result):   # order ids are random uuids by design; everything else must match exactly
        return [(f.ts, f.symbol, f.side, f.quantity, f.price, f.commission) for f in result.fills]

    a, b = run(), run()
    assert a.fills and shape(a) == shape(b)
    assert a.equity_curve == b.equity_curve and a.rejections == b.rejections


def test_a_missing_day_in_one_symbol_still_replays_and_is_reported():
    a = flat_series("NVDA", [100, 101, 102, 103])
    b = flat_series("AAPL", [200, 201, 202, 203])
    b = replace(b, bars=b.bars[:1] + b.bars[2:])                           # AAPL has no bar on the second day
    result = run_replay({"NVDA": a, "AAPL": b}, Spy(), SimBroker(D(1_000)), risk(["NVDA", "AAPL"]), allow_synthetic=True)
    assert len(result.equity_curve) == 4 and "missing_session" in result.reports["AAPL"].kinds()
    assert result.reports["NVDA"].coverage == 1


def test_an_intraday_replay_runs_end_to_end_and_never_goes_short_or_negative():
    series = synth(("NVDA",), Timeframe.M5, date(2026, 11, 23), date(2026, 12, 4))
    sim = SimBroker(D(100_000), slippage_bps=D(2), max_participation=D("0.2"))
    result = run_replay(series, SmaCrossover("NVDA", 6, 24, 30), sim, risk(series), allow_synthetic=True)
    assert result.sessions == 9 and len(result.equity_curve) == 666 and result.fills
    assert all(q >= 0 for q in result.final_positions.values())
    assert min(e for _, e in result.equity_curve) > 0


# ---------------- data refusals ----------------
def test_synthetic_data_is_refused_unless_explicitly_allowed_and_is_always_flagged():
    series = synth()
    with pytest.raises(ReplayDataError, match="synthetic"):
        run_replay(series, Spy(), SimBroker(D(1000)), risk(series))
    assert run_replay(series, Spy(), SimBroker(D(1000)), risk(series), allow_synthetic=True).synthetic is True
    real = {"NVDA": flat_series("NVDA", [100, 101])}
    assert run_replay(real, Spy(), SimBroker(D(1000)), risk(real)).synthetic is False


def test_mixed_timeframes_or_adjustments_or_bad_keys_are_refused():
    d1 = flat_series("NVDA", [100, 101])
    m5 = generate_series("AAPL", Timeframe.M5, date(2026, 11, 30), date(2026, 11, 30), CAL, seed=1)
    with pytest.raises(ReplayDataError, match="mix"):
        run_replay({"NVDA": d1, "AAPL": m5}, Spy(), SimBroker(D(1000)), risk(["NVDA", "AAPL"]), allow_synthetic=True)
    adj = replace(flat_series("AAPL", [100, 101]), adjustment=Adjustment.SPLIT_DIVIDEND)
    with pytest.raises(ReplayDataError, match="mix"):
        run_replay({"NVDA": d1, "AAPL": adj}, Spy(), SimBroker(D(1000)), risk(["NVDA", "AAPL"]), allow_synthetic=True)
    with pytest.raises(ReplayDataError, match="keys"):
        run_replay({"AAPL": d1}, Spy(), SimBroker(D(1000)), risk(["NVDA"]), allow_synthetic=True)
    with pytest.raises(ReplayDataError, match="no series"):
        run_replay({}, Spy(), SimBroker(D(1000)), risk(["NVDA"]))


def test_series_with_validation_errors_are_refused_with_the_reason():
    s = flat_series("NVDA", [100, 101, 102])
    dup = replace(s, bars=s.bars[:2] + (s.bars[1],) + s.bars[2:])
    with pytest.raises(ReplayDataError, match="duplicate"):
        run_replay({"NVDA": dup}, Spy(), SimBroker(D(1000)), risk(["NVDA"]), allow_synthetic=True)


def test_volume_is_required_when_the_simulator_caps_participation():
    s = flat_series("NVDA", [100, 101, 102], volume=None)
    run_replay({"NVDA": s}, Spy(), SimBroker(D(1000)), risk(["NVDA"]), allow_synthetic=True)         # fine without a cap
    with pytest.raises(ReplayDataError, match="missing_volume"):
        run_replay({"NVDA": s}, Spy(), SimBroker(D(1000), max_participation=D("0.1")), risk(["NVDA"]),
                   allow_synthetic=True)


# ---------------- strategies, history view, presets ----------------
def ctx_with(history, cash=10_000, positions=(), open_orders=(), halted=None):
    from mizan.brokers.base import AccountState

    return StepContext(step=len(history), now=datetime(2026, 12, 1, 14, 30, tzinfo=NY),
                       history={"NVDA": history}, account=AccountState(D(cash), D(cash), tuple(positions)),
                       open_orders=tuple(open_orders), halted=halted)


def bars_at(*closes):
    return [Bar(f"t{i:04d}", D(c), D(c), D(c), D(c)) for i, c in enumerate(closes)]


def test_buy_and_hold_floors_quantities_and_buys_only_once():
    bah = BuyAndHold(["NVDA"], D("0.5"))
    assert bah.on_step(ctx_with(BarHistory([], 0))) == []                    # nothing to price yet
    h = bars_at(33)
    orders = bah.on_step(ctx_with(BarHistory(h, 1)))
    assert [(o.symbol, o.side, o.quantity) for o in orders] == [("NVDA", Side.BUY, D(151))]   # floor(5000 / 33)
    assert bah.on_step(ctx_with(BarHistory(h, 1))) == []                     # already done
    assert BuyAndHold(["NVDA"]).on_step(ctx_with(BarHistory(bars_at(100_000), 1), cash=100)) == []   # qty would be 0


def test_strategy_constructors_validate_their_arguments():
    for bad in (lambda: BuyAndHold([]), lambda: BuyAndHold(["A"], D(0)), lambda: BuyAndHold(["A"], D("1.5")),
                lambda: SmaCrossover("A", 5, 5, 1), lambda: SmaCrossover("A", 0, 5, 1), lambda: SmaCrossover("A", 2, 5, 0)):
        with pytest.raises(ValueError):
            bad()


def test_sma_crossover_buys_sells_and_stays_quiet_when_it_should():
    from mizan.brokers.base import Position

    sma = SmaCrossover("NVDA", 2, 4, 10)
    rising, falling = bars_at(10, 11, 12, 13, 14), bars_at(14, 13, 12, 11, 10)
    assert sma.on_step(ctx_with(BarHistory(rising[:3], 3))) == []                      # not enough bars yet
    assert [(o.side, o.quantity) for o in sma.on_step(ctx_with(BarHistory(rising, 5)))] == [(Side.BUY, D(10))]
    held = [Position("NVDA", D(10), D(12))]
    assert sma.on_step(ctx_with(BarHistory(rising, 5), positions=held)) == []          # long and still rising: hold
    assert [(o.side, o.quantity) for o in sma.on_step(ctx_with(BarHistory(falling, 5), positions=held))] \
        == [(Side.SELL, D(10))]
    assert sma.on_step(ctx_with(BarHistory(falling, 5))) == []                          # flat and falling: stay flat
    working = [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10))]
    assert sma.on_step(ctx_with(BarHistory(rising, 5), open_orders=working)) == []     # an order is already working
    assert sma.on_step(ctx_with(BarHistory(rising, 5), halted="daily loss")) == []     # never trades while halted


def test_bar_history_is_a_bounded_read_only_view():
    bars = bars_at(1, 2, 3, 4, 5)
    h = BarHistory(bars, 3)
    assert len(h) == 3 and h[0].close == 1 and h[-1].close == 3 and h[-3].close == 1
    assert [b.close for b in h[1:]] == [2, 3] and [b.close for b in h[:]] == [1, 2, 3]
    assert [b.close for b in h] == [1, 2, 3]                                            # iteration stops at n
    for i in (3, 4, -4):
        with pytest.raises(IndexError):
            h[i]
    with pytest.raises(ValueError):
        BarHistory(bars, 6)
    with pytest.raises(ValueError):
        BarHistory(bars, -1)
    bars.append(Bar("t9", D(9), D(9), D(9), D(9)))                                      # the source grows later...
    assert len(h) == 3                                                                  # ...the view does not


def test_risk_presets_scale_with_capital_and_accept_overrides():
    cfg = for_capital(["NVDA", "AAPL"], D(100_000), CAL)
    assert (cfg.max_order_notional, cfg.max_position_notional, cfg.max_total_exposure, cfg.max_daily_loss) == (
        D(25_000), D(35_000), D(95_000), D(2_000))
    assert cfg.universe == {"NVDA", "AAPL"}
    assert for_capital(["NVDA"], D(1000), CAL, max_daily_loss=D(5)).max_daily_loss == D(5)
    with pytest.raises(ValueError):
        for_capital(["NVDA"], D(0), CAL)
