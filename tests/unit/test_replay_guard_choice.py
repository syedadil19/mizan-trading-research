"""The replay driven by either guard (guard rebuild, piece 6i): what is the same, and what differs by design.

The exposure caps are in ``test_replay_binding_caps.py``. Here: the daily-loss halt, a buy and a sell resting through
a halt, a session with no baseline or with an order resting at its start, the temporary state folder, and the choice
itself.
"""
import tempfile
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from mizan.brokers.base import BrokerRequestError, OrderRequest, OrderType, Side
from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, ts_from_datetime
from mizan.execution.replay import DEFAULT_GUARD, GUARDS, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk import state as state_module
from mizan.risk.new_guard import NewGuard
from mizan.risk.presets import for_capital
from mizan.risk.session import load_calendar

CAL = load_calendar()
MONDAY, TUESDAY = date(2026, 11, 30), date(2026, 12, 1)
BARS = 6                                             # five-minute bars from the open, on each day
FULL = 78                                            # a whole session: only then is the last close still current
                                                     # at the next morning's first step


def series(prices, days=(MONDAY,), symbol="NVDA", skip=(), per_day=BARS):
    """``prices``: one for each bar, over the days in turn. A bar is flat at its price. ``skip``: bars left out."""
    stamps = [ts_from_datetime(CAL.session_open_close(d)[0] + timedelta(minutes=5 * k))
              for d in days for k in range(per_day)]
    bars = tuple(Bar(ts, D(p), D(p), D(p), D(p), D(1_000_000))
                 for n, (ts, p) in enumerate(zip(stamps, prices, strict=True)) if n not in skip)
    return BarSeries(symbol, Timeframe.M5, Adjustment.NONE, bars, source="test-fixture", is_synthetic=False)


def stamp(k, days=(MONDAY,), per_day=BARS):
    return series([1] * per_day * len(days), days, per_day=per_day).bars[k].ts


class Script:
    def __init__(self, orders):
        self.orders, self.seen = orders, []

    def on_step(self, ctx):
        self.seen.append((ctx.step, ctx.halted))
        return self.orders.get(ctx.step, [])


def buy(cid, qty=10, limit=100, symbol="NVDA"):
    return OrderRequest(symbol, Side.BUY, OrderType.LIMIT, D(qty), limit_price=D(limit), client_order_id=cid)


def risk(symbols=("NVDA",), **over):
    settings = {"max_position_notional": D(50_000), "max_total_exposure": D(80_000), "max_daily_loss": D(300),
                "max_price_deviation": D(1), "account_queries_per_window": 100_000, **over}
    return for_capital({s: D(100) for s in symbols}, D(100_000), CAL, **settings)


def run(use_guard, orders, prices, *, days=(MONDAY,), per_day=BARS, config=None, **kw):
    sim, strategy = SimBroker(D(100_000)), Script(orders)
    result = run_replay({"NVDA": series(prices, days, per_day=per_day)}, strategy, sim, config or risk(),
                        use_guard=use_guard, **kw)
    return result, sim, strategy


def filled(result):
    return [f.client_order_id for f in result.fills]


every_guard = pytest.mark.parametrize("use_guard", sorted(GUARDS))      # the one guard there is since 4g
CRASH = [100, 100, 100, 60, 60, 60]                  # 10 shares bought at 100 are 400 down after bar 3


def test_the_choice_is_named_in_the_result_and_the_rebuilt_guard_is_the_default():
    assert sorted(GUARDS) == ["new"] and DEFAULT_GUARD == "new"
    sim = SimBroker(D(100_000))
    assert run_replay({"NVDA": series([100] * BARS)}, Script({}), sim, risk()).guard == "new"
    for gone in ("today", "rebuilt"):                       # the first guard was removed in step 4g
        with pytest.raises(ValueError, match="use_guard"):
            run_replay({"NVDA": series([100] * BARS)}, Script({}), sim, risk(), use_guard=gone)


@every_guard
def test_a_daily_loss_halts_after_the_bar_that_made_it(use_guard):
    result, _, strategy = run(use_guard, {1: [buy("a")], 4: [buy("b", 1, 60)]}, CRASH)
    assert [ts for ts, _ in result.halts] == [stamp(3)] and result.halts[0][1].startswith("daily loss")
    assert (4, result.halts[0][1]) in strategy.seen                      # the strategy is told at the next step
    assert [ts for ts, _, _ in result.rejections] == [stamp(4)] and filled(result) == ["a"]
    assert result.unjudged == []


TWO = (MONDAY, TUESDAY)
OVERNIGHT = [100] * (FULL - 1) + [60] + [60] * FULL              # the loss is made by Monday's last bar
NEXT = FULL + 1                                                  # Tuesday's second step


@every_guard
def test_a_loss_made_by_the_last_bar_of_a_session_still_halts_and_the_next_day_resumes(use_guard):
    result, _, _ = run(use_guard, {1: [buy("a")], NEXT: [buy("b", 1, 60)]}, OVERNIGHT, days=TWO, per_day=FULL)
    assert [ts for ts, _ in result.halts] == [stamp(FULL - 1, TWO, FULL)]
    assert filled(result) == ["a", "b"] and result.rejections == [] and result.sessions == 2


@every_guard
def test_without_the_operators_reset_the_halt_stays_the_next_day(use_guard):
    result, _, strategy = run(use_guard, {1: [buy("a")], NEXT: [buy("b", 1, 60)]}, OVERNIGHT, days=TWO,
                              per_day=FULL, auto_reset_daily_loss_halt=False)
    assert filled(result) == ["a"] and [ts for ts, _, _ in result.rejections] == [stamp(NEXT, TWO, FULL)]
    assert "daily loss limit reached" in result.rejections[0][2]
    assert (NEXT, result.halts[0][1]) in strategy.seen


@pytest.mark.parametrize("recheck", [0.5, 10, 40_000])
def test_the_recheck_time_changes_nothing_for_the_new_guard_and_its_clock_stays_inside_the_bar(recheck, monkeypatch):
    seen = []
    original = NewGuard.monitor

    def monitor(self):
        seen.append(self._clock())
        return original(self)

    monkeypatch.setattr(NewGuard, "monitor", monitor)
    config = risk(halt_recheck_seconds=recheck)
    result, _, _ = run("new", {1: [buy("a")]}, CRASH, config=config)
    assert [ts for ts, _ in result.halts] == [stamp(3)] and result.unjudged == []
    bar = CAL.session_open_close(MONDAY)[0]
    offsets = [(at - bar - timedelta(minutes=5 * (n // 2))).total_seconds() for n, at in enumerate(seen)]
    assert offsets == [2, 4] * BARS
    assert config.halt_recheck_seconds == recheck                        # the caller's settings are left alone


@every_guard
def test_a_buy_resting_through_a_halt_is_cancelled(use_guard):
    orders, prices = {1: [buy("a"), buy("rests", 1, 50)]}, [100, 100, 100, 60, 45, 45]
    result, sim, _ = run(use_guard, orders, prices)
    assert filled(result) == ["a"] and result.warnings == [] and sim.open_orders() == []


def test_a_sell_resting_through_a_halt_is_left_working():
    rests = OrderRequest("NVDA", Side.SELL, OrderType.LIMIT, D(10), limit_price=D(150), client_order_id="s")
    listed = {}

    class Look(Script):
        def on_step(self, ctx):
            listed[ctx.step] = [o.client_order_id for o in ctx.open_orders]
            return super().on_step(ctx)

    result = run_replay({"NVDA": series(CRASH)}, Look({1: [buy("a")], 2: [rests]}), SimBroker(D(100_000)), risk(),
                        use_guard="new")
    assert [ts for ts, _ in result.halts] == [stamp(3)] and listed[4] == ["s"]       # still working after the halt
    assert result.warnings == [] and result.rejections == []


@every_guard
@pytest.mark.parametrize("gap", [True, False])
def test_a_held_share_with_no_current_price_means_no_baseline_and_no_judging(use_guard, gap):
    held = series([200] * FULL * 2, TWO, "AAPL", skip=(FULL - 1,) if gap else (), per_day=FULL)
    result = run_replay({"NVDA": series([100] * FULL * 2, TWO, per_day=FULL), "AAPL": held},
                        Script({1: [buy("a", 10, 200, "AAPL")], FULL: [buy("b", 1)]}), SimBroker(D(100_000)),
                        risk(("NVDA", "AAPL")), use_guard=use_guard)
    morning = stamp(FULL, TWO, FULL)
    if gap:                              # AAPL did not print on the last step before Tuesday's first
        assert any(w.startswith(morning) and "AAPL" in w for w in result.warnings)
        assert [ts for ts, _, _ in result.rejections] == [morning] and result.unjudged
        assert all(why and len(set(why)) == len(why) for _, why in result.unjudged)  # looked at twice, said once
    else:
        assert result.warnings == [] and result.rejections == [] and result.unjudged == []


class NeverExpires(SimBroker):
    """The broker keeps a DAY order working over the night."""

    def end_of_session(self):
        kept, self._working = self._working, {}
        events = super().end_of_session()
        self._working = kept
        return events


@every_guard
def test_an_order_still_working_in_the_morning_does_not_stop_the_days_baseline(use_guard):
    days = (MONDAY, TUESDAY)
    sim = NeverExpires(D(100_000))
    result = run_replay({"NVDA": series([100] * BARS * 2, days)},
                        Script({1: [buy("rests", 1, 50)], BARS + 1: [buy("next", 1)]}), sim, risk(),
                        use_guard=use_guard)
    assert result.sessions == 2 and filled(result) == ["next"]
    assert [o.client_order_id for o in sim.open_orders()] == ["rests"]
    assert result.warnings == [] and result.rejections == [] and result.unjudged == []


def test_the_new_guard_has_no_read_or_order_rate_window_in_the_replay():
    many = [buy(f"b{n}", 1) for n in range(40)]
    result, _, _ = run("new", {1: many}, [100] * BARS, config=risk(account_queries_per_window=1,
                                                                   max_orders_per_window=1))
    assert result.rejections == [] and len(filled(result)) == 40


def test_a_state_that_cannot_be_saved_stops_the_replay(monkeypatch):
    def refuse(state, now):
        raise ValueError("injected: cannot be written out")

    monkeypatch.setattr(state_module, "_checked_text", refuse)
    with pytest.raises(RuntimeError, match="blocked"):
        run("new", {}, [100] * BARS)


@pytest.mark.parametrize("fails", [False, True])
def test_the_new_guards_state_folder_is_removed_however_the_replay_ends(tmp_path, monkeypatch, fails):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    seen = []

    class Look(Script):
        def on_step(self, ctx):
            seen.extend(Path(tmp_path).glob("mizan-replay-*"))
            assert not list(Path(tmp_path).glob("mizan-replay-*/*"))           # the state is checked, never written
            if fails and ctx.step == 2:
                raise KeyError("the strategy failed")
            return []

    def replay():
        run_replay({"NVDA": series([100] * BARS)}, Look({}), SimBroker(D(100_000)), risk(), use_guard="new")

    if fails:
        with pytest.raises(KeyError) as caught:     # kept: its traceback holds the replay's frame, so only the replay's
            replay()                                # own clean-up can have removed the folder, not the interpreter's
        assert caught.traceback
    else:
        replay()
    assert seen and list(tmp_path.iterdir()) == []


class RefusesCancels(SimBroker):
    def cancel_order(self, client_order_id):
        raise BrokerRequestError(500, "X", "the cancel is refused")


def test_what_a_halted_monitor_could_not_cancel_is_not_the_loss_limit_being_blind():
    result = run_replay({"NVDA": series(CRASH)}, Script({1: [buy("a"), buy("rests", 1, 30)]}),
                        RefusesCancels(D(100_000)), risk(), use_guard="new")
    assert [ts for ts, _ in result.halts] == [stamp(3)] and result.unjudged == []


# ---------------------------------------------------------------- 4f: the switch ----------------------------------------


def _identity(guard):
    from helpers_wf import CAP, CFG, GRID, free_sim, risk_factory, sma_factory, trend_series
    from mizan.analytics.walk_forward import identify_experiment, total_return_objective
    s = trend_series(n=120)
    candidates = [({"fast": f, "slow": sl}, sma_factory()(f, sl)) for f in GRID["fast"] for sl in GRID["slow"]]
    return identify_experiment({s.symbol: s}, candidates, GRID, CFG, total_return_objective, free_sim(CAP),
                               risk_factory([s.symbol], CAP), "sma", "1", guard)


def test_the_experiment_identity_names_the_guard_and_defaults_to_the_replays_default():
    from helpers_wf import CAP, CFG, GRID, free_sim, risk_factory, sma_factory, trend_series
    from mizan.analytics.walk_forward import identify_experiment, total_return_objective
    new, other = _identity("new"), _identity("another guard")
    assert new[0] and other[0] and new[0] != other[0] and _identity("new") == new
    s = trend_series(n=120)
    candidates = [({"fast": f, "slow": sl}, sma_factory()(f, sl)) for f in GRID["fast"] for sl in GRID["slow"]]
    default = identify_experiment({s.symbol: s}, candidates, GRID, CFG, total_return_objective, free_sim(CAP),
                                  risk_factory([s.symbol], CAP), "sma", "1")
    assert default == _identity(DEFAULT_GUARD)


def test_a_replay_with_the_rebuilt_guard_writes_no_state_file_and_leaves_no_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = run_replay({"NVDA": series([100] * BARS)}, Script({0: [buy("b1")]}), SimBroker(D(100_000)), risk())
    assert result.guard == "new" and list(tmp_path.iterdir()) == []
