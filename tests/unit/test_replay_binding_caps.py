"""Intraday replay where the exposure caps BIND (simplification plan, step 3, stage 1).

Each order that exactly fits a cap must be accepted and the next share refused, so an order counted twice (once
as a filled or partly filled order, once as a position) or an expired one still counted turns an accepted buy
into a refusal. The daily demos never come close enough to a cap to show that. The last tests feed the guard
such a broker, to prove the scenarios notice. Every scenario runs through each guard the replay can use (``GUARDS``:
the rebuilt one since the first was removed in step 4g).
"""
from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, ts_from_datetime
from mizan.execution.replay import GUARDS, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.risk.session import load_calendar

CAL = load_calendar()
MONDAY, TUESDAY = date(2026, 11, 30), date(2026, 12, 1)
PRICES = {"NVDA": D(100), "AAPL": D(200)}
BARS = 6                                             # five-minute bars from the open, on each day


def flat(symbol, days, volume):
    """The price never moves, so every figure below is exact."""
    p = PRICES[symbol]
    bars = tuple(Bar(ts_from_datetime(CAL.session_open_close(d)[0] + timedelta(minutes=5 * k)), p, p, p, p, D(volume))
                 for d in days for k in range(BARS))
    return BarSeries(symbol, Timeframe.M5, Adjustment.NONE, bars, source="test-fixture", is_synthetic=False)


class Script:
    """Places the scripted orders. Step k is decided after bar k-1; a marketable order fills on bar k."""

    def __init__(self, orders):
        self.orders = orders

    def on_step(self, ctx):
        return self.orders.get(ctx.step, [])


def buy(cid, qty, symbol="NVDA", limit=None):
    return OrderRequest(symbol, Side.BUY, OrderType.LIMIT, D(qty),
                        limit_price=PRICES[symbol] if limit is None else D(limit), client_order_id=cid)


@pytest.fixture(params=sorted(GUARDS))
def use_guard(request):
    return request.param


def run(orders, use_guard, *, position=2000, total=3000, days=(MONDAY,), volume=1_000_000, broker=SimBroker):
    sim = broker(D(100_000), max_participation=D("0.5"))
    risk = for_capital(PRICES, D(100_000), CAL, max_position_notional=D(position), max_total_exposure=D(total),
                       max_daily_loss=D(10**6), account_queries_per_window=100_000)
    result = run_replay({s: flat(s, days, volume) for s in PRICES}, Script(orders), sim, risk, use_guard=use_guard)
    assert result.guard == use_guard
    return result, sim


def refused(result):
    """{ts: reason} for the orders the guard turned down."""
    return {ts: why for ts, _, why in result.rejections}


def filled(sim):
    out = {}
    for f in sim.fills:
        out[f.client_order_id] = out.get(f.client_order_id, D(0)) + f.quantity
    return out


def step_ts(k, days=(MONDAY,)):
    return flat("NVDA", days, 1).bars[k].ts


# ---------------- a filled order is counted once ----------------
POSITION_CAP = {1: [buy("a", 10)], 2: [buy("fits", 10)], 3: [buy("over", 1)]}


def test_a_filled_buy_counts_once_toward_the_symbol_cap(use_guard):
    result, sim = run(POSITION_CAP, use_guard)
    assert filled(sim) == {"a": D(10), "fits": D(10)}                       # exactly 2,000 against a cap of 2,000
    assert list(refused(result)) == [step_ts(3)]
    assert "max_position_notional" in refused(result)[step_ts(3)]


TOTAL_CAP = {1: [buy("a", 20)], 2: [buy("fits", 5, "AAPL")], 3: [buy("over", 1, "AAPL")]}


def test_a_filled_buy_counts_once_toward_the_total_cap(use_guard):
    result, sim = run(TOTAL_CAP, use_guard)
    assert filled(sim) == {"a": D(20), "fits": D(5)}                        # 2,000 + 1,000 against 3,000
    assert list(refused(result)) == [step_ts(3)]
    assert "max_total_exposure" in refused(result)[step_ts(3)]
    assert "max_position_notional" not in refused(result)[step_ts(3)]       # only the total cap binds here


# ---------------- a partly filled order: the position plus what is left ----------------
PARTIAL = {1: [buy("a", 10)], 2: [buy("fits", 10)], 3: [buy("over", 1)]}
FOUR_SHARES_A_BAR = 8                                                        # half of a bar's volume of 8


def test_a_partly_filled_buy_counts_as_its_fill_plus_its_remainder(use_guard):
    result, sim = run(PARTIAL, use_guard, volume=FOUR_SHARES_A_BAR)
    assert [(f.client_order_id, f.quantity) for f in sim.fills][:2] == [("a", D(4)), ("a", D(4))]
    assert list(refused(result)) == [step_ts(3)]          # step 2: 400 held + 600 left + 1,000 new = the cap
    assert filled(sim) == {"a": D(10), "fits": D(10)}


# ---------------- an order that expired is not counted the next day ----------------
DAYS = (MONDAY, TUESDAY)
EXPIRED = {1: [buy("rests", 10, limit=96)],               # below a flat market: never fills, expires at the close
           2: [buy("blocked", 11)],                       # 960 resting + 1,100 > 2,000
           BARS + 1: [buy("fits", 20)],                   # next day: the whole cap is free again
           BARS + 2: [buy("over", 1)]}


def test_a_day_order_that_expired_no_longer_counts(use_guard):
    result, sim = run(EXPIRED, use_guard, days=DAYS)
    assert list(refused(result)) == [step_ts(2, DAYS), step_ts(BARS + 2, DAYS)]
    assert filled(sim) == {"fits": D(20)}
    assert result.sessions == 2


# ---------------- the scenarios notice a wrong count ----------------
class StillListsFilledBuys(SimBroker):
    """A filled buy stays on the open list, so it is counted beside the position it became."""

    def open_orders(self):
        done = dict.fromkeys(f.client_order_id for f in self.fills
                             if f.client_order_id not in self._working and f.side is Side.BUY)
        return super().open_orders() + [self._listed(self._orders[c], self._orders[c].quantity) for c in done]

    def open_orders_page(self, page):                # the rebuilt guard asks for the list by pages (contract 13)
        return self.open_orders(), None


class ListsOriginalQuantity(SimBroker):
    """A partly filled order is listed at its original size, not at what is left of it."""

    def open_orders(self):
        return [self._listed(w.order, w.order.quantity) for w in self._working.values()]

    def open_orders_page(self, page):
        return self.open_orders(), None


class NeverExpires(SimBroker):
    """The broker keeps a DAY order working over the night."""

    def end_of_session(self):
        kept, self._working = self._working, {}
        events = super().end_of_session()
        self._working = kept
        return events


def test_the_symbol_cap_scenario_notices_a_filled_buy_counted_twice(use_guard):
    result, sim = run(POSITION_CAP, use_guard, broker=StillListsFilledBuys)
    assert "fits" not in filled(sim) and step_ts(2) in refused(result)


def test_the_total_cap_scenario_notices_a_filled_buy_counted_twice(use_guard):
    result, sim = run(TOTAL_CAP, use_guard, broker=StillListsFilledBuys)
    assert "fits" not in filled(sim) and step_ts(2) in refused(result)


def test_the_partial_fill_scenario_notices_the_filled_part_counted_twice(use_guard):
    result, sim = run(PARTIAL, use_guard, volume=FOUR_SHARES_A_BAR, broker=ListsOriginalQuantity)
    assert "fits" not in filled(sim) and step_ts(2) in refused(result)


def test_the_expiry_scenario_notices_an_order_still_counted_the_next_day(use_guard):
    result, sim = run(EXPIRED, use_guard, days=DAYS, broker=NeverExpires)
    assert "fits" not in filled(sim)
    assert "max_position_notional" in refused(result)[step_ts(BARS + 1, DAYS)]   # the stale order is counted
