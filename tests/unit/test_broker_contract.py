"""The broker contract (``brokers/base.py``), as far as a simulator can show it.

Each check is one numbered item. It runs against ``SimBroker`` refusing repeated ids, and against each wrapper with
nothing in its way, which must pass calls through unchanged: the fault tests' wrapper, the limited broker with no
limits, reading the open list whole or in pages, and the limited broker over the fault wrapper in pages. Each check is
then fed a broker that breaks its item, to prove it notices. A real adapter is checked against recorded responses (gate
11); passing here says nothing about Webull. Items 3 (what an adapter sends) and 9 (unknown) have nothing to check
here; items 11 and 12 (an adapter's own behaviour, added 2026-11-28) have no check yet. Item 13 (the page method) is
tested with the limited broker, ``test_limited_broker.py``.
"""
from dataclasses import replace
from datetime import datetime
from decimal import Decimal as D

import pytest
from chaos.broker import FaultyBroker
from chaos.sim import GTC_PREFIX, ChaosSim, Pages
from test_limited_broker import PagedSim

from mizan.brokers.base import (
    OpenOrder,
    OrderEvent,
    OrderRequest,
    OrderStatus,
    OrderType,
    OrderValidationError,
    Side,
    TimeInForce,
    UnknownOrderError,
)
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import NO_LIMITS, Limiter
from mizan.data.bars import Bar
from mizan.execution.sim_broker import DuplicateOrderIdError, SimBroker

PRICES = {"NVDA": D(100), "AAPL": D(200)}
DEEP, FOUR_SHARES = 1000, 8                  # bar volumes; an order can take at most half of a bar
FINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}


class WithSnapshot(SimBroker):
    snapshot = ChaosSim.snapshot             # the wrapper records the true book before each order call


class PagedWithSnapshot(Pages, WithSnapshot):
    page_size = 2


class Rig:
    """A broker under test and the market behind it."""

    def __init__(self, sim_class=SimBroker, wrap=None, **kw):
        self._made = dict(sim_class=sim_class, wrap=wrap, **kw)
        kw.setdefault("refuse_repeated_ids", True)
        sim_class = {"faults": WithSnapshot, "pages": PagedSim, "harness": PagedWithSnapshot}.get(wrap, sim_class)
        self.sim = sim_class(D(100_000), max_participation=D("0.5"), settlement_sessions=0, **kw)
        if wrap == "faults":
            self.broker = FaultyBroker(self.sim, self.tick)
        elif wrap in ("limited", "pages", "harness"):
            inner = FaultyBroker(self.sim, self.tick) if wrap == "harness" else self.sim
            self.broker = LimitedBroker(inner, Limiter(NO_LIMITS, lambda: 0.0, lambda s: None, datetime.now))
        else:
            self.broker = self.sim
        self.bars = 0
        self.tick()

    def again(self):
        """A new market and a new broker of the same kind."""
        return Rig(**self._made)

    def tick(self, volume=DEEP):
        self.bars += 1
        self.sim.on_bars({s: Bar(f"t{self.bars:06d}", p, p, p, p, D(volume)) for s, p in PRICES.items()})

    def end_day(self):
        self.sim.end_of_session()

    def hold(self, quantity, symbol="NVDA"):
        self.broker.place_order(order("seed" + symbol, quantity, symbol=symbol))
        self.tick()

    def listed(self):
        return {o.client_order_id: o for o in self.broker.open_orders()}

    def held(self, symbol="NVDA"):
        return sum((p.quantity for p in self.broker.positions() if p.symbol == symbol), D(0))


def order(cid, quantity, side=Side.BUY, symbol="NVDA", limit=None):
    """A market order, or a limit order when ``limit`` is given."""
    kind = OrderType.MARKET if limit is None else OrderType.LIMIT
    return OrderRequest(symbol, side, kind, D(quantity), limit_price=None if limit is None else D(limit),
                        client_order_id=cid)


def resting(cid, quantity, symbol="NVDA"):
    return order(cid, quantity, symbol=symbol, limit=PRICES[symbol] - 4)    # below a flat market: never fills


def refused(call):
    """A refusal, however it is signalled (item 9): an error, or a REJECTED reply."""
    try:
        event = call()
    except (DuplicateOrderIdError, UnknownOrderError, OrderValidationError):
        return True
    return event.status is OrderStatus.REJECTED


# ---------------- the checks ----------------
def reads_are_never_older_than_a_reply(rig):                              # 1
    rig.broker.place_order(order("a", 10))
    rig.tick(FOUR_SHARES)
    filled = rig.broker.order_status("a").filled_quantity
    assert filled == 4
    assert rig.held() == filled
    state = rig.broker.account_state()
    assert state.positions == rig.broker.positions() and state.cash == 100_000 - filled * 100
    balance = rig.broker.balance()
    assert (balance.cash, balance.buying_power) == (state.cash, state.buying_power)


def a_final_status_stays_final(rig):                                      # 2
    rig.broker.place_order(order("done", 1))
    rig.broker.place_order(resting("pulled", 1))
    rig.broker.cancel_order("pulled")
    rig.broker.place_order(order("poor", 100_000))                        # far more than the cash: rejected
    assert rig.broker.order_status("poor").status is OrderStatus.REJECTED
    rig.tick()
    seen = {c: rig.broker.order_status(c).status for c in ("done", "pulled", "poor")}
    assert set(seen.values()) <= FINAL
    rig.broker.cancel_order("done")
    rig.tick()
    rig.end_day()
    assert {c: rig.broker.order_status(c).status for c in seen} == seen
    assert not set(seen) & set(rig.listed())


def a_cancel_reply_is_truthful(rig):                                      # 4
    rig.broker.place_order(resting("a", 5))
    reply = rig.broker.cancel_order("a")
    status, listed = rig.broker.order_status("a").status, "a" in rig.listed()
    if reply.status is OrderStatus.CANCELLED:
        assert status is OrderStatus.CANCELLED
    else:
        assert reply.status not in FINAL
    if status is OrderStatus.CANCELLED:                                   # whatever the reply said, the status
        assert not listed                                                 # and the list agree
    else:
        assert status not in FINAL and listed


def the_open_list_is_complete(rig):                                       # 5
    rig.broker.place_order(order("part", 10))
    rig.broker.place_order(OrderRequest("AAPL", Side.BUY, OrderType.STOP_LOSS, D(1), stop_price=D(210),
                                        client_order_id="stop"))          # above a flat market: never triggers
    rig.sim.place_order(resting("hand", 3, "AAPL"))                       # not through the broker under test
    rig.tick(FOUR_SHARES)
    first = rig.listed()
    assert set(first) == {"part", "stop", "hand"} and all(type(o) is OpenOrder for o in first.values())
    assert first["part"].quantity == 6 and first["hand"].quantity == 3    # what is still working
    assert {o.time_in_force for o in first.values()} == {TimeInForce.DAY}
    assert (first["hand"].symbol, first["hand"].side, first["hand"].order_type, first["hand"].limit_price) == (
        "AAPL", Side.BUY, OrderType.LIMIT, D(196))
    assert (first["stop"].order_type, first["stop"].stop_price) == (OrderType.STOP_LOSS, D(210))
    assert set(rig.listed()) == set(first)                                # the same ids on every read
    for cid in first:
        assert rig.broker.order_status(cid).status not in FINAL           # and the ids work for status
    rig.tick()
    assert set(rig.listed()) == {"stop", "hand"}                          # the finished order is filtered out
    rig.broker.cancel_order("hand")                                       # ...and a hand order's id for cancel
    rig.tick()
    assert set(rig.listed()) == {"stop"}
    assert rig.broker.order_status("hand").status is OrderStatus.CANCELLED


def an_order_that_outlives_the_day_is_not_listed_as_day(rig):             # 5
    rig.sim.place_order(resting(GTC_PREFIX + "1", 1))         # GTC where the simulator has such a thing
    before = rig.listed()
    rig.end_day()
    assert all(before[c].time_in_force is not TimeInForce.DAY for c in set(rig.listed()) & set(before))


def a_paged_read_misses_no_order_working_throughout(rig):                 # 5
    """Between two pages, after the first or after the second, one of five orders is cancelled, filled or filled in
    part, or a new one arrives. A broker whose list is one request has nothing to show here."""
    changes = [(change, n) for change in ("cancel", "fill", "part fill") for n in range(5)] + [("new order", None)]
    for after in (1, 2):
        for change, victim in changes:
            _read_while_the_list_changes(rig.again(), after, change, victim)


def _read_while_the_list_changes(rig, after, change, victim):
    ids = [f"o{n}" for n in range(5)]
    for n, cid in enumerate(ids):                                         # one to be filled is a market order
        to_fill = n == victim and change != "cancel"
        rig.sim.place_order(order(cid, 10) if to_fill else resting(cid, 10))
    real, asked = rig.sim.open_orders_page, []

    def page(token):
        reply = real(token)
        asked.append(token)
        if len(asked) == after:                                           # while the rest is still to be read
            if change == "cancel":
                rig.sim.cancel_order(ids[victim])
            elif change == "new order":
                rig.sim.place_order(resting("new", 10))
            else:
                rig.tick(DEEP if change == "fill" else FOUR_SHARES)
        return reply

    rig.sim.open_orders_page = page
    finished = {ids[victim]} if change in ("cancel", "fill") else set()
    missed = set(ids) - finished - set(rig.listed())
    assert not missed, (after, change, victim, sorted(missed))
    if getattr(rig.sim, "page_size", None):                               # the change did fall between two pages
        assert len(asked) > after


def filled_quantity_is_cumulative(rig):                                   # 6
    rig.broker.place_order(order("a", 10))
    seen = []
    for _ in range(3):
        rig.tick(FOUR_SHARES)
        seen.append(rig.broker.order_status("a").filled_quantity)
    assert seen == [4, 8, 10]


def a_repeated_id_is_refused(rig):                                        # 7
    first = order("a", 2)
    rig.broker.place_order(first)
    for again in (first, order("a", 3)):                                  # the same terms, then different ones
        assert refused(lambda: rig.broker.place_order(again))             # while it is working...
        assert [o.quantity for o in rig.listed().values()] == [D(2)]
        assert rig.broker.order_status("a").status not in FINAL           # ...and the original is unharmed
    rig.tick()
    for again in (first, order("a", 3)):
        assert refused(lambda: rig.broker.place_order(again))             # ...and after it has filled
        assert rig.broker.order_status("a").status is OrderStatus.FILLED
    rig.tick()
    assert rig.held() == 2 and rig.listed() == {}


def a_sell_beyond_the_holding_is_refused(rig):                            # 8
    rig.hold(10)
    assert refused(lambda: rig.broker.place_order(order("big", 11, Side.SELL)))
    rig.broker.place_order(order("most", 8, Side.SELL, limit=104))
    assert refused(lambda: rig.broker.place_order(order("more", 3, Side.SELL, limit=104)))
    assert set(rig.listed()) == {"most"}


def a_cancel_removes_only_its_order(rig):                                 # 10
    rig.broker.place_order(resting("a", 1))
    rig.broker.place_order(resting("b", 2))
    rig.broker.cancel_order("a")
    assert "b" in rig.listed()
    rig.tick()                                                            # a cancel may take until now (item 4)
    assert set(rig.listed()) == {"b"} and rig.broker.order_status("b").status not in FINAL


def an_unknown_id_is_reported_as_unknown(rig):                            # UnknownOrderError
    for call in (rig.broker.order_status, rig.broker.cancel_order):
        with pytest.raises(UnknownOrderError):
            call("nothing")


CHECKS = [reads_are_never_older_than_a_reply, a_final_status_stays_final, a_cancel_reply_is_truthful,
          the_open_list_is_complete, an_order_that_outlives_the_day_is_not_listed_as_day,
          a_paged_read_misses_no_order_working_throughout, filled_quantity_is_cumulative, a_repeated_id_is_refused,
          a_sell_beyond_the_holding_is_refused, a_cancel_removes_only_its_order, an_unknown_id_is_reported_as_unknown]


@pytest.mark.parametrize("wrap", [None, "faults", "limited", "pages", "harness"],
                         ids=["simulator", "fault wrapper", "limited", "limited, in pages",
                              "limited, over the fault wrapper"])
@pytest.mark.parametrize("check", CHECKS)
def test_the_broker_keeps_the_contract(check, wrap):
    check(Rig(wrap=wrap))


# ---------------- each check notices a broker that breaks its item ----------------
class LaggingPositions(SimBroker):
    seen = ()

    def on_bars(self, bars):
        self.seen = super().positions()          # always one bar behind
        return super().on_bars(bars)

    def positions(self):
        return self.seen


class ForgetsItWasFinished(SimBroker):
    def end_of_session(self):
        events = super().end_of_session()
        for cid, event in list(self._status.items()):
            self._status[cid] = replace(event, status=OrderStatus.ACCEPTED)
        return events


class SaysCancelledTooSoon(SimBroker):
    def cancel_order(self, cid):
        return replace(self.order_status(cid), status=OrderStatus.CANCELLED)      # ...and leaves it working


class ListsOriginalQuantity(SimBroker):
    def open_orders(self):
        return [self._listed(w.order, w.order.quantity) for w in self._working.values()]


class ReportsTheLastFillOnly(SimBroker):
    def order_status(self, cid):
        last = [f.quantity for f in self.fills if f.client_order_id == cid][-1:]
        return replace(super().order_status(cid), filled_quantity=last[0] if last else D(0))


class CancelsEverything(SimBroker):
    def cancel_order(self, cid):
        for other in list(self._working):
            super().cancel_order(other)
        return super().cancel_order(cid)


class NeverSaysUnknown(SimBroker):
    def order_status(self, cid):
        return self._status.get(cid) or self._emit(cid, OrderStatus.REJECTED)


class LeavesStopsOffTheList(SimBroker):
    def open_orders(self):
        return [o for o in super().open_orders() if o.stop_price is None]


class CannotCancelAHandOrder(SimBroker):
    def cancel_order(self, cid):
        if cid == "hand":
            return self.order_status(cid)
        return super().cancel_order(cid)


class ListsGtcAsDay(ChaosSim):
    def _time_in_force(self, o):
        return TimeInForce.DAY


class RejectsTheOriginalOnARepeat(SimBroker):
    def place_order(self, order):
        if order.client_order_id in self._working:
            return self._emit(order.client_order_id, OrderStatus.REJECTED, message="duplicate")
        return super().place_order(order)


class BringsRejectedOrdersToLife(SimBroker):
    def on_bars(self, bars):
        events = super().on_bars(bars)
        for cid, event in list(self._status.items()):
            if event.status is OrderStatus.REJECTED:
                self._status[cid] = replace(event, status=OrderStatus.ACCEPTED)
        return events


class AcceptsNewTermsUnderAnOldId(SimBroker):
    def place_order(self, order):
        old = self._orders.get(order.client_order_id)
        if old is not None and old != order:
            del self._orders[order.client_order_id]
        return super().place_order(order)


class SaysCancelledButStillListsIt(SimBroker):
    def cancel_order(self, cid):
        self._status[cid] = replace(self._status[cid], status=OrderStatus.CANCELLED)
        return OrderEvent(cid, OrderStatus.PENDING)


class LaggingBalance(SimBroker):
    seen = None

    def on_bars(self, bars):
        self.seen = super().balance()            # always one bar behind
        return super().on_bars(bars)

    def balance(self):
        return self.seen or super().balance()


class NumbersPagesByPosition(SimBroker):
    """Its token is the number of rows given, so an order that finishes between two pages shifts another out."""

    def open_orders_page(self, page):
        rows, start = self.open_orders(), int(page or 0)
        return rows[start:start + 2], str(start + 2) if start + 2 < len(rows) else None


class EndsWhenItsCursorIsGone(SimBroker):
    """Its token is the last id given. If that order has finished, it takes the list to be over."""

    def open_orders_page(self, page):
        rows = self.open_orders()
        ids = [o.client_order_id for o in rows]
        start = 0 if page is None else ids.index(page) + 1 if page in ids else len(ids)
        part = rows[start:start + 2]
        return part, part[-1].client_order_id if start + 2 < len(rows) else None


class EndsWhenTheNextOrderIsGone(SimBroker):
    """Its token is the id the next page starts with."""

    def open_orders_page(self, page):
        rows = self.open_orders()
        ids = [o.client_order_id for o in rows]
        start = 0 if page is None else ids.index(page) if page in ids else len(ids)
        return rows[start:start + 2], ids[start + 2] if start + 2 < len(rows) else None


class FallsBackToAPosition(SimBroker):
    """Starts after the last id given, and at a number of rows when that order has finished."""

    def open_orders_page(self, page):
        rows = self.open_orders()
        ids = [o.client_order_id for o in rows]
        last, count = page or (None, 0)
        start = ids.index(last) + 1 if last in ids else count
        part = rows[start:start + 2]
        return part, (part[-1].client_order_id, start + 2) if start + 2 < len(rows) else None


class NumbersPagesNewestFirst(SimBroker):
    def open_orders_page(self, page):
        rows, start = self.open_orders()[::-1], page or 0
        return rows[start:start + 2], start + 2 if start + 2 < len(rows) else None


class StopsAtTheCountItStartedWith(SimBroker):
    """Newest first, and no more rows in all than there were at the start: a new order pushes the oldest off."""

    def open_orders_page(self, page):
        given, total = page or ((), len(self.open_orders()))
        rest = [o for o in self.open_orders()[::-1] if o.client_order_id not in given]
        part = rest[:min(2, total - len(given))]
        given += tuple(o.client_order_id for o in part)
        return part, (given, total) if len(given) < total and len(rest) > len(part) else None


class AllowsForCancelsButNotFills(SimBroker):
    """Numbers its pages, and moves the number back for each order cancelled since, not for one filled."""

    cancelled = 0

    def cancel_order(self, cid):
        self.cancelled += 1
        return super().cancel_order(cid)

    def open_orders_page(self, page):
        rows = self.open_orders()
        number, before = page or (0, self.cancelled)
        start = max(0, number - (self.cancelled - before))
        part = rows[start:start + 2]
        return part, (start + 2, self.cancelled) if start + 2 < len(rows) else None


class AllowsForFillsButNotCancels(SimBroker):
    """The same the other way round."""

    def open_orders_page(self, page):
        rows = self.open_orders()
        number, before = page or (0, len(self.fills))
        start = max(0, number - (len(self.fills) - before))
        part = rows[start:start + 2]
        return part, (start + 2, len(self.fills)) if start + 2 < len(rows) else None


class NumbersOnlyItsLaterPages(SimBroker):
    """The second page starts after the last id given, as it should. Every later one starts at a number of rows."""

    def open_orders_page(self, page):
        rows = self.open_orders()
        if isinstance(page, str):
            placed = {cid: place for place, cid in enumerate(self._orders)}
            start = sum(placed[o.client_order_id] <= placed[page] for o in rows)
        else:
            start = page or 0
        part = rows[start:start + 2]
        if start + 2 >= len(rows):
            return part, None
        return part, part[-1].client_order_id if page is None else start + 2


class SortsByWhatIsLeft(SimBroker):
    """In order of what is still working, from the last row given: an order filled in part moves back past it."""

    def open_orders_page(self, page):
        def key(row):
            return row.quantity, row.client_order_id

        rest = sorted((o for o in self.open_orders() if page is None or key(o) > page), key=key)
        return rest[:2], key(rest[1]) if len(rest) > 2 else None


PAGERS_THAT_SKIP = [NumbersPagesByPosition, EndsWhenItsCursorIsGone, EndsWhenTheNextOrderIsGone, FallsBackToAPosition,
                    NumbersPagesNewestFirst, StopsAtTheCountItStartedWith, AllowsForCancelsButNotFills,
                    AllowsForFillsButNotCancels, NumbersOnlyItsLaterPages, SortsByWhatIsLeft]


BREAKERS = [
    (reads_are_never_older_than_a_reply, dict(sim_class=LaggingPositions)),
    (reads_are_never_older_than_a_reply, dict(sim_class=LaggingBalance)),
    (a_final_status_stays_final, dict(sim_class=ForgetsItWasFinished)),
    (a_final_status_stays_final, dict(sim_class=BringsRejectedOrdersToLife)),
    (a_cancel_reply_is_truthful, dict(sim_class=SaysCancelledTooSoon)),
    (a_cancel_reply_is_truthful, dict(sim_class=SaysCancelledButStillListsIt)),
    (the_open_list_is_complete, dict(sim_class=ListsOriginalQuantity)),
    (the_open_list_is_complete, dict(sim_class=LeavesStopsOffTheList)),
    (the_open_list_is_complete, dict(sim_class=CannotCancelAHandOrder)),
    (an_order_that_outlives_the_day_is_not_listed_as_day, dict(sim_class=ListsGtcAsDay)),
    *((a_paged_read_misses_no_order_working_throughout, dict(sim_class=pager, wrap="limited"))
      for pager in PAGERS_THAT_SKIP),
    (filled_quantity_is_cumulative, dict(sim_class=ReportsTheLastFillOnly)),
    (a_repeated_id_is_refused, dict(refuse_repeated_ids=False)),            # SimBroker's default
    (a_repeated_id_is_refused, dict(sim_class=RejectsTheOriginalOnARepeat)),
    (a_repeated_id_is_refused, dict(sim_class=AcceptsNewTermsUnderAnOldId)),
    (a_sell_beyond_the_holding_is_refused, dict(sim_class=ChaosSim)),       # accepts oversells on purpose
    (a_cancel_removes_only_its_order, dict(sim_class=CancelsEverything)),
    (an_unknown_id_is_reported_as_unknown, dict(sim_class=NeverSaysUnknown)),
]


def test_every_check_has_a_broker_that_breaks_it():
    assert list(dict.fromkeys(c for c, _ in BREAKERS)) == CHECKS


class CancelsOnTheNextBar(SimBroker):
    """Keeps the contract: item 4 lets a cancel take its time, if the order is reported as working meanwhile."""

    asked: frozenset = frozenset()

    def cancel_order(self, cid):
        if cid not in self._working:
            return super().cancel_order(cid)
        self.asked |= {cid}
        return OrderEvent(cid, OrderStatus.PENDING)

    def on_bars(self, bars):
        for cid in sorted(self.asked):
            super().cancel_order(cid)
        self.asked = frozenset()
        return super().on_bars(bars)


@pytest.mark.parametrize("check", CHECKS)
def test_a_broker_that_cancels_slowly_but_truthfully_passes(check):
    check(Rig(sim_class=CancelsOnTheNextBar))


@pytest.mark.parametrize("check,broken", BREAKERS)
def test_a_broken_broker_is_noticed(check, broken):
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        check(Rig(**broken))


# ---------------- the interface ----------------
def test_an_order_request_cannot_be_of_type_other():
    with pytest.raises(OrderValidationError, match="OTHER"):
        OrderRequest("NVDA", Side.BUY, OrderType.OTHER, D(1)).validate()


def test_a_reply_that_states_no_filled_quantity_does_not_say_zero():       # 6
    assert OrderEvent("x", OrderStatus.CANCELLED).filled_quantity is None


def test_an_open_order_makes_up_neither_an_id_nor_a_time_in_force():
    fields = dict(symbol="NVDA", side=Side.BUY, order_type=OrderType.OTHER, quantity=D(1))
    with pytest.raises(TypeError):
        OpenOrder(**fields, time_in_force=TimeInForce.UNKNOWN)
    with pytest.raises(TypeError):
        OpenOrder(**fields, client_order_id="x")


def test_an_open_order_may_describe_what_mizan_could_never_send():
    odd = OpenOrder(client_order_id="x", symbol="BRK.B 261218C", side=Side.BUY, order_type=OrderType.OTHER,
                    quantity=D("0.5"), time_in_force=TimeInForce.UNKNOWN)
    assert odd.limit_price is None and odd.stop_price is None


def test_the_fault_tests_hand_gtc_orders_are_listed_as_gtc():
    rig = Rig(sim_class=ChaosSim)
    rig.sim.place_order(resting(GTC_PREFIX + "1", 1))
    rig.sim.place_order(resting("hand2", 1))
    assert {c: o.time_in_force for c, o in rig.listed().items()} == {
        GTC_PREFIX + "1": TimeInForce.GTC, "hand2": TimeInForce.DAY}
    rig.end_day()
    assert set(rig.listed()) == {GTC_PREFIX + "1"}
