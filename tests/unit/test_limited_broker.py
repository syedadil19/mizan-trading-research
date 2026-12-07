"""The limited broker (``brokers/limited.py``): every request goes through the limiter before it reaches the broker,
each page of the open list included, and a broker whose page method does not go with its list is refused; counted a
second time here, at the broker, no limit is passed except by an emergency on a full long window (the limiter part of
check 12, ``docs/RISK-GUARD.md``; the guard's part waits for the new guard)."""
import random
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

import pytest
from chaos.broker import FaultyBroker
from chaos.sim import ChaosSim

from mizan.brokers.base import (
    BrokerRequestError,
    OpenOrder,
    OrderRequest,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    UnknownOrderError,
)
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import WEBULL_STRICTEST, Call, Caller, Limiter, LimiterError, Limits, RateLimited, Window
from mizan.data.bars import Bar
from mizan.execution.sim_broker import SimBroker

START = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.now, self.sleeps = 1000.0, 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps += 1
        assert self.sleeps < 100_000, "the limiter goes on sleeping"
        self.now += seconds

    def wall(self):
        return START + timedelta(seconds=self.now - 1000.0)


class PagedSim(SimBroker):
    """The open list in pages of ``page_size``, each its own request. A token is the id of the last order given, and
    the next page starts after that order's place among all orders ever placed, so an order that finishes between two
    pages moves no other (contract 5)."""

    page_size = 2

    def open_orders_page(self, page):
        placed = {cid: place for place, cid in enumerate(self._orders)}
        after = -1 if page is None else placed[page]
        rest = sorted((o for o in self.open_orders() if placed[o.client_order_id] > after),
                      key=lambda o: placed[o.client_order_id])
        rows = rest[:self.page_size]
        return rows, rows[-1].client_order_id if len(rest) > len(rows) else None


class Server(PagedSim):
    """Notes every request that reaches it: its kind, when it arrived and when the reply left. ``delay`` is how long
    a request takes; ``failing`` makes that kind of request raise ``error`` after it arrived."""

    def __init__(self, clock, delay=lambda: 0.0, **kw):
        super().__init__(D(1_000_000), settlement_sessions=0, **kw)
        self.clock, self.delay, self.log, self.failing, self._busy = clock, delay, [], None, False
        self.error = BrokerRequestError(500, "DOWN", "injected")

    def _hit(self, call, work):
        if self._busy:                    # the simulator reading itself while serving one request
            return work()
        arrived = self.clock.now
        self.clock.now += self.delay()
        self._busy = True
        try:
            if self.failing is call:
                raise self.error
            return work()
        finally:
            self._busy = False
            self.log.append((call, arrived, self.clock.now))

    def kinds(self):
        return [call for call, _, _ in self.log]

    def positions(self):
        return self._hit(Call.POSITIONS, super().positions)

    def balance(self):
        return self._hit(Call.BALANCE, super().balance)

    def open_orders_page(self, page):
        return self._hit(Call.ORDER_QUERY, lambda: super(Server, self).open_orders_page(page))

    def order_status(self, cid):
        return self._hit(Call.ORDER_QUERY, lambda: super(Server, self).order_status(cid))

    def preview_order(self, order):
        return self._hit(Call.PREVIEW, lambda: super(Server, self).preview_order(order))

    def place_order(self, order):
        return self._hit(Call.PLACE, lambda: super(Server, self).place_order(order))

    def cancel_order(self, cid):
        return self._hit(Call.CANCEL, lambda: super(Server, self).cancel_order(cid))


def resting(cid, symbol="NVDA"):
    return OrderRequest(symbol, Side.BUY, OrderType.LIMIT, D(1), limit_price=D(90), client_order_id=cid)


def build(*windows, delay=lambda: 0.0, orders=0):
    clock = Clock()
    server = Server(clock, delay)
    server.on_bar("NVDA", Bar("t1", D(100), D(100), D(100), D(100), D(1000)))
    for n in range(orders):
        SimBroker.place_order(server, resting(f"o{n}"))
    limiter = Limiter(Limits(windows), clock.monotonic, clock.sleep, clock.wall)
    return LimitedBroker(server, limiter), server, clock


def window(calls, limit, seconds=30, reserve=0):
    return Window("w", frozenset(calls), limit, seconds, reserve)


# ---------------- one call, one request of its kind ----------------
CALLS = [
    (lambda b: b.positions(), [Call.POSITIONS]),
    (lambda b: b.balance(), [Call.BALANCE]),
    (lambda b: b.account_state(), [Call.POSITIONS, Call.BALANCE]),
    (lambda b: b.open_orders(), [Call.ORDER_QUERY]),
    (lambda b: b.order_status("o0"), [Call.ORDER_QUERY]),
    (lambda b: b.preview_order(resting("p")), [Call.PREVIEW]),
    (lambda b: b.place_order(resting("new")), [Call.PLACE]),
    (lambda b: b.cancel_order("o0"), [Call.CANCEL]),
]
NAMES = ["positions", "balance", "account state", "open orders", "order status", "preview", "place", "cancel"]
CALLS_USED = sorted({call for _, expected in CALLS for call in expected}, key=lambda c: c.value)


@pytest.mark.parametrize("work,expected", CALLS, ids=NAMES)
def test_each_call_is_the_requests_of_its_kind_and_each_is_counted(work, expected):
    broker, server, _ = build(window(Call, 100), orders=1)
    work(broker)
    assert server.kinds() == expected
    assert sorted((c for c in Call for _ in broker.limiter.made(c)), key=str) == sorted(expected, key=str)


@pytest.mark.parametrize("work,expected", CALLS, ids=NAMES)
def test_a_request_the_limiter_refuses_never_reaches_the_broker(work, expected):
    broker, server, _ = build(window(Call, 1), orders=1)
    broker.place_order(resting("first"))                                  # the only place there is
    reached = len(server.log)
    with pytest.raises(RateLimited):
        work(broker)
    assert len(server.log) == reached
    listed = [o.client_order_id for o in SimBroker.open_orders(server)]
    assert listed == ["o0", "first"]                                      # nothing placed, nothing cancelled


def test_the_replies_are_the_brokers_own():
    broker, server, _ = build(window(Call, 100), orders=1)
    assert broker.positions() == SimBroker.positions(server)
    assert broker.balance() == SimBroker.balance(server)
    assert broker.account_state() == SimBroker.account_state(server)
    assert broker.open_orders() == SimBroker.open_orders(server)
    assert broker.order_status("o0") == SimBroker.order_status(server, "o0")
    assert broker.place_order(resting("n")).status is OrderStatus.ACCEPTED
    assert broker.cancel_order("n").status is OrderStatus.CANCELLED
    with pytest.raises(UnknownOrderError):
        broker.order_status("nothing")


def test_an_account_state_that_cannot_read_both_gives_neither():
    broker, server, _ = build(window(Call, 100))
    server.failing = Call.BALANCE
    with pytest.raises(BrokerRequestError):
        broker.account_state()
    assert server.kinds() == [Call.POSITIONS, Call.BALANCE]


class Unforeseen(Exception):
    pass


ERRORS = {
    **{f"status {status}": BrokerRequestError(status, "INJECTED", "injected") for status in (404, 417, 429, 500, 503)},
    **{cls.__name__: cls("injected") for cls in (TimeoutError, ConnectionError, OSError, RuntimeError,
                                                 NotImplementedError, AttributeError, ValueError, Unforeseen)},
}


@pytest.mark.parametrize("error", ERRORS.values(), ids=ERRORS)
@pytest.mark.parametrize("work,expected", CALLS, ids=NAMES)
def test_a_request_that_fails_is_not_made_again_and_its_error_comes_through(work, expected, error):
    broker, server, _ = build(window(Call, 100), orders=1)
    server.failing, server.error = expected[-1], error
    with pytest.raises(type(error)) as raised:
        work(broker)
    assert raised.value is error
    assert server.kinds() == expected                                     # a send above all
    assert len(broker.limiter.made(expected[-1])) == 1                    # and the failed one keeps its place


def test_a_broker_whose_list_is_one_page_is_asked_once():
    clock = Clock()
    sim = SimBroker(D(1000))
    broker = LimitedBroker(sim, Limiter(Limits((window(Call, 100),)), clock.monotonic, clock.sleep, clock.wall))
    assert broker.open_orders() == [] and len(broker.limiter.made(Call.ORDER_QUERY)) == 1


def test_the_simulator_gives_its_whole_list_as_one_page():
    _, server, _ = build(orders=3)
    assert SimBroker.open_orders_page(server, None) == (SimBroker.open_orders(server), None)
    with pytest.raises(ValueError, match="no such page"):
        SimBroker.open_orders_page(server, "o0")


# ---------------- a wrapper in between must pass pages on ----------------
class PassesTheListOn:
    """A wrapper that passes the list on and knows nothing of pages."""

    def __init__(self, inner):
        self.inner = inner

    def open_orders(self):
        return self.inner.open_orders()


def test_a_broker_that_does_not_offer_pages_is_refused():
    clock = Clock()
    hiding = PassesTheListOn(PagedSim(D(1000)))
    with pytest.raises(TypeError, match="open_orders_page"):
        LimitedBroker(hiding, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    hiding.open_orders_page = None                                        # named, but nothing that can be called
    with pytest.raises(TypeError, match="open_orders_page"):
        LimitedBroker(hiding, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))


class ChangesOnlyItsList(SimBroker):
    """Its list now takes work of its own, and the page method it inherits knows nothing of it."""

    def open_orders(self):
        return super().open_orders()


class ChangesOnlyItsListOfPages(PagedSim):
    def open_orders(self):
        return super().open_orders()


class PassesAnythingOn:
    """Hands every name it lacks to the broker inside, its page method included."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def open_orders(self):
        return self.inner.open_orders()


class ChangesNeither(PagedSim):
    pass


class ChangesOnlyItsPages(ChangesNeither):
    def open_orders_page(self, page):
        return super().open_orders_page(page)


class ChangesBoth(ChangesOnlyItsPages):
    def open_orders(self):
        return super().open_orders()

    def open_orders_page(self, page):
        return super().open_orders_page(page)


def given_to_one_object_only():
    hiding = PassesTheListOn(PagedSim(D(1000)))
    hiding.open_orders_page = hiding.inner.open_orders_page
    return hiding


def taken_from_one_object():
    sim = PagedSim(D(1000))
    sim.open_orders_page = None
    return sim


REFUSED = {
    "inherits the simulator's pages": lambda: ChangesOnlyItsList(D(1000)),
    "inherits another broker's pages": lambda: ChangesOnlyItsListOfPages(D(1000)),
    "passes any name on": lambda: PassesAnythingOn(PagedSim(D(1000))),
    "a page method on one object only": given_to_one_object_only,
    "a page method taken from one object": taken_from_one_object,
}


@pytest.mark.parametrize("make", REFUSED.values(), ids=REFUSED)
def test_a_broker_whose_page_method_does_not_go_with_its_list_is_refused(make):
    with pytest.raises(TypeError, match="open_orders_page"):
        LimitedBroker(make(), Limiter(Limits(()), lambda: 0.0, lambda s: None, datetime.now))


@pytest.mark.parametrize("sim_class", [SimBroker, PagedSim, ChaosSim, ChangesNeither, ChangesOnlyItsPages,
                                       ChangesBoth])
def test_a_broker_whose_page_method_goes_with_its_list_is_taken(sim_class):
    limiter = Limiter(Limits(()), lambda: 0.0, lambda s: None, datetime.now)
    assert LimitedBroker(sim_class(D(1000)), limiter).open_orders() == []


def test_each_page_that_comes_through_a_wrapper_is_counted():
    broker, server, _ = build(window(Call, 100), orders=7)
    through = LimitedBroker(FaultyBroker(server, lambda: None), broker.limiter)
    assert len(through.open_orders()) == 7
    assert server.kinds() == [Call.ORDER_QUERY] * 4 and len(broker.limiter.made(Call.ORDER_QUERY)) == 4


# ---------------- pages ----------------
@pytest.mark.parametrize("orders,pages", [(0, 1), (1, 1), (2, 1), (3, 2), (7, 4)])
def test_every_page_is_a_request_of_its_own_and_the_whole_list_comes_back(orders, pages):
    broker, server, _ = build(window(Call, 100), orders=orders)
    rows = broker.open_orders()
    assert [o.client_order_id for o in rows] == [f"o{n}" for n in range(orders)]
    assert server.kinds() == [Call.ORDER_QUERY] * pages and len(broker.limiter.made(Call.ORDER_QUERY)) == pages


def test_pages_wait_out_a_short_window_one_by_one():
    broker, server, clock = build(window({Call.ORDER_QUERY}, 2, seconds=2), orders=7)
    assert len(broker.open_orders()) == 7
    arrivals = [t - 1000.0 for _, t, _ in server.log]
    assert arrivals == [0, 0, 2, 2] and clock.sleeps == 1 + 0


def test_a_page_the_limiter_refuses_fails_the_whole_list():
    broker, server, _ = build(window({Call.ORDER_QUERY}, 2), orders=7)
    with pytest.raises(RateLimited):
        broker.open_orders()
    assert len(server.log) == 2


ROW = OpenOrder(client_order_id="a", symbol="NVDA", side=Side.BUY, order_type=OrderType.LIMIT, quantity=D(1),
                time_in_force=TimeInForce.DAY, limit_price=D(90))


class HandPages:
    """Pages written out by hand: ``replies[token]`` is a page's reply, or the error asking for it raises. It counts
    the calls of ``open_orders``, which the limited broker must never make."""

    def __init__(self, replies):
        self.replies, self.asked, self.whole = replies, [], 0

    def open_orders(self):
        self.whole += 1
        return []

    def open_orders_page(self, page):
        self.asked.append(page)
        reply = self.replies[page]
        if isinstance(reply, Exception):
            raise reply
        return reply


def limited(inner):
    return LimitedBroker(inner, Limiter(Limits((window(Call, 100, seconds=2),)), lambda: 0.0, lambda s: None,
                                        datetime.now))


@pytest.mark.parametrize("before", [0, 1, 2], ids=["the first page", "the second", "the third"])
@pytest.mark.parametrize("error", ERRORS.values(), ids=ERRORS)
def test_a_page_that_fails_gives_no_rows_and_nothing_more_is_read(error, before):
    tokens = [None, "a", "b"]
    replies = {token: ([ROW], tokens[n + 1]) for n, token in enumerate(tokens[:before])}
    inner = HandPages({**replies, tokens[before]: error})
    broker = limited(inner)
    with pytest.raises(type(error)) as raised:
        broker.open_orders()
    assert raised.value is error
    assert inner.asked == tokens[:before + 1] and inner.whole == 0
    assert len(broker.limiter.made(Call.ORDER_QUERY)) == before + 1


def test_every_row_of_every_page_is_kept_as_given_and_nothing_else_is_read():
    no_id, no_quantity = replace(ROW, client_order_id=""), replace(ROW, quantity=None)
    nameless = replace(ROW, symbol=None, side=None)
    inner = HandPages({None: ([no_id, no_id, ROW], "a"), "a": ([], "b"), "b": ([no_quantity, nameless], "c"),
                       "c": ([no_id, ROW, no_quantity], None)})
    assert limited(inner).open_orders() == [no_id, no_id, ROW, no_quantity, nameless, no_id, ROW, no_quantity]
    assert inner.asked == [None, "a", "b", "c"] and inner.whole == 0


def test_two_rows_that_are_the_same_are_both_kept():
    broker, server, _ = build(window(Call, 100), orders=1)
    row = SimBroker.open_orders(server)[0]
    pages = {None: ([row], "next"), "next": ([row, row], None)}
    server.open_orders_page = pages.__getitem__
    assert broker.open_orders() == [row, row, row]                        # the order list counts each of them


def test_a_deadline_bounds_the_whole_list_through_the_pages():
    broker, server, _ = build(window({Call.ORDER_QUERY}, 1, seconds=2), orders=7)
    with broker.limiter.asking(Caller.SELL, within=3), pytest.raises(RateLimited, match="deadline"):
        broker.open_orders()
    assert len(server.log) == 2


class Looping:
    """Gives the pages ``tokens`` one after another, whatever is asked."""

    def __init__(self, tokens):
        self.tokens, self.asked = iter(tokens), []

    def open_orders_page(self, page):
        self.asked.append(page)
        return [], next(self.tokens)


@pytest.mark.parametrize("tokens,asked", [(["a", "a"], 2), (["a", "b", "a"], 3)], ids=["itself", "an earlier one"])
def test_a_page_token_that_comes_again_is_a_fault_not_a_longer_list(tokens, asked):
    clock = Clock()
    inner = Looping(tokens)
    broker = LimitedBroker(inner, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    with pytest.raises(BrokerRequestError, match="again"):
        broker.open_orders()
    assert len(inner.asked) == asked


def test_an_empty_page_token_does_not_end_the_list():
    clock = Clock()
    inner = Looping(["", None])
    broker = LimitedBroker(inner, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    assert broker.open_orders() == [] and inner.asked == [None, ""]       # only None says there is no more


def test_a_list_that_does_not_end_is_given_up_after_a_hundred_pages():
    clock = Clock()
    inner = Looping(str(n) for n in range(1000))
    broker = LimitedBroker(inner, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    with pytest.raises(BrokerRequestError, match="did not end"):
        broker.open_orders()
    assert len(inner.asked) == 100


def test_a_list_of_exactly_a_hundred_pages_is_taken():
    clock = Clock()
    inner = Looping([*(str(n) for n in range(99)), None])
    broker = LimitedBroker(inner, Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    assert broker.open_orders() == [] and len(inner.asked) == 100


def test_rows_of_every_page_are_open_orders():
    broker, _, _ = build(window(Call, 100), orders=5)
    assert all(type(o) is OpenOrder for o in broker.open_orders())


# ---------------- counted a second time, at the broker ----------------
def places(w, caller):
    return w.limit - {Caller.GENERAL: w.reserve, Caller.SELL: w.emergency_reserve, Caller.EMERGENCY: 0}[caller]


def test_random_use_never_passes_a_limit_at_the_broker_except_by_an_emergency_on_a_full_long_window():
    reached = Counter()
    for seed in range(40):
        play(seed, reached)
    wanted = ["refused", "emergency past a full long window", "a sell on the reserve", "a list in several pages",
              "a list cut off by the limiter", *(f"reached the broker: {call.value}" for call in CALLS_USED)]
    assert not [path for path in wanted if not reached[path]], reached


def play(seed, reached):
    """Random calls by random callers, some with a deadline, requests taking time. After each, every request that
    reached the broker is judged by its arrival against every window, and the limiter must count exactly those."""
    rng = random.Random(seed)
    broker, server, clock = build(*WEBULL_STRICTEST.windows, delay=lambda: rng.choice([0, 0.125, 0.5, 2]), orders=3)
    horizon = max(w.seconds for w in WEBULL_STRICTEST.windows)
    judged = 0
    for step in range(120):
        clock.now += rng.choice([0, 0, 0, 0.5, 1, 5, 20])
        caller = rng.choice(list(Caller))
        name = rng.choice([*NAMES, "positions", "balance", "open orders"])
        work = {**dict(zip(NAMES, (w for w, _ in CALLS), strict=True)),
                "place": lambda b, n=step: b.place_order(resting(f"s{n}")),
                "cancel": lambda b: b.cancel_order("o1")}[name]
        refused = False
        try:
            with broker.limiter.asking(caller, within=rng.choice([None, None, 3, 30])):
                work(broker)
        except LimiterError:
            refused = True
            reached["refused"] += 1
        new = server.log[judged:]
        reached["a list in several pages"] += name == "open orders" and len(new) > 1
        reached["a list cut off by the limiter"] += name == "open orders" and refused and bool(new)
        for call, arrived, _ in new:
            reached[f"reached the broker: {call.value}"] += 1
            for w in WEBULL_STRICTEST.windows:
                if call not in w.calls:
                    continue
                earlier = sum(1 for c, a, _ in server.log[:judged] if c in w.calls and arrived - a < w.seconds)
                if earlier >= places(w, caller):
                    assert caller is Caller.EMERGENCY and w.seconds > 5, (seed, step, w.name, caller, earlier)
                    reached["emergency past a full long window"] += 1
                beyond_buys = w.reserve > 0 and earlier >= w.limit - w.reserve
                reached["a sell on the reserve"] += caller is Caller.SELL and beyond_buys
            judged += 1
        for call in Call:                                                 # every request is counted, and no other
            seen = sum(1 for c, _, ended in server.log if c is call and ended + horizon > clock.now)
            assert len(broker.limiter.made(call)) == seen, (seed, step, call)


@pytest.mark.parametrize("before", [0, 1, 2], ids=["the first page", "the second", "the third"])
@pytest.mark.parametrize("error", ERRORS.values(), ids=ERRORS)
def test_a_part_of_the_list_comes_with_why_it_is_not_whole(error, before):
    tokens = [None, "a", "b"]
    replies = {token: ([ROW], tokens[n + 1]) for n, token in enumerate(tokens[:before])}
    inner = HandPages({**replies, tokens[before]: error})
    rows, why = limited(inner).open_orders_partial()
    assert rows == [ROW] * before and why is error
    assert inner.asked == tokens[:before + 1] and inner.whole == 0


def test_a_whole_list_has_nothing_to_explain():
    inner = HandPages({None: ([ROW], "a"), "a": ([ROW], None)})
    assert limited(inner).open_orders_partial() == ([ROW, ROW], None)


def test_a_page_the_limiter_refuses_leaves_the_rows_before_it():
    broker, server, _ = build(window({Call.ORDER_QUERY}, 2), orders=7)
    rows, why = broker.open_orders_partial()
    assert len(rows) == 4 and isinstance(why, RateLimited) and len(server.log) == 2


@pytest.mark.parametrize("tokens,read,words", [(["a", "a"], 2, "again"), ([str(n) for n in range(200)], 100, "end")],
                         ids=["a token again", "no end"])
def test_a_list_gone_wrong_gives_every_row_it_read(tokens, read, words):
    class Rows(Looping):
        def open_orders_page(self, page):
            return [ROW], super().open_orders_page(page)[1]

    clock = Clock()
    broker = LimitedBroker(Rows(tokens), Limiter(Limits(()), clock.monotonic, clock.sleep, clock.wall))
    rows, why = broker.open_orders_partial()
    assert len(rows) == read and isinstance(why, BrokerRequestError) and words in str(why)
