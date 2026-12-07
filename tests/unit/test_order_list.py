"""The new guard's order list: one test for each part of rule 2 (``docs/RISK-GUARD.md``), and random
sequences against the simulator for checks 14 and 15 (see ``play``)."""
import random
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

import pytest
from chaos.sim import GTC_PREFIX, ChaosSim

from mizan.brokers.base import (
    OpenOrder,
    OrderEvent,
    OrderRequest,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    UnknownOrderError,
)
from mizan.data.bars import Bar
from mizan.risk import state as state_module
from mizan.risk.order_list import MOST_SHARES, NO_SUCH_ORDER, Ending, OrderList, ReleaseRefused
from mizan.risk.session import NY, load_calendar
from mizan.risk.state import GuardState, load_state, save_state

CAL = load_calendar()


def at(day, hour=10, minute=0, month=11, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=NY)


# 24 and 25 Nov 2026 are normal sessions, 26 is Thanksgiving, 27 closes at 13:00.
TUE, WED, FRI = at(24), at(25), at(27)
SECOND = timedelta(seconds=1)


def order(cid="a", quantity=10, side=Side.SELL, symbol="NVDA", kind=OrderType.LIMIT, limit=104, stop=None):
    return OrderRequest(symbol, side, kind, D(quantity), limit_price=None if limit is None else D(limit),
                        stop_price=None if stop is None else D(stop), client_order_id=cid)


def row(cid="a", quantity=10, side=Side.SELL, symbol="NVDA", kind=OrderType.LIMIT, tif=TimeInForce.DAY, limit=104,
        stop=None):
    number = lambda v: D(v) if isinstance(v, int) else v  # noqa: E731
    return OpenOrder(client_order_id=cid, symbol=symbol, side=side, order_type=kind, quantity=number(quantity),
                     time_in_force=tif, limit_price=number(limit), stop_price=number(stop))


def says(cid="a", status=OrderStatus.FILLED, filled=None):
    return OrderEvent(cid, status, filled)


def listed(*rows, now=TUE):
    out = OrderList()
    out.seen(rows, now)
    return out


def sent(*orders, now=TUE):
    out = OrderList()
    for o in orders:
        out.sending(o, now, exit_order=o.client_order_id.startswith("flatten"))
        out.send_ended(o.client_order_id, now)
    return out


def expire(book, cid="a", answer=NO_SUCH_ORDER, shown=(), now=WED):
    """An expiry as the guard runs it: a mark, a fresh open read that shows the ids ``shown`` (None: the read failed,
    so this operation has none), then the status answer."""
    since = book.mark()
    if shown is not None:
        book.seen([row(i) for i in shown], now)
    return book.expire(cid, answer, now, CAL, read_since=since)


def release(book, cid="a", answer=NO_SUCH_ORDER, shown=(), now=TUE, reason="checked", override=False):
    """An operator's release, run the same way."""
    since = book.mark()
    if shown is not None:
        book.seen([row(i) for i in shown], now)
    return book.release(cid, answer, now, reason, override, read_since=since)


def ids(entries):
    return sorted(e.client_order_id for e in entries)


# ---------------- joining ----------------
def test_an_order_joins_when_it_is_sent_before_any_read_shows_it():
    book = OrderList()
    book.sending(order("a", 7), TUE)
    e = book.get("a")
    assert (e.symbol, e.side, e.order_type, e.quantity, e.limit_price) == (
        "NVDA", Side.SELL, OrderType.LIMIT, D(7), D(104))
    assert (e.time_in_force, e.joined, e.sent, e.last_working) == (TimeInForce.DAY, TUE, None, None)
    assert (e.symbols, e.foreign, e.sent_quantity, e.send_refused_by_broker) == ({"NVDA"}, False, D(7), False)
    assert ids(book.counting()) == ["a"]
    book.send_ended("a", TUE + timedelta(seconds=3))
    assert book.get("a").sent == TUE + timedelta(seconds=3) and book.get("a").last_working is None


def test_an_id_already_listed_or_finished_today_cannot_be_sent():
    book = sent(order("a"))
    with pytest.raises(ValueError, match="listed already"):
        book.sending(order("a"), TUE)
    book.status("a", says("a"), TUE)
    with pytest.raises(ValueError, match="finished today"):
        book.sending(order("a"), at(24, 23, 59))
    with pytest.raises(ValueError):
        book.sending(order(""), TUE)


def test_an_order_that_could_never_be_sent_is_not_listed():
    book = OrderList()
    with pytest.raises(ValueError, match="symbol"):
        book.sending(order("a", symbol=""), TUE)
    assert book.entries() == ()


@pytest.mark.parametrize("change,exit_order,why", [
    (dict(side="SELL"), False, "listed kinds"), (dict(order_type="LIMIT"), False, "listed kinds"),
    (dict(quantity=10), False, "usable"), (dict(quantity=None), False, "usable"),
    (dict(quantity=D("NaN")), False, "usable"), (dict(quantity=MOST_SHARES * 10), False, "usable"),
    (dict(limit_price=104), False, "usable"), (dict(stop_price=1.5), False, "usable"),
    (dict(client_order_id="flattenA"), False, "starts"), (dict(), True, "starts"),
    (dict(client_order_id="flattenA", side=Side.BUY), True, "an exit is a sell"),
    (dict(limit_price=None), False, "requires limit_price"), (dict(quantity=D("1.5")), False, "fractional"),
], ids=["side as text", "type as text", "whole number", "no quantity", "not a number", "absurd", "whole price",
        "fraction price", "ordinary with an exit id", "exit with another id", "exit that buys", "limit without price",
        "part of a share"])
def test_an_order_the_list_could_not_keep_as_sent_is_refused(change, exit_order, why):
    book = OrderList()
    with pytest.raises(ValueError, match=why):
        book.sending(replace(order("a"), **change), TUE, exit_order=exit_order)
    assert book.entries() == ()


def test_an_order_the_open_list_shows_joins_hand_placed_ones_included():
    book = listed(row("hand", 3, tif=TimeInForce.GTC))
    e = book.get("hand")
    assert (e.quantity, e.time_in_force, e.joined, e.last_working, e.sent) == (D(3), TimeInForce.GTC, TUE, TUE, None)
    assert e.sent_quantity is None


def test_every_read_updates_what_is_still_working_and_when_it_was_seen():
    book = sent(order("a", 10))
    book.seen([row("a", 10)], at(24, 11))
    book.seen([row("a", 4, limit=106)], at(24, 12))
    e = book.get("a")
    assert (e.quantity, e.limit_price, e.joined, e.last_working) == (D(4), D(106), TUE, at(24, 12))
    assert e.sent_quantity == D(10)
    book.seen([row("a", 4)], at(24, 11, 30))                      # the clock stepped back: the later stamp stays
    assert book.get("a").last_working == at(24, 12)


def test_an_order_a_later_read_does_not_show_stays_with_the_last_quantity_seen():
    book = listed(row("a", 4))
    book.seen([], at(24, 11))
    assert book.get("a").quantity == D(4)
    assert book.reserving("NVDA", D(10), read_since=book.mark()) == ((book.get("a"), D(4)),)


# ---------------- leaving: a final status ----------------
@pytest.mark.parametrize("status", [OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED])
def test_a_status_read_that_reports_it_final_removes_an_order(status):
    book = listed(row("a"))
    assert book.status("a", says("a", status), TUE) is True
    assert book.get("a") is None and book.entries() == ()


@pytest.mark.parametrize("answer", [
    None, NO_SUCH_ORDER, says("b"), OrderEvent("a", "FILLED"), "FILLED",
], ids=["not read", "no such order", "another order", "status as text", "not an event"])
def test_nothing_else_a_status_read_brings_removes_or_changes_an_order(answer):
    book = listed(row("a"))
    before = book.get("a")
    assert book.status("a", answer, at(24, 12)) is False and book.get("a") == before


@pytest.mark.parametrize("status", [OrderStatus.PENDING, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED])
def test_an_unfinished_status_counts_as_seen_working_but_changes_no_quantity(status):
    book = listed(row("a", 10))
    assert book.status("a", says("a", status, D(6)), at(24, 12)) is False
    assert (book.get("a").quantity, book.get("a").last_working) == (D(10), at(24, 12))


def test_a_cancel_asked_for_is_noted_and_removes_nothing():
    book = listed(row("a"))
    book.cancel_asked("a", at(24, 11))
    book.cancel_asked("nothing", at(24, 11))
    assert book.get("a").cancel_asked == at(24, 11) and ids(book.counting()) == ["a"]


def test_an_id_that_left_as_final_is_ignored_for_the_rest_of_that_day_only():
    book = listed(row("a"))
    book.status("a", says("a"), TUE)
    book.seen([row("a")], at(24, 23, 59))                         # a lagging list
    assert book.get("a") is None and book.knows("a")
    book.seen([row("a")], at(25, 0, 0))                           # the next day it is believed again
    assert book.get("a") is not None


def test_a_finished_exit_stays_counting_nothing_until_it_is_reported():
    exit_ = "flattenNVDA20261124"
    book = sent(order(exit_, 10))
    assert book.status(exit_, says(exit_, OrderStatus.CANCELLED, D(4)), TUE) is True
    assert book.get(exit_).ended == Ending(OrderStatus.CANCELLED, D(4))
    assert book.counting() == () and book.reserving("NVDA", D(10), read_since=book.mark()) == ()
    assert book.buys() == ()
    assert ids(book.ended_exits()) == [exit_]
    book.seen([row(exit_)], at(24, 11))                           # a lagging list does not bring it back
    assert book.counting() == ()
    assert book.status(exit_, says(exit_, OrderStatus.FILLED), at(24, 11)) is False
    book.reported(exit_)
    assert book.entries() == () and book.knows(exit_)


@pytest.mark.parametrize("how", ["status", "release"])
def test_no_later_read_changes_a_final_ending_on_any_day(how):
    book = sent(order("flattenA", 10))
    answer = says("flattenA", OrderStatus.CANCELLED, D(6))
    if how == "status":
        book.status("flattenA", answer, TUE)
    else:
        release(book, "flattenA", answer)
    before = book.get("flattenA")
    for day in (at(24, 23), WED, FRI):
        book.seen([row("flattenA", 4)], day)                      # a lagging list, also after the id is forgotten
        assert book.status("flattenA", says("flattenA", OrderStatus.ACCEPTED), day) is False
    assert book.entries() == (before,) and book.counting() == ()


def test_the_quantity_sent_is_kept_so_what_did_not_fill_can_be_worked_out():
    book = sent(order("flattenA", 10))
    book.seen([row("flattenA", 4)], TUE)
    book.status("flattenA", says("flattenA", OrderStatus.CANCELLED, D(6)), TUE)
    e = book.get("flattenA")
    assert (e.sent_quantity, e.quantity, e.sent_quantity - e.ended.filled) == (D(10), D(4), D(4))


@pytest.mark.parametrize("filled", [None, D("NaN"), D(-1), 4.0, MOST_SHARES * 10])
def test_an_unusable_fill_figure_on_a_finished_exit_is_recorded_as_not_stated(filled):
    book = sent(order("flattenX", 10))
    book.status("flattenX", says("flattenX", filled=filled), TUE)
    assert book.get("flattenX").ended == Ending(OrderStatus.FILLED, None)


def test_a_stated_fill_of_zero_is_kept_and_reporting_leaves_unfinished_orders():
    book = sent(order("flattenX", 10), order("b", 1))
    book.status("flattenX", says("flattenX", OrderStatus.REJECTED, D(0)), TUE)
    assert book.get("flattenX").ended.filled == D(0)
    book.reported("b")
    book.reported("nothing")
    assert book.get("b") is not None


# ---------------- leaving: a refused send ----------------
@pytest.mark.parametrize("nothing_was_sent", [True, False])
def test_a_definite_refusal_removes_an_ordinary_order_and_the_id_may_not_be_reused_by_the_list(nothing_was_sent):
    book = sent(order("a"))
    assert book.send_refused("a", nothing_was_sent=nothing_was_sent) is True
    assert book.get("a") is None and not book.knows("a")          # the guard's id ledger stops the reuse


def test_only_an_error_before_anything_was_sent_removes_an_exit():
    book = sent(order("flattenA"), order("flattenB"))
    assert book.send_refused("flattenA", nothing_was_sent=False) is False
    assert book.send_refused("flattenB", nothing_was_sent=True) is True
    assert ids(book.counting()) == ["flattenA"]


@pytest.mark.parametrize("shown_first", [False, True])
def test_a_brokers_refusal_of_an_exit_is_noted_and_stays_with_its_ending(shown_first):
    book = sent(order("flattenA"))
    if shown_first:
        book.seen([row("flattenA")], TUE)                         # an earlier order under the same id
    assert book.send_refused("flattenA", nothing_was_sent=False) is False
    assert book.get("flattenA").send_refused_by_broker
    book.status("flattenA", says("flattenA", filled=D(10)), TUE)
    assert book.get("flattenA").send_refused_by_broker            # so the report can say whose ending it may be


def test_a_refusal_never_removes_an_order_a_read_has_shown_working_or_one_not_listed():
    book = sent(order("a"), order("b"))
    book.seen([row("a")], at(24, 11))
    book.status("b", says("b", OrderStatus.ACCEPTED), at(24, 11))
    assert not book.send_refused("a", nothing_was_sent=True)
    assert not book.send_refused("b", nothing_was_sent=True)
    assert not book.send_refused("nothing", nothing_was_sent=True) and ids(book.counting()) == ["a", "b"]


# ---------------- leaving: release ----------------
@pytest.mark.parametrize("cid", ["a", "flattenA"])
@pytest.mark.parametrize("final", [False, True], ids=["no such order", "final"])
def test_release_ends_an_unshown_order_whose_status_is_final_or_unknown_to_the_broker(cid, final):
    book = sent(order(cid, 5))
    answer = says(cid, OrderStatus.CANCELLED, D(2)) if final else NO_SUCH_ORDER
    released = release(book, cid, answer)
    assert released.sent_quantity == D(5) and book.counting() == () and book.knows(cid) is final
    if final and cid == "flattenA":                               # how an exit ended is kept for the report
        assert released.ended == Ending(OrderStatus.CANCELLED, D(2)) and book.entries() == (released,)
        book.reported(cid)
    assert book.entries() == ()


@pytest.mark.parametrize("answer,shown,reason,override", [
    (NO_SUCH_ORDER, {"a"}, "r", False),
    (None, {"a"}, "r", True),
    (says("a", OrderStatus.ACCEPTED), set(), "r", False),
    (says("a", OrderStatus.PARTIALLY_FILLED), set(), "r", True),   # a working status beats the override
    (None, set(), "r", False),
    (says("b"), set(), "r", False),
    (NO_SUCH_ORDER, set(), "  ", False),
    (NO_SUCH_ORDER, None, "r", True),
], ids=["on the list", "on the list with override", "working", "working with override", "unread",
        "reply about another", "no reason", "open list unread"])
def test_release_is_refused_and_the_order_stays(answer, shown, reason, override):
    book = sent(order("a"))
    with pytest.raises(ReleaseRefused):
        release(book, "a", answer, shown, TUE, reason, override)
    assert ids(book.counting()) == ["a"]


@pytest.mark.parametrize("answer", [None, says("b")], ids=["unread", "reply about another"])
def test_release_with_no_usable_status_needs_the_override(answer):
    book = sent(order("a"))
    release(book, "a", answer, override=True)
    assert book.entries() == ()


def test_release_needs_an_unfinished_listed_order():
    book = sent(order("flattenA"))
    book.status("flattenA", says("flattenA"), TUE)
    for cid in ("flattenA", "nothing"):
        with pytest.raises(ReleaseRefused, match="not an unfinished listed order"):
            release(book, cid, override=True)


def test_a_released_order_shown_again_rejoins_unless_it_was_released_as_final_today():
    book = sent(order("lost"), order("done"))
    release(book, "lost")
    release(book, "done", says("done"))
    book.seen([row("lost"), row("done")], at(24, 11))
    assert ids(book.counting()) == ["lost"]


# ---------------- the open read that release, expiry and an exit's shares rest on ----------------
def refused(book, cid="a", read_since=0, now=FRI):
    """Neither a release nor an expiry may use the latest read."""
    with pytest.raises(ReleaseRefused, match="no open list read in this operation"):
        book.release(cid, NO_SUCH_ORDER, now, "r", True, read_since=read_since)
    assert book.expire(cid, NO_SUCH_ORDER, now, CAL, read_since=read_since) is False
    assert book.get(cid) is not None


def test_without_a_read_nothing_is_released_or_expired():
    refused(sent(order("a")))


def test_a_read_from_before_the_operation_began_is_not_used():
    book = listed(row("a"))
    book.seen([], WED)
    since = book.mark()
    refused(book, read_since=since)
    book.seen([], WED)                                            # the same instant, but in this operation
    assert book.expire("a", NO_SUCH_ORDER, FRI, CAL, read_since=since) is True


@pytest.mark.parametrize("then", [TUE, TUE + SECOND], ids=["on a still clock", "a second later"])
def test_a_read_made_before_the_order_was_sent_cannot_speak_for_it(then):
    book = OrderList()
    book.seen([], TUE)
    book.sending(order("a"), then)                                # never marked as ended
    refused(book)


@pytest.mark.parametrize("ended", [TUE, WED + SECOND], ids=["on a clock behind", "a second later"])
def test_a_read_made_before_the_send_ended_cannot_speak_for_the_order(ended):
    book = OrderList()
    book.sending(order("a"), TUE)
    book.seen([], WED)
    book.send_ended("a", ended)
    refused(book)
    book.seen([], TUE)                                            # recorded after it, whatever its time says
    assert book.expire("a", NO_SUCH_ORDER, FRI, CAL, read_since=0) is True


@pytest.mark.parametrize("stamp", [at(24, year=2027), at(31, month=12, year=9998)], ids=["a year", "far"])
@pytest.mark.parametrize("how", ["sent", "seen"])
def test_a_clock_that_was_ahead_does_not_stop_a_release(how, stamp):
    book = sent(order("a"), now=stamp) if how == "sent" else listed(row("a"), now=stamp)
    since = book.mark()
    book.seen([], TUE)                                            # the clock has been set right
    assert book.expire("a", NO_SUCH_ORDER, FRI, CAL, read_since=since) is False   # expiry goes by the calendar
    book.release("a", NO_SUCH_ORDER, TUE, "checked", read_since=since)
    assert book.entries() == ()


def test_an_exit_counts_as_shown_only_by_a_read_of_this_operation_that_still_shows_it():
    book = sent(order("flattenA", 3))
    first = book.mark()
    assert amounts(book, since=first) == {"flattenA": D(10)}      # nothing read
    book.seen([row("flattenA", 3)], TUE)
    assert amounts(book, since=first) == {"flattenA": D(3)}
    second = book.mark()
    assert amounts(book, since=second) == {"flattenA": D(10)}     # that read belongs to an earlier operation
    book.seen([row("flattenA", 2)], TUE)
    assert amounts(book, since=second) == {"flattenA": D(2)}
    book.seen([], TUE)
    assert amounts(book, since=second) == {"flattenA": D(10)}     # the latest read is the one believed


def test_an_exit_shown_only_before_its_send_ended_reserves_the_whole_holding():
    book = OrderList()
    since = book.mark()
    book.sending(order("flattenA", 3), TUE, exit_order=True)
    book.seen([row("flattenA", 3)], TUE)
    assert amounts(book, since=since) == {"flattenA": D(3)}       # shown while the send was in flight
    book.send_ended("flattenA", TUE)
    assert amounts(book, since=since) == {"flattenA": D(10)}      # that read may be of an earlier order
    book.seen([row("flattenA", 3)], TUE)
    assert amounts(book, since=since) == {"flattenA": D(3)}


def test_the_stamps_of_a_send_and_a_sighting_never_move_back():
    book = sent(order("a"), now=at(24, 12))
    book.send_ended("a", at(24, 11))
    book.status("a", says("a", OrderStatus.ACCEPTED), at(24, 13))
    book.status("a", says("a", OrderStatus.ACCEPTED), at(24, 11))
    assert (book.get("a").sent, book.get("a").last_working) == (at(24, 12), at(24, 13))


def test_a_later_read_keeps_the_cancel_asked_the_send_end_and_a_refusal():
    book = sent(order("flattenA"))
    book.send_refused("flattenA", nothing_was_sent=False)
    book.cancel_asked("flattenA", at(24, 11))
    book.seen([row("flattenA")], at(24, 12))
    e = book.get("flattenA")
    assert (e.sent, e.cancel_asked, e.send_refused_by_broker) == (TUE, at(24, 11), True)
    expire(book, "flattenA", now=at(25, 9))
    book.status("flattenA", says("flattenA", OrderStatus.ACCEPTED), at(25, 10))
    assert book.get("flattenA").ended is None and book.get("flattenA").send_refused_by_broker


def test_an_expired_exit_cannot_be_released_before_it_is_reported():
    book = sent(order("flattenA"))
    expire(book, "flattenA")
    with pytest.raises(ReleaseRefused, match="not an unfinished listed order"):
        release(book, "flattenA", override=True, now=WED)
    assert ids(book.ended_exits()) == ["flattenA"]


def test_an_order_seen_working_and_then_released_as_final_is_not_brought_back_by_a_lagging_list():
    book = listed(row("a"))
    release(book, "a", says("a"))
    assert book.knows("a")
    book.seen([row("a")], at(24, 11))
    assert book.entries() == ()


def test_finished_ids_are_dated_in_new_york_whatever_zone_the_time_is_given_in():
    book = listed(row("a"))
    book.status("a", says("a"), at(24, 21).astimezone(timezone.utc))       # already the 25th in UTC
    book.seen([row("a")], at(24, 23, 59).astimezone(timezone.utc))
    assert book.entries() == () and book.knows("a")
    book.seen([row("a")], at(25, 0, 0))
    assert ids(book.counting()) == ["a"]


def test_a_finished_exit_is_not_named_as_belonging_to_no_share():
    book = sent(order("flattenA"))
    book.seen([row("flattenA", symbol="NVDA.US")], TUE)
    assert ids(book.unattributed()) == ["flattenA"]
    book.status("flattenA", says("flattenA"), TUE)
    assert book.unattributed() == ()


def test_an_order_the_read_showed_does_not_expire_however_late_in_the_operation():
    book = listed(row("a"))                       # read on Tuesday, in an operation that is still running on Wednesday
    assert book.expire("a", NO_SUCH_ORDER, WED, CAL, read_since=0) is False and ids(book.counting()) == ["a"]


def test_the_latest_read_is_the_one_believed():
    book = listed(row("a"))
    with pytest.raises(ReleaseRefused, match="on the open list"):
        book.release("a", NO_SUCH_ORDER, TUE, "r", read_since=0)
    book.seen([], TUE)
    book.release("a", NO_SUCH_ORDER, TUE, "r", read_since=0)
    assert book.entries() == ()


# ---------------- leaving: expiry ----------------
def test_a_day_order_not_shown_expires_on_a_later_date_after_a_close():
    book = listed(row("a"))
    assert expire(book) is True and book.entries() == () and not book.knows("a")


@pytest.mark.parametrize("change", [
    dict(shown={"a"}), dict(answer=None), dict(answer=says("a", OrderStatus.ACCEPTED)),
    dict(answer=says("a")), dict(answer=says("b")),
    dict(now=at(24, 23)),                          # the close has passed, but it is the same date
    dict(now=at(23, 23)),                          # the clock stepped back
    dict(now=at(5, month=3, year=2099)),           # an uncovered year
    dict(cid="nothing"), dict(shown=None),
], ids=["shown", "status unread", "status working", "status final", "another order's", "same day", "clock back",
        "uncovered", "not listed", "open list unread"])
def test_a_day_order_does_not_expire_on_any_doubt(change):
    book = listed(row("a"))
    assert expire(book, **change) is False and ids(book.counting()) == ["a"]


@pytest.mark.parametrize("tif", [TimeInForce.GTC, TimeInForce.UNKNOWN])
def test_a_gtc_order_or_one_of_unknown_time_in_force_never_expires(tif):
    book = listed(row("a", tif=tif))
    assert expire(book, now=at(31, month=12)) is False


@pytest.mark.parametrize("first,second", [(TimeInForce.GTC, TimeInForce.DAY), (TimeInForce.DAY, TimeInForce.GTC),
                                          (TimeInForce.UNKNOWN, TimeInForce.DAY)])
def test_once_seen_as_anything_but_day_it_stays_so(first, second):
    book = listed(row("a", tif=first))
    book.seen([row("a", tif=second)], TUE)
    book.seen([row("a", tif=TimeInForce.DAY)], TUE)
    assert book.get("a").time_in_force is not TimeInForce.DAY and expire(book) is False


def test_the_close_must_come_after_the_last_time_it_was_seen_working():
    book = listed(row("a"), now=at(25, 16, 30))                    # after Wednesday's close
    assert expire(book, now=at(27, 12, 59)) is False              # Thursday is a holiday
    assert expire(book, now=at(27, 13, 0)) is True                # Friday's early close


def test_a_status_read_that_shows_it_working_moves_the_moment_expiry_counts_from():
    book = listed(row("a"))
    book.status("a", says("a", OrderStatus.ACCEPTED), at(25, 17))
    assert expire(book, now=at(27, 10)) is False


def test_an_order_never_seen_expires_from_when_its_send_ended():
    book = OrderList()
    book.sending(order("a"), at(25, 15, 59))
    assert expire(book, now=at(1, month=12)) is False             # still in flight: nothing to count from
    book.send_ended("a", at(25, 16, 1))                           # given up after the close
    assert expire(book, now=at(27, 10)) is False
    assert expire(book, now=at(27, 13)) is True


@pytest.mark.parametrize("seen_at,ended_at", [(at(25, 17), TUE), (TUE, at(25, 17))],
                         ids=["seen after the send ended", "send ended after it was seen"])
def test_expiry_counts_from_the_later_of_the_send_and_the_last_sighting(seen_at, ended_at):
    book = OrderList()
    book.sending(order("a"), TUE)
    book.seen([row("a")], seen_at)
    book.send_ended("a", ended_at)
    assert expire(book, now=at(27, 12, 59)) is False              # no session has closed since Wednesday 17:00
    assert expire(book, now=at(27, 13)) is True


def test_an_expired_exit_stays_to_be_reported_and_comes_back_if_shown_working():
    book = sent(order("flattenA"))
    assert expire(book, "flattenA") is True
    assert book.get("flattenA").ended == Ending(None) and book.counting() == ()
    assert expire(book, "flattenA") is False
    book.seen([row("flattenA", 3)], at(25, 11))
    assert book.get("flattenA").ended is None and ids(book.counting()) == ["flattenA"]


@pytest.mark.parametrize("answer,ended,counting", [
    (says("flattenA", OrderStatus.ACCEPTED), None, ["flattenA"]),
    (says("flattenA", OrderStatus.CANCELLED, D(2)), Ending(OrderStatus.CANCELLED, D(2)), []),
    (NO_SUCH_ORDER, Ending(None), []),
])
def test_a_later_status_of_an_expired_exit_is_believed(answer, ended, counting):
    book = sent(order("flattenA"))
    expire(book, "flattenA")
    book.status("flattenA", answer, at(25, 11))
    assert book.get("flattenA").ended == ended and ids(book.counting()) == counting


def test_an_expired_order_shown_again_rejoins():
    book = listed(row("a"))
    expire(book)
    book.seen([row("a")], WED)
    assert ids(book.counting()) == ["a"]


# ---------------- what a listed order counts for ----------------
def amounts(book, held=10, symbol="NVDA", since=0):
    """``since``: the mark of the operation asking; 0, as if it began before everything the list has been told."""
    return {e.client_order_id: q for e, q in book.reserving(symbol, D(held), read_since=since)}


def per_share(book, since=0, held=10):
    """What is reserved of each of three shares, ``held`` of each."""
    return tuple(sum(amounts(book, held, symbol, since).values()) for symbol in ("NVDA", "AAPL", "MSFT"))


def test_sells_reserve_what_is_working_and_an_exit_not_shown_reserves_the_whole_holding():
    book = sent(order("a", 3), order("flattenA", 2), order("buy", 5, Side.BUY), order("other", 1, symbol="AAPL"))
    assert amounts(book) == {"a": D(3), "flattenA": D(10)}       # nothing has been read
    assert amounts(book, held=-1) == {"a": D(3), "flattenA": D(0)}
    since = book.mark()
    book.seen([row("flattenA", 2)], TUE)
    assert amounts(book, since=since) == {"a": D(3), "flattenA": D(2)}
    assert ids(book.buys()) == ["buy"]


def test_a_sell_of_unreadable_quantity_reserves_the_whole_holding():
    assert amounts(listed(row("a", None))) == {"a": D(10)}


def test_an_order_of_unreadable_side_counts_as_a_sell_and_as_a_buy():
    book = listed(row("a", 3, side=None))
    assert amounts(book) == {"a": D(3)} and ids(book.buys()) == ["a"]


# (the symbol Mizan sent it as, None for a hand order; the symbol a read then gave; reserved of NVDA, AAPL, MSFT)
SELLS = [
    ("NVDA", "NVDA", (3, 0, 0)), ("NVDA", None, (3, 0, 0)), ("NVDA", "AAPL", (3, 3, 3)),
    ("NVDA", "NVDA.US", (3, 3, 3)), (None, "AAPL", (0, 3, 0)), (None, "BRK.B", (3, 3, 3)), (None, None, (3, 3, 3)),
]


@pytest.mark.parametrize("shown", [True, False])
@pytest.mark.parametrize("sent_as,read_as,expected", SELLS)
def test_a_sell_that_may_belong_to_any_share_counts_against_every_one(sent_as, read_as, expected, shown):
    book = sent(order("a", 3, symbol=sent_as)) if sent_as else OrderList()
    book.seen([row("a", 3, symbol=read_as)], TUE)
    if not shown:
        book.seen([], TUE)
    assert per_share(book) == expected


@pytest.mark.parametrize("sent_as,read_as,shown,expected", [
    ("NVDA", "NVDA", True, (3, 0, 0)), ("NVDA", "NVDA", False, (10, 0, 0)),
    ("NVDA", "AAPL", True, (3, 3, 3)), ("NVDA", "AAPL", False, (10, 10, 3)),
    ("NVDA", "NVDA.US", True, (3, 3, 3)), ("NVDA", "NVDA.US", False, (10, 3, 3)),
    (None, "AAPL", False, (0, 10, 0)),
    (None, "BRK.B", True, (3, 3, 3)), (None, "BRK.B", False, (10, 10, 10)),
    (None, None, True, (3, 3, 3)), (None, None, False, (10, 10, 10)),
])
def test_an_exit_not_shown_reserves_the_whole_holding_of_the_shares_it_names(sent_as, read_as, shown, expected):
    book = sent(order("flattenX", 3, symbol=sent_as)) if sent_as else OrderList()
    book.seen([row("flattenX", 3, symbol=read_as)], TUE)
    if not shown:
        book.seen([], TUE)
    assert per_share(book) == expected


def test_an_unattributed_sell_of_unreadable_quantity_reserves_every_whole_holding_and_a_buy_none():
    assert per_share(listed(row("a", None, symbol=None))) == (10, 10, 10)
    assert per_share(listed(row("a", None, Side.BUY, symbol=None))) == (0, 0, 0)


@pytest.mark.parametrize("bad", [None, D("NaN"), D("Infinity"), D(0), D(-1), MOST_SHARES * 10, 3.0, "3"])
def test_a_quantity_or_price_that_cannot_be_counted_with_is_unknown(bad):
    book = listed(OpenOrder(client_order_id="a", symbol="NVDA", side=Side.BUY, order_type=OrderType.LIMIT,
                            quantity=bad, time_in_force=TimeInForce.DAY, limit_price=bad, stop_price=bad))
    e = book.get("a")
    assert (e.quantity, e.limit_price, e.stop_price) == (None, None, None)


def test_other_unreadable_fields_become_unknown_and_never_fail_the_read():
    book = listed(row("a", symbol="", side="SELL", kind="TRAILING", tif="DAY"), row("b"))
    e = book.get("a")
    assert (e.symbol, e.side, e.order_type, e.time_in_force) == (None, None, OrderType.OTHER, TimeInForce.UNKNOWN)
    assert ids(book.unattributed()) == ["a"] and amounts(book) == {"a": D(10), "b": D(10)}


def test_an_unreadable_symbol_or_side_does_not_erase_a_known_one():
    book = listed(row("a"))
    book.seen([row("a", symbol=None, side=None)], TUE)
    assert (book.get("a").symbol, book.get("a").side) == ("NVDA", Side.SELL)
    book = listed(row("a", symbol=None, side=None))
    book.seen([row("a")], TUE)
    assert (book.get("a").symbol, book.get("a").side) == ("NVDA", Side.SELL)
    assert not book.get("a").foreign


def test_reads_that_disagree_on_the_side_leave_it_unknown_for_good():
    book = sent(order("a", 3))
    book.seen([row("a", 3, side=Side.BUY)], TUE)
    book.seen([row("a", 3, side=None)], TUE)
    book.seen([row("a", 3)], TUE)
    e = book.get("a")
    assert e.side is None and e.side_disputed and e.symbol == "NVDA"
    assert ids(book.buys()) == ["a"] and amounts(book) == {"a": D(3)}


def test_every_symbol_sent_or_read_is_kept_and_more_than_one_belongs_to_none():
    book = sent(order("a"))
    for symbol in ("AAPL", None, "", "NVDA"):
        book.seen([row("a", symbol=symbol)], TUE)
    e = book.get("a")
    assert (e.symbols, e.foreign, e.symbol) == ({"NVDA", "AAPL"}, False, None)
    assert ids(book.unattributed()) == ["a"]


@pytest.mark.parametrize("fields,why", [
    (dict(symbol=None), "symbol"), (dict(quantity=None), "quantity"), (dict(limit=None), "limit price"),
    (dict(kind=OrderType.STOP_LOSS_LIMIT, limit=None, stop=99), "limit price"),
    (dict(kind=OrderType.STOP_LOSS, limit=None), "stop price"),
    (dict(kind=OrderType.OTHER, limit=None), "unknown type"),
    (dict(quantity=None, kind=OrderType.MARKET, limit=None), "quantity"),
    (dict(quantity=None, kind=OrderType.OTHER, limit=99), "quantity"),
])
def test_a_listed_buy_whose_exposure_cannot_be_worked_out_blocks_buys(fields, why):
    book = listed(row("a", side=Side.BUY, **fields))
    assert [(e.client_order_id, why in reason) for e, reason in book.buy_blockers()] == [("a", True)]


@pytest.mark.parametrize("fields", [
    dict(kind=OrderType.MARKET, limit=None), dict(kind=OrderType.OTHER, limit=99),
    dict(kind=OrderType.OTHER, limit=None, stop=99), dict(kind=OrderType.STOP_LOSS, limit=None, stop=99),
    dict(side=Side.SELL, limit=None), dict(side=Side.SELL, quantity=None),
])
def test_a_listed_order_that_can_be_priced_or_is_a_sell_of_one_share_blocks_no_buy(fields):
    assert listed(row("a", **{"side": Side.BUY, **fields})).buy_blockers() == ()


def test_any_order_that_may_belong_to_any_share_blocks_buys_sells_included():
    rows = [row("none", symbol=None), row("two"), row("fine", 1, Side.BUY), row("", 2, symbol="BRK.B")]
    book = listed(*rows)
    book.seen([rows[0], row("two", symbol="AAPL"), *rows[2:]], TUE)
    assert [(e.client_order_id, "symbol" in why) for e, why in book.buy_blockers()] == [
        ("none", True), ("two", True), ("", True)]
    assert [e.client_order_id for e in book.unattributed()] == ["none", "two", ""]


def test_a_row_without_a_usable_id_counts_from_the_latest_read_only():
    book = listed(row("", 4), row(None, 2, side=Side.BUY), row("a", 1))
    assert amounts(book) == {"a": D(1), "": D(4)} and ids(book.buys()) == [""]
    assert [e.client_order_id for e in book.entries()] == ["a", "", ""]
    book.seen([row("a", 1)], at(24, 11))
    assert amounts(book) == {"a": D(1)} and book.buys() == ()


def test_a_second_row_under_one_id_is_counted_too():
    book = listed(row("a", 4), row("a", 3))
    assert sorted(q for _, q in book.reserving("NVDA", D(10), read_since=0)) == [D(3), D(4)]
    assert book.get("a").quantity == D(4)
    assert [e.client_order_id for e in book.entries()] == ["a", ""]  # the second has no id of its own


# ---------------- only plain capital letters are matched ----------------
# Cyrillic and full-width capitals pass the check an order request makes.
OTHER_SPELLINGS = ["NVDA ", " NVDA", "nvda", "Nvda", "NVDA.US", "US.NVDA", "BRK.B", "\xa0NVDA", "NVDA\x00",
                   "NVDА", "ＮＶＤＡ", 3]


@pytest.mark.parametrize("spelling", OTHER_SPELLINGS)
def test_a_symbol_in_any_spelling_but_plain_capitals_may_belong_to_any_share(spelling):
    book = listed(row("hand", symbol=spelling), row("buy", 1, Side.BUY, symbol=spelling))
    e = book.get("hand")
    assert (e.symbol, e.symbols, e.foreign) == (None, frozenset(), True)
    assert ids(book.unattributed()) == ["buy", "hand"] == ids(e for e, _ in book.buy_blockers())
    assert per_share(book) == (10, 10, 10)


@pytest.mark.parametrize("spelling", OTHER_SPELLINGS)
@pytest.mark.parametrize("first", [False, True], ids=["after the symbol", "before the symbol"])
def test_text_that_cannot_be_matched_marks_the_order_for_good(spelling, first):
    reads = [row("a", 3, symbol=spelling), row("a", 3)]
    book = listed(reads[0] if first else reads[1])
    for r in (reads[1] if first else reads[0], row("a", 3), row("a", 3)):
        book.seen([r], TUE)
    e = book.get("a")
    assert (e.symbol, e.symbols, e.foreign) == (None, {"NVDA"}, True)
    assert per_share(book) == (3, 3, 3)


@pytest.mark.parametrize("spelling", [*OTHER_SPELLINGS, "", None])
def test_no_share_count_is_given_for_a_symbol_that_cannot_be_matched(spelling):
    for book in (sent(order("a")), OrderList()):
        with pytest.raises(ValueError, match="matched"):
            book.reserving(spelling, D(10), read_since=book.mark())


@pytest.mark.parametrize("spelling", ["NVDА", "ＮＶＤＡ"])
def test_an_order_whose_symbol_could_not_be_matched_is_not_listed(spelling):
    book = OrderList()
    with pytest.raises(ValueError, match="plain capital"):
        book.sending(order("a", symbol=spelling), TUE)
    assert book.entries() == ()


# ---------------- what a later read, send or report changes ----------------
def test_a_later_read_replaces_the_type_and_both_prices():
    book = listed(row("a"))
    book.seen([row("a", kind=OrderType.STOP_LOSS, limit=None, stop=95)], TUE)
    e = book.get("a")
    assert (e.order_type, e.limit_price, e.stop_price) == (OrderType.STOP_LOSS, None, D(95))


def test_a_quantity_a_later_read_cannot_give_becomes_unknown():
    book = listed(row("a", 4))
    book.seen([row("a", None)], TUE)
    assert book.get("a").quantity is None and amounts(book) == {"a": D(10)}


def test_a_sent_stop_order_keeps_its_stop_price():
    assert sent(order("a", kind=OrderType.STOP_LOSS, limit=None, stop=95)).get("a").stop_price == D(95)


def test_a_refusal_does_not_drop_an_expired_exit_before_it_is_reported():
    book = sent(order("flattenA"))
    expire(book, "flattenA")
    assert book.send_refused("flattenA", nothing_was_sent=True) is False
    assert ids(book.ended_exits()) == ["flattenA"]


def test_a_status_read_on_a_later_day_forgets_the_ids_finished_before_it():
    book = listed(row("a"), row("b"))
    book.status("a", says("a"), TUE)
    book.status("b", says("b"), WED)
    assert not book.knows("a") and book.knows("b")


def test_a_time_without_an_offset_is_refused_everywhere():
    book, naive = sent(order("a")), datetime(2026, 11, 24, 10)
    calls = [lambda: book.sending(order("b"), naive), lambda: book.send_ended("a", naive),
             lambda: book.seen([], naive), lambda: book.status("a", None, naive),
             lambda: book.cancel_asked("a", naive),
             lambda: book.expire("a", NO_SUCH_ORDER, naive, CAL, read_since=0),
             lambda: book.release("a", NO_SUCH_ORDER, naive, "r", read_since=0),
             lambda: OrderList.from_dict(book.to_dict(), naive)]
    for call in calls:
        with pytest.raises(ValueError, match="UTC offset"):
            call()
    assert ids(book.counting()) == ["a"]


# ---------------- checks 14 and 15, against the simulator ----------------
SESSIONS = [at(24), at(25), at(27), at(30), at(1, month=12), at(2, month=12)]
SHARES = ("NVDA", "AAPL")
FINISHED = (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED)
SPOILED = ("no id", "no symbol", "foreign symbol", "other symbol", "no side", "other side", "no quantity")
REPEATED = "row twice"
# Every path the random test must take at least once; a change that cuts one off fails the test.
PATHS = (*(f"row with {s}" for s in SPOILED), "sell counted", "buy counted", "exit shown counted",
         "exit not shown counted", "unattributed sell counted", "NVDA counted", "AAPL counted", "status final",
         "expired: never reached the broker", "expired: the broker forgot it", "expired exit",
         "refused send removed", "refused exit kept", "released", "released exit as final", "released by override",
         "release refused without a read", "release due", REPEATED, "reported", "reload",
         "reload with a send in flight")


def spoil(rng, r, book):
    """``r`` as a faulty read might show it, and the name of the fault. A wrong symbol or side is only given for an
    order the list already holds the true one of: a first reading that is simply false is beyond any list."""
    kind = rng.choice(SPOILED) if rng.random() < 0.25 else None
    known = book.get(r.client_order_id)
    if kind == "no id":
        return replace(r, client_order_id=""), kind
    if kind == "no symbol":
        return replace(r, symbol=None), kind
    if kind == "foreign symbol":
        return replace(r, symbol=f"{r.symbol}.US"), kind
    if kind == "other symbol" and known is not None and r.symbol in known.symbols:
        return replace(r, symbol=SHARES[1 - SHARES.index(r.symbol)]), kind
    if kind == "no side":
        return replace(r, side=None), kind
    if kind == "other side" and known is not None and known.side is r.side:
        return replace(r, side=Side.BUY if r.side is Side.SELL else Side.SELL), kind
    if kind == "no quantity":
        return replace(r, quantity=None), kind
    return r, None


def play(seed, path, reached, steps=220):
    """Random sends (some lost, refused or never reported back), hand orders (some GTC), two shares, fills, cancels,
    closes after which the broker forgets finished orders, lagging and faulty reads, failed status reads, expiry,
    release, reports and reloads through the state file. After every step each truly working order the list was told
    of, and has not had released, must still be listed and counted in full against its share (check 14); nothing
    expires before a session closed since it was last seen working, nor while truly working, nor if GTC (check 15)."""
    rng = random.Random(seed)
    sim = ChaosSim(D(10**7), max_participation=D("0.01"), settlement_sessions=0)
    book, day, now, closed, bars, closes = OrderList(), 0, SESSIONS[0], False, 0, 0
    told, seen_after, forgotten, shown = set(), {}, set(), set()
    last = book.mark()                              # the mark taken before the latest read

    def bar(volume=None):
        nonlocal bars
        bars += 1
        for symbol in SHARES:
            price = D(rng.choice([95, 100, 105]))
            sim.on_bar(symbol, Bar(f"t{bars:06d}", price, price, price, price,
                                   D(volume or rng.randint(1, 6) * 100)))

    def status(cid):
        if rng.random() < 0.2:
            return None
        if cid in forgotten:
            return NO_SUCH_ORDER
        try:
            return sim.order_status(cid)
        except UnknownOrderError:
            return NO_SUCH_ORDER

    def read():
        nonlocal last
        rows = [r for r in sim.open_orders() if not (r.client_order_id in told and rng.random() < 0.2)]
        spoiled = [spoil(rng, r, book) for r in rows]
        if spoiled and rng.random() < 0.1:                                # one row comes a second time
            spoiled.append((rng.choice(spoiled)[0], None))
            reached[REPEATED] += 1
        last = book.mark()
        book.seen([r for r, _ in spoiled], now)
        shown.clear()
        for r, kind in spoiled:
            reached[f"row with {kind}"] += 1
            if r.client_order_id:
                shown.add(r.client_order_id)
                told.add(r.client_order_id)
                seen_after[r.client_order_id] = closes
        nameless = [e for e in book.counting() if not e.client_order_id]
        ids_in_read = [r.client_order_id for r, _ in spoiled]
        repeats = sum(not cid or cid in ids_in_read[:i] for i, cid in enumerate(ids_in_read))
        assert len(nameless) == repeats, (seed, now)

    def check(step):
        working = sim.snapshot().working
        buys = {x.client_order_id: x.quantity for x in book.buys()}
        since = book.mark() if rng.random() < 0.2 else last        # sometimes an operation that has read nothing
        sells = {s: {x.client_order_id: q for x, q in book.reserving(s, sim.held(s), read_since=since)}
                 for s in SHARES}
        for cid, w in working.items():
            if cid not in told:
                continue
            e = book.get(cid)
            assert e is not None and e.ended is None, f"seed {seed} step {step}: {cid} is working and not counted"
            if w.side is Side.SELL:
                counted = sells[w.symbol].get(cid, D(-1))
                assert counted >= min(w.remaining, sim.held(w.symbol)), (seed, step, cid, counted)
                reached["sell counted"] += 1
                reached["unattributed sell counted"] += e.symbol is None
                if e.is_exit:
                    reached["exit shown counted" if cid in shown else "exit not shown counted"] += 1
            else:
                assert cid in buys and (buys[cid] is None or buys[cid] >= w.remaining), (seed, step, cid)
                reached["buy counted"] += 1
            reached[f"{w.symbol} counted"] += 1

    bar()
    for symbol in SHARES:
        sim.place_order(order(f"seed{symbol}", 500, Side.BUY, symbol, OrderType.MARKET, limit=None))
    bar(volume=100_000)
    for n in range(steps):
        action = rng.choice(["send", "send", "hand", "bar", "cancel", "read", "read", "status", "status", "expire",
                             "expire", "release", "report", "time", "reload"])
        now += SECOND
        unfinished = [e.client_order_id for e in book.counting() if e.client_order_id]
        if action == "time":
            if not closed and rng.random() < 0.5:
                now, closed, closes = CAL.session_open_close(now.date())[1], True, closes + 1
                sim.end_of_session()
                done = [cid for cid in seen_after if cid not in sim.working_ids()]
                forgotten.update(cid for cid in done if rng.random() < 0.7)
            elif closed and day + 1 < len(SESSIONS):
                day += 1
                now, closed = SESSIONS[day], False
        elif action in ("send", "hand") and not closed:
            symbol = rng.choice(SHARES)
            if action == "hand":
                cid = f"{rng.choice([GTC_PREFIX, 'hand'])}{n}"
                sim.place_order(order(cid, rng.randint(1, 5), rng.choice(list(Side)), symbol,
                                      limit=rng.choice([96, 100, 104])))
            else:
                exit_order = rng.random() < 0.4
                cid = f"{'flatten' if exit_order else 'g'}{n}"
                side = Side.SELL if exit_order else rng.choice(list(Side))
                o = order(cid, rng.randint(1, 5), side, symbol, limit=rng.choice([96, 100, 104]))
                book.sending(o, now, exit_order=exit_order)
                told.add(cid)
                seen_after[cid] = closes
                fate = rng.random()
                if fate < 0.1:                                    # refused before anything was sent
                    assert book.send_refused(cid, nothing_was_sent=True)
                    told.discard(cid)
                    reached["refused send removed"] += 1
                elif fate < 0.2 and exit_order:                   # refused by the broker
                    assert not book.send_refused(cid, nothing_was_sent=False)
                    reached["refused exit kept"] += 1
                elif fate > 0.35:                                 # otherwise it never arrives
                    sim.place_order(o)
                if rng.random() < 0.9:                            # otherwise the program stopped mid-send
                    book.send_ended(cid, now)
        elif action == "bar" and not closed:
            bar()
        elif action == "cancel" and sim.working_ids():
            cid = rng.choice(sim.working_ids())
            sim.cancel_order(cid)
            book.cancel_asked(cid, now)
        elif action == "read":
            read()
        elif action == "status" and unfinished:
            cid = rng.choice(unfinished)
            answer = status(cid)
            reached["status final"] += book.status(cid, answer, now)
            if isinstance(answer, OrderEvent) and answer.status not in FINISHED:
                seen_after[cid] = closes
        elif action == "expire":
            since = book.mark()
            read()
            for e in book.counting():
                cid = e.client_order_id
                if not cid or not book.expire(cid, status(cid), now, CAL, read_since=since):
                    continue
                assert closes > seen_after[cid], f"seed {seed} step {n}: {cid} expired and no session closed"
                assert cid not in sim.snapshot().working, f"seed {seed} step {n}: {cid} expired while working"
                assert not cid.startswith(GTC_PREFIX), f"seed {seed} step {n}: GTC {cid} expired"
                reached["expired: the broker forgot it" if cid in forgotten else
                        "expired: never reached the broker"] += 1
                reached["expired exit"] += e.is_exit
        elif action == "release" and unfinished:
            cid = rng.choice(unfinished)
            fresh = rng.random() < 0.8
            since = book.mark()
            if fresh:
                read()
            answer, override = status(cid), rng.random() < 0.5
            due = fresh and cid not in shown and answer is NO_SUCH_ORDER     # nothing may stand in its way
            reached["release due"] += due
            try:
                released = book.release(cid, answer, now, "checked", override, read_since=since)
            except ReleaseRefused as e:
                assert not due, f"seed {seed} step {n}: {cid} could not be released: {e}"
                reached["release refused without a read"] += not fresh
            else:
                assert fresh, f"seed {seed} step {n}: {cid} released on an old read"
                told.discard(cid)
                reached["released"] += 1
                reached["released exit as final"] += released.ended is not None
                reached["released by override"] += answer is None
        elif action == "report" and book.ended_exits():
            book.reported(rng.choice(book.ended_exits()).client_order_id)
            reached["reported"] += 1
        elif action == "reload" and rng.random() < 0.5:           # each writes a real file
            named = [e for e in book.entries() if e.client_order_id]
            save_state(path, GuardState(book), now)
            book = load_state(path, now).orders
            reached["reload"] += 1
            for e in named:
                in_flight = e.sent is None and e.last_working is None
                reached["reload with a send in flight"] += in_flight
                assert book.get(e.client_order_id) == (replace(e, sent=now) if in_flight else e), (seed, n, e)
            assert len(book.entries()) == len(named)
            shown.clear()
            last = book.mark()
        check(n)


def test_working_orders_stay_listed_and_counted_and_nothing_expires_before_a_close(tmp_path, monkeypatch):
    monkeypatch.setattr(state_module.os, "fsync", lambda fd: None)     # speed: nothing here tests the disk
    reached = Counter()
    for seed in range(150):
        play(seed, tmp_path / "state.json", reached)
    assert not [p for p in PATHS if not reached[p]], reached


# ---------------- a mark must be one (review-6b-fixes finding 3) ----------------
@pytest.mark.parametrize("bad", [None, True, False, 0.5, -1, "1", 10**6, D(1)])
def test_nothing_but_a_mark_of_this_list_stands_for_since_the_operation_began(bad):
    book = sent(order("a"), order("flattenA", side=Side.SELL, kind=OrderType.MARKET, limit=None))
    book.seen([row("a")], WED)
    for ask in (lambda: book.reserving("NVDA", D(10), read_since=bad),
                lambda: book.release("a", NO_SUCH_ORDER, WED, "r", read_since=bad),
                lambda: book.expire("a", NO_SUCH_ORDER, WED, CAL, read_since=bad)):
        with pytest.raises((TypeError, ValueError), match="mark|read_since"):
            ask()
    assert ids(book.counting()) == ["a", "flattenA"]


def test_a_real_mark_is_taken_whatever_the_list_has_done():
    book = OrderList()
    book.reserving("NVDA", D(10), read_since=book.mark())
    book.sending(order("a"), TUE)
    book.reserving("NVDA", D(10), read_since=book.mark())
    book.reserving("NVDA", D(10), read_since=0)           # the start of this list's own reads


# ---------------- a read that failed part way ----------------
def test_a_part_of_a_list_adds_what_is_new_and_changes_nothing_listed():
    book = sent(order("mine", 10))
    book.seen([row("old", 3), row("", 4)], TUE)
    before = book.entries()
    book.glimpsed([row("mine", 99, side=Side.BUY), row("old", 1), row("new", 5), row("new", 7), row("", 8),
                   row("  ", 9)], TUE)
    assert ids(book.entries()) == ["", "mine", "new", "old"]
    assert all(entry in book.entries() for entry in before)
    assert book.get("new").quantity == D(5) and book.get("new").last_working == TUE


def test_a_part_of_a_list_is_no_read():
    book = sent(order("mine"))
    since = book.mark()
    book.glimpsed([row("new")], TUE)
    assert book.mark() == since
    with pytest.raises(ReleaseRefused, match="no open list read"):
        book.release("new", NO_SUCH_ORDER, TUE, "checked", read_since=since)
    assert not book.expire("new", NO_SUCH_ORDER, WED, CAL, read_since=since)


def test_a_part_of_a_list_leaves_an_ended_exit_and_a_finished_id_alone():
    book = sent(order("flatten1", 5), order("done", 5))
    book.status("flatten1", says("flatten1", OrderStatus.FILLED, D(5)), TUE)
    book.status("done", says("done"), TUE)
    ending = book.get("flatten1")
    book.glimpsed([row("flatten1"), row("done")], TUE)
    assert book.get("flatten1") == ending and book.get("done") is None
    book.glimpsed([row("done")], WED)                      # a day later the id is free again, as with a whole read
    assert book.get("done") is not None


def test_what_a_part_of_a_list_added_is_saved_and_loads_as_it_was():
    book = OrderList()
    book.glimpsed([row("new", 5)], TUE)
    assert OrderList.from_dict(book.to_dict(), TUE).get("new") == book.get("new")


def test_a_part_of_a_list_needs_a_time_with_an_offset():
    book = OrderList()
    with pytest.raises(ValueError, match="UTC offset"):
        book.glimpsed([row("new")], TUE.replace(tzinfo=None))
    assert book.entries() == ()
