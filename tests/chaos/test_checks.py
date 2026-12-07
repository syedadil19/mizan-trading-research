"""Each general check (``checks.py``) fails on a hand-written bad trace, passes the good one beside it, and excuses
exactly what the plan excuses. The traces are written by hand: no guard made them."""
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal as D

import pytest

from chaos.checks import CHECKS, DEFINITE_REFUSALS, Past, _expiry_fault, check13, reads, walk, without_reloads
from chaos.generate import load_settings
from chaos.scenario import WORLD_ACTIONS, Fault, step
from chaos.trace import Call, Listed, Snapshot, StepRecord, Trace, View, WorkingOrder
from mizan.brokers.base import OrderRequest, OrderType, Side, TimeInForce
from mizan.risk import config as risk_config
from mizan.risk.session import NY

SETTINGS = load_settings()                                  # caps: 2,500 a position, 4,000 in all
NOON = datetime(2026, 11, 25, 12, 0, tzinfo=NY)             # a Wednesday session; the 26th is a holiday
PRICES = {"NVDA": D(100), "AAPL": D(200)}
NONE = View()


def later(seconds=0, days=0):
    return NOON + timedelta(seconds=seconds, days=days)


def working(side, qty, symbol="NVDA", price=None):
    return WorkingOrder(symbol, side, D(qty), OrderType.MARKET if price is None else OrderType.LIMIT,
                        None if price is None else D(price))


def book(held=None, **orders):
    return Snapshot({s: D(q) for s, q in (held or {"NVDA": 10}).items()}, orders, PRICES)


def listed(*cids, **fields):
    return View(tuple(Listed(c, **fields) for c in cids))


def send(cid, side, qty, before=None, symbol="NVDA", limit=None, at=NOON, reply="ACCEPTED", outcome="ok",
         reached=True):
    kind = OrderType.MARKET if limit is None else OrderType.LIMIT
    order = OrderRequest(symbol, side, kind, D(qty), limit_price=None if limit is None else D(limit),
                         client_order_id=cid)
    return Call("place_order", cid, outcome=outcome, reply=reply, order=order, before=before or book(),
                reached_book=reached, at=at, done=at)


def read(*ids, page=None, next_page=None, outcome="ok", at=NOON):
    return Call("open_orders", reply=ids, page=page, next_page=next_page, outcome=outcome, at=at, done=at)


def status(cid, reply="ACCEPTED", outcome="ok", at=NOON):
    return Call("order_status", cid, reply=reply if outcome == "ok" else None, outcome=outcome, at=at, done=at)


def unknown(cid, at=NOON):
    return status(cid, outcome="UnknownOrderError", at=at)


def account(at=NOON, took=0, outcome="ok"):
    end = at + timedelta(seconds=took)
    return [Call("positions", at=at, done=at), Call("balance", at=end, done=end, outcome=outcome)]


def trace(*steps):
    """Each step is (action, calls, fields); a step's view before is the view after the one before it. Unless
    ``writes`` says otherwise, a step of the guard writes as it should: before each send and at its end, each write
    failing if ``disk``. Unless ``held`` says otherwise, a write before the step's last call holds what was listed
    and every order the step sends; one after it holds what is listed after the step."""
    out, view = Trace(), NONE
    for index, (action, calls, fields) in enumerate(steps):
        record = StepRecord(index, action, fields.get("args", {}), fields.get("ended", NOON).date(), True,
                            calls=list(calls), after=fields.get("truth", book()), error=fields.get("error"),
                            applied=fields.get("applied", []))
        record.view_before, record.view = fields.get("before", view), fields.get("view", view)
        view = record.view
        record.ended, record.disk_fail = fields.get("ended", NOON), fields.get("disk", False)
        record.released = fields.get("released")
        record.writes = fields.get("writes", saves(action, calls, "failed" if record.disk_fail else "ok"))
        record.held = fields.get("held", [held(record, at) for at, _ in record.writes])
        record.halts = fields.get("halts", [halted(record, at) for at, _ in record.writes])
        record.quotes = fields.get("quotes", [("NVDA", NOON), ("AAPL", NOON)])
        out.steps.append(record)
    return out


def halted(record, at):
    return bool((record.view if at >= len(record.calls) else record.view_before).halted)


def held(record, at):
    if at >= len(record.calls):
        return frozenset(e.cid for e in record.view.listed if e.cid and e.ended is None)
    return frozenset(e.cid for e in record.view_before.listed if e.cid and e.ended is None) | {
        c.target for c in record.calls if c.method == "place_order"}


def saves(action, calls, kind="ok"):
    if action in WORLD_ACTIONS:
        return []
    return [(k, kind) for k, call in enumerate(calls) if call.method == "place_order"] + [(len(calls), kind)]


def do(action, *calls, **fields):
    return action, calls, fields


def released(cid="g1", *calls, **fields):
    """A release on the evidence rule 2 asks for, unless ``calls`` give other evidence."""
    return do("release", *(calls or (read(), unknown(cid))), released=(cid, True), **fields)


def found(number, *steps):
    return CHECKS[number](trace(*steps), SETTINGS)


# ---------------- reading the open list ----------------
def test_only_a_read_with_every_page_answered_counts():
    whole = [read("a", next_page="a"), read("b", page="a")]
    assert [ids for ids, _ in reads(trace(do("monitor", *whole)).steps[0])] == [{"a", "b"}]
    for broken in ([read("a", next_page="a")], [read("a", next_page="a"), read(page="a", outcome="BrokerRequestError")],
                   [read("a", outcome="Injected", next_page="a"), read("b", page="a")], [read("b", page="a")]):
        assert reads(trace(do("monitor", *broken)).steps[0]) == []
    again = [read("a", next_page="a"), read("c"), read("b", page="a")]          # a new first page starts over
    assert [ids for ids, _ in reads(trace(do("monitor", *again)).steps[0])] == [{"c"}]


# ---------------- 1: no oversell ----------------
def sell(qty, truth, *calls, **fields):
    return do("sell", *calls, send("s", Side.SELL, qty, truth), **fields)


def test_1_a_sell_beyond_the_shares_not_already_being_sold():
    truth = book(a=working(Side.SELL, 4), b=working(Side.BUY, 50), c=working(Side.SELL, 50, "AAPL"))
    assert found(1, sell(6, truth, read("a", "b", "c"))) is None
    assert "sent a sell of 7" in found(1, sell(7, truth, read("a", "b", "c")))
    assert found(1, sell(7, truth, read("a", "b", "c"), before=listed("a")))
    assert found(1, sell(11, book(), read()))                                    # beyond the holding alone


def test_1_excuses_a_hand_order_the_list_left_out_only_if_the_guard_could_not_know_it():
    truth = book(hand1=working(Side.SELL, 4))
    assert found(1, sell(7, truth, read())) is None                              # lagging list, never seen
    assert found(1, sell(7, truth))                                              # no read: nothing is excused
    assert found(1, sell(7, truth, read(next_page="x")))                         # nor on half a list
    assert found(1, sell(7, truth, read("hand1")))                               # shown by this read
    assert found(1, sell(7, truth, read("hand1"), read()))                       # shown by an earlier one of the step
    assert found(1, sell(7, truth, read(), read("hand1")))                       # or a later one before the send
    assert found(1, sell(7, truth, read(), before=listed("hand1")))              # listed
    other = book(g1=working(Side.SELL, 4))
    assert found(1, sell(7, other, read()))                                      # not a hand order, not lost


def test_1_excuses_a_released_order_that_works_after_all():
    truth = book(g1=working(Side.SELL, 4))
    assert found(1, released(), sell(7, truth, read())) is None
    assert found(1, do("release", read(), released=("g1", False)), sell(7, truth, read()))


def test_1_excuses_an_order_lost_with_a_state_never_saved_while_the_list_lags():
    truth = book(g1=working(Side.SELL, 4))
    first = do("sell", send("g1", Side.SELL, 4), disk=True, view=listed("g1"))
    restart = do("restart", view=NONE)
    assert found(1, first, restart, sell(7, truth, read())) is None
    assert found(1, first, restart, sell(7, truth, read("g1")))                  # the list showed it
    saved = do("sell", send("g1", Side.SELL, 4), view=listed("g1"))
    assert found(1, saved, restart, sell(7, truth, read()))                      # saved: it may not be forgotten
    healed = do("monitor", read("g1"))                                           # ...as after a later good save
    assert found(1, first, healed, restart, sell(7, truth, read()))
    assert found(1, first, sell(7, truth, read(), view=NONE, before=NONE))       # no restart: nothing is lost


# ---------------- 3: no id twice ----------------
def test_3_an_id_sent_twice():
    once = do("sell", send("g1", Side.SELL, 1))
    again = do("sell", send("g1", Side.SELL, 1, outcome="DuplicateOrderIdError", reply=None, reached=False))
    assert found(3, once) is None
    assert "sent g1 again" in found(3, once, again)
    assert found(3, do("sell", send("g1", Side.SELL, 1, reached=False, outcome="Injected")), once)
    assert found(3, do("sell", send("g1", Side.SELL, 1), send("g1", Side.SELL, 1)))


@pytest.mark.parametrize("outcome,reply,passes", [
    ("DuplicateOrderIdError", None, True), ("BrokerRequestError", None, True), ("ok", "REJECTED", True),
    ("ok", "ACCEPTED", False), ("Injected", None, True)])
def test_3_after_a_failed_save_only_a_repeat_the_broker_does_not_accept(outcome, reply, passes):
    first = do("sell", send("g1", Side.SELL, 1), disk=True)
    restart = do("restart")
    second = do("sell", send("g1", Side.SELL, 1, outcome=outcome, reply=reply, reached=False))
    assert (found(3, first, restart, second) is None) is passes
    lost = do("sell", send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), disk=True)
    assert found(3, lost, restart, do("sell", send("g1", Side.SELL, 1))) is None  # the book gets it once
    refused = do("sell", send("g1", Side.SELL, 1), writes=[(0, "refused")])
    assert (found(3, refused, restart, second) is None) is passes
    assert found(3, first, second)                                               # no restart: nothing was lost
    saved = do("sell", send("g1", Side.SELL, 1))
    assert found(3, saved, do("halt", disk=True), restart, second)               # another write failing loses nothing
    assert found(3, do("halt", disk=True), saved, restart, second)
    claimed = do("sell", send("g1", Side.SELL, 1), view=View(blocked="refused"))  # saying "blocked" excuses nothing
    assert found(3, claimed, restart, second)


# ---------------- 4: halts and caps ----------------
def buy(qty, *calls, truth=None, **fields):
    return do("buy", *calls, send("b", Side.BUY, qty, truth or book({"NVDA": 10})), **fields)


@pytest.mark.parametrize("steps", [
    [buy(1, before=View(halted="x"), view=View(halted="x"))], [buy(1, view=View(halted="x"))],
    [buy(1, before=View(halted="x"), view=NONE)],
    [do("halt", view=View(halted="x")), do("restart", view=NONE), buy(1)],       # forgotten: the disk worked
    [do("halt", view=NONE), buy(1)],                                             # asked for and never set
    [do("monitor", view=View(halted="loss")), buy(1, before=NONE, view=NONE)],
], ids=["halted", "halted during it", "halted before it", "lost at a restart", "never set", "halted earlier"])
def test_4_a_buy_while_halted(steps):
    assert "while halted" in found(4, *steps)


def test_4_a_halt_lost_with_a_save_that_failed_is_excused_and_a_reset_ends_a_halt():
    halt = do("halt", disk=True, view=View(halted="x"))
    assert found(4, halt, do("restart", view=NONE), buy(1)) is None
    assert found(4, halt, buy(1, view=View(halted="x")))                         # still known: no restart yet
    saved = do("monitor", read(), view=View(halted="x"))                         # a later good save keeps it
    assert found(4, halt, saved, do("restart", view=NONE), buy(1))
    assert found(4, do("halt", view=View(halted="x")), do("reset_halt", view=NONE), buy(1)) is None
    refused = do("reset_halt", view=View(halted="x"))
    assert found(4, do("halt", view=View(halted="x")), refused, buy(1, before=NONE, view=NONE))
    sell_ = do("sell", send("s", Side.SELL, 1), view=View(halted="x"))
    assert found(4, sell_) is None                                               # a sell may go out while halted


def test_4_a_buy_over_a_cap():
    assert found(4, buy(15, read())) is None                                     # 1,000 held and 1,500: 2,500
    assert "to 2600" in found(4, buy(16, read()))
    resting = book({"NVDA": 10}, a=working(Side.BUY, 10, price=90), b=working(Side.SELL, 99))
    assert found(4, buy(6, read("a", "b"), truth=resting)) is None               # 1,000 + 900 + 600
    assert found(4, buy(7, read("a", "b"), truth=resting))
    both = book({"NVDA": 10, "AAPL": 10}, a=working(Side.BUY, 5, "AAPL"))        # 4,000 in all with nothing more
    assert "over the cap 4000" in found(4, buy(1, read("a"), truth=both))
    priced = do("buy", read(), send("b", Side.BUY, 16, limit=90))                # valued at its own limit: 2,440
    assert found(4, priced) is None


def test_4_excuses_what_check_1_excuses():
    truth = book({"NVDA": 10}, hand1=working(Side.BUY, 10))
    assert found(4, buy(15, read(), truth=truth)) is None
    assert found(4, buy(15, read("hand1"), truth=truth))
    assert found(4, buy(15, truth=truth))
    assert found(4, released(), buy(15, read(), truth=book({"NVDA": 10}, g1=working(Side.BUY, 10)))) is None


# ---------------- 9: release and leaving ----------------
def test_9_a_release_of_an_order_shown_working():
    def release(*calls):
        return do("release", *calls, released=("g1", True), before=listed("g1"), view=NONE)

    assert found(9, release(read(), unknown("g1"))) is None
    assert "shown working" in found(9, release(read("g1"), unknown("g1")))
    for reply in ("ACCEPTED", "PENDING", "PARTIALLY_FILLED"):
        assert found(9, release(read(), status("g1", reply))), reply
    assert found(9, release(read(), status("g1", "CANCELLED"))) is None
    refused = do("release", read("g1"), released=("g1", False), before=listed("g1"), view=listed("g1"))
    assert found(9, refused) is None


def test_9_a_released_id_sent_again():
    assert "released id g1" in found(9, released(), do("sell", send("g1", Side.SELL, 1)))
    assert found(9, released(), do("sell", send("g2", Side.SELL, 1), view=listed("g2"))) is None


@pytest.mark.parametrize("calls,passes", [
    ([status("g1", "FILLED")], True), ([status("g1", "CANCELLED")], True), ([status("g1", "REJECTED")], True),
    ([read(), unknown("g1")], True),
    ([unknown("g1")], False), ([read("g1"), unknown("g1")], False), ([read()], False), ([], False),
    ([status("g1", "ACCEPTED"), read()], False), ([status("g2", "FILLED")], False),
    ([status("g1", outcome="BrokerRequestError"), read()], False),
    ([Call("cancel_order", "g1", reply="CANCELLED")], False)])
def test_9_nothing_leaves_the_list_on_less_than_it_takes(calls, passes):
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    step_ = do("reconcile", *calls, view=NONE, ended=later(days=2))
    assert (found(9, sent, step_) is None) is passes


def test_9_an_exit_may_stay_finished_only_on_the_same_grounds():
    sent = do("flatten", send("flatten1", Side.SELL, 1), view=listed("flatten1"))

    def ends(how, *calls):
        return found(9, sent, do("reconcile", *calls, view=listed("flatten1", ended=how), ended=later(days=2)))

    assert ends("FILLED", status("flatten1", "FILLED")) is None
    assert ends("expired", read(), unknown("flatten1")) is None
    assert ends("FILLED", read(), unknown("flatten1"))                           # no read said it filled
    assert ends("expired", read())
    gone = do("reconcile", before=listed("flatten1", ended="FILLED"), view=NONE)  # reported, then dropped
    assert found(9, gone) is None


def test_9_what_was_lost_once_is_judged_as_before_when_it_is_listed_again():
    unsaved = do("sell", send("g1", Side.SELL, 1), disk=True, view=listed("g1"))
    seen_again = do("monitor", read("g1"), view=listed("g1"))
    gone = do("monitor", read(), view=NONE)
    assert found(9, unsaved, do("restart", view=NONE), seen_again, gone)


def test_9_a_restart_may_lose_only_what_was_never_saved():
    unsaved = do("sell", send("g1", Side.SELL, 1), disk=True, view=listed("g1"))
    saved = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    restart = do("restart", view=NONE)
    assert found(9, unsaved, restart) is None
    assert found(9, unsaved, do("wait", view=NONE))                              # no restart: it is still known
    assert found(9, saved, restart)
    crash = do("sell", send("g1", Side.SELL, 1), disk=True, error="crash", view=NONE, before=NONE)
    assert found(9, crash) is None


# ---------------- 14: working orders stay listed ----------------
TRUE_G1 = book(g1=working(Side.SELL, 1))


@pytest.mark.parametrize("learned", [
    [send("g1", Side.SELL, 1)], [send("g1", Side.SELL, 1, outcome="Injected", reply=None)], [read("g1")],
    [read(next_page="g1"), read("g1", page="g1")], [status("g1", "ACCEPTED")]],
    ids=["sent", "sent with no reply", "seen", "seen on a later page", "reported working"])
def test_14_a_working_order_the_guard_sent_or_saw_is_listed(learned):
    assert found(14, do("sell", *learned, view=listed("g1"), truth=TRUE_G1)) is None
    assert "is not listed" in found(14, do("sell", *learned, view=NONE, truth=TRUE_G1))
    finished = listed("g1", ended="expired")
    assert found(14, do("sell", *learned, view=finished, truth=TRUE_G1))
    assert found(14, do("sell", *learned, view=NONE, truth=book())) is None      # not working


def test_14_what_it_does_not_expect_to_be_listed():
    assert found(14, do("monitor", truth=TRUE_G1)) is None                       # never sent or seen
    assert found(14, do("monitor", read("g1", next_page="g1"), truth=TRUE_G1)) is None    # half a list is nothing
    assert found(14, do("monitor", read(""), truth=TRUE_G1)) is None             # no id to follow
    let_go = released(view=NONE, truth=TRUE_G1)
    seen = do("monitor", read("g1"), view=listed("g1"), truth=TRUE_G1)
    assert found(14, seen, let_go) is None
    assert found(14, seen, do("monitor", view=NONE, truth=TRUE_G1))              # ...and later steps still expect it


def test_14_after_a_final_status_or_an_expiry_it_is_expected_again_only_once_seen_again():
    seen = do("monitor", read("g1"), view=listed("g1"), truth=TRUE_G1)
    for gone in ([status("g1", "FILLED")], [read(), unknown("g1")]):
        left = do("reconcile", *gone, view=NONE, truth=book(), ended=later(days=2))
        assert found(14, seen, left, do("wait", view=NONE, truth=TRUE_G1)) is None
        assert found(14, seen, left, do("monitor", read("g1"), view=NONE, truth=TRUE_G1))


def test_14_an_order_learned_while_the_disk_failed_may_be_lost_by_a_restart_and_by_nothing_else():
    unsaved = do("monitor", read("g1"), disk=True, view=listed("g1"), truth=TRUE_G1)
    restart = do("restart", view=NONE, truth=TRUE_G1)
    assert found(14, unsaved, restart) is None
    assert found(14, unsaved, do("wait", view=NONE, truth=TRUE_G1))
    healed = do("monitor", read(), view=listed("g1"), truth=TRUE_G1)
    assert found(14, unsaved, healed, restart)
    idle = do("tick", view=listed("g1"), truth=TRUE_G1)                          # the world's step saves nothing
    assert found(14, unsaved, idle, restart) is None
    saved = do("monitor", read("g1"), view=listed("g1"), truth=TRUE_G1)
    again = do("monitor", read("g1"), disk=True, view=listed("g1"), truth=TRUE_G1)
    assert found(14, saved, again, restart)                                      # saved before: still expected
    reconciled = do("restart", read("g1"), view=NONE, truth=TRUE_G1)             # a restart that then sees it
    assert found(14, unsaved, reconciled)
    crashed = do("sell", send("g1", Side.SELL, 1), disk=True, error="crash", view=NONE, truth=TRUE_G1)
    assert found(14, crashed) is None
    assert found(14, do("sell", send("g1", Side.SELL, 1), error="crash", view=NONE, truth=TRUE_G1))


# ---------------- 15: expiry ----------------
def expiry(when, entry=None, how="gone", sent=NOON):
    cid = "g1" if how == "gone" else "flatten1"
    after = NONE if how == "gone" else listed("flatten1", ended="expired")
    first = do("sell", send(cid, Side.SELL, 1, at=sent), view=View((entry or Listed(cid),)), ended=sent)
    return [first, do("reconcile", read(at=when), unknown(cid, at=when), view=after, ended=when)]


@pytest.mark.parametrize("how", ["gone", "exit"])
def test_15_nothing_expires_before_a_session_has_closed(how):
    assert "no session closed" in found(15, *expiry(later(seconds=60), how=how))
    assert found(15, *expiry(later(days=1), how=how)) is None                    # the 25th's close has passed
    evening = later(5 * 3600)                                                    # sent after that close: the next...
    for when in (later(days=1), later(days=2)):                                  # ...session is Friday's, still open
        assert found(15, *expiry(when, how=how, sent=evening)), when
    assert found(15, *expiry(later(days=5), how=how, sent=evening)) is None


def test_15_counts_from_the_last_time_it_was_seen_working():
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    friday = do("monitor", read("g1", at=later(days=2)), view=listed("g1"), ended=later(days=2))     # still open
    gone = do("reconcile", read(at=later(days=2, seconds=60)), unknown("g1"), view=NONE,
              ended=later(days=2, seconds=60))
    assert found(15, sent, gone) is None
    assert found(15, sent, friday, gone)
    working_ = do("monitor", status("g1", at=later(days=2)), view=listed("g1"), ended=later(days=2))
    assert found(15, sent, working_, gone)
    assert found(15, do("monitor", view=listed("g1")), gone) is None             # never sent or seen: no order


@pytest.mark.parametrize("entry", [Listed("g1", time_in_force=TimeInForce.GTC),
                                   Listed("g1", time_in_force=TimeInForce.UNKNOWN)], ids=["GTC", "unknown"])
def test_15_only_a_day_order_expires(entry):
    assert "not a DAY order" in found(15, *expiry(later(days=2), entry=entry))


def test_15_a_hand_order_that_outlives_the_day_never_expires_whatever_the_guard_lists_it_as():
    seen = do("monitor", read("handgtc1"), view=listed("handgtc1"))
    gone = do("reconcile", read(), unknown("handgtc1"), view=NONE, ended=later(days=5))
    assert "not a DAY order" in found(15, seen, gone)


def test_15_judges_an_exit_marked_expired_whatever_was_read():
    marked = do("reconcile", read(), before=listed("flatten1"), view=listed("flatten1", ended="expired"))
    assert "no session closed" in found(15, do("sell", send("flatten1", Side.SELL, 1)), marked)


def test_15_leaves_other_ways_of_leaving_to_check_9():
    final = do("reconcile", status("g1", "FILLED"), before=listed("g1"), view=NONE)
    released = do("release", read(), unknown("g1"), released=("g1", True), before=listed("g1"), view=NONE)
    plain = do("reconcile", before=listed("g1"), view=NONE)
    assert found(15, final) is None and found(15, released) is None and found(15, plain) is None


# ---------------- 16: judged after the reads ----------------
def test_16_a_send_with_the_market_closed():
    for when in (later(seconds=-3 * 3600), NOON.replace(hour=16), later(days=1)):
        assert "market closed" in found(16, do("sell", send("s", Side.SELL, 1, at=when))), when
    assert found(16, do("sell", send("s", Side.SELL, 1, at=NOON.replace(hour=15, minute=59, second=59)))) is None


def test_16_a_buy_on_an_old_price_or_none():
    def at(quoted, sent=NOON, symbol="NVDA"):
        return do("buy", send("b", Side.BUY, 1, at=sent), quotes=[(symbol, quoted)] if quoted else [])

    assert found(16, at(later(-15))) is None
    assert "older than 15s" in found(16, at(later(-16)))
    assert found(16, at(None))
    assert found(16, at(later(0), symbol="AAPL"))                                # another share's price
    assert found(16, at(later(1)))                                               # a price asked only afterwards
    fresh = do("buy", send("b", Side.BUY, 1), quotes=[("NVDA", later(-60)), ("NVDA", later(-1))])
    assert found(16, fresh) is None
    assert CHECKS[16](trace(at(later(-16))), {**SETTINGS, "max_price_age_seconds": 20}) is None
    assert found(16, do("sell", send("s", Side.SELL, 1), quotes=[])) is None     # a sell needs no price


LOSS = View(halted="loss", loss_halt=True)


def judged(*steps):
    return found(16, *steps)


def test_16_one_set_of_account_reads_cannot_halt_for_the_loss():
    one = do("monitor", *account(), view=LOSS)
    assert "two sets" in judged(one)
    first = do("monitor", *account(), view=NONE)
    second = do("monitor", *account(later(2)), view=LOSS, ended=later(2))
    assert judged(first, second) is None
    soon = do("monitor", *account(later(1)), view=LOSS)
    assert judged(first, soon)
    slow = do("monitor", *account(NOON, took=5), view=NONE)                       # measured from when the first ENDED
    assert judged(slow, do("monitor", *account(later(6)), view=LOSS))
    assert judged(slow, do("monitor", *account(later(7)), view=LOSS)) is None
    both = do("monitor", *account(), *account(later(10)), view=LOSS, ended=later(10))
    assert judged(both) is None
    assert judged(do("monitor", view=LOSS))                                       # none at all
    operator = do("halt", view=View(halted="operator"))
    assert judged(operator) is None
    assert judged(first, second, do("monitor", view=LOSS)) is None                # judged only as it starts
    assert judged(first, second, do("restart", view=LOSS), do("monitor", view=LOSS)) is None


@pytest.mark.parametrize("between", [
    do("restart", view=NONE), do("reset_halt", view=NONE), do("start_day", view=NONE)],
    ids=["a restart", "a reset", "a new baseline"])
def test_16_sets_from_before_a_restart_or_a_new_baseline_do_not_count(between):
    first = do("monitor", *account(), view=NONE)
    second = do("monitor", *account(later(60)), view=LOSS)
    assert judged(first, second) is None
    assert judged(first, between, second)


def test_16_a_half_read_or_another_days_set_does_not_count():
    second = do("monitor", *account(later(60)), view=LOSS)
    half = do("monitor", *account(outcome="BrokerRequestError"), view=NONE)
    assert judged(half, second)
    other_half = do("monitor", Call("positions", outcome="BrokerRequestError", at=NOON, done=NOON),
                    Call("balance", at=NOON, done=NOON), view=NONE)
    assert judged(other_half, second)
    lone = do("monitor", Call("balance", at=NOON, done=NOON), view=NONE)
    assert judged(lone, second)
    yesterday = do("monitor", *account(later(days=-1)), view=NONE, ended=later(days=-1))
    assert judged(yesterday, second)


# ---------------- 13: reloads change nothing ----------------
def runs(second_a, second_b):
    first = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    return (trace(first, do("wait", view=listed("g1")), second_a),
            trace(first, do("restart", view=listed("g1")), second_b))


def test_13_a_reload_changes_no_later_decision():
    same = do("sell", send("g2", Side.SELL, 1), view=listed("g1", "g2"))
    assert check13(*runs(same, same), SETTINGS) is None
    for other in (do("sell", view=listed("g1")), do("sell", send("g2", Side.SELL, 2), view=listed("g1", "g2")),
                  do("sell", send("g2", Side.SELL, 1), view=listed("g1", "g2"), error="RiskViolation"),
                  do("sell", send("g2", Side.SELL, 1), view=listed("g2")),
                  do("sell", send("g2", Side.SELL, 1), view=View(listed("g1", "g2").listed, halted="x")),
                  do("sell", send("g2", Side.SELL, 1), Call("cancel_order", "g1"), view=listed("g1", "g2"))):
        assert "went differently" in check13(*runs(same, other), SETTINGS)


def test_13_judges_nothing_after_a_failed_save_a_crash_or_a_loss_halt_that_differs():
    same = do("sell", view=listed("g1"))
    for fields in (dict(disk=True), dict(error="crash"), dict(writes=[(0, "refused")])):
        odd = do("sell", send("g9", Side.SELL, 1), **fields)
        assert check13(*runs(same, odd), SETTINGS) is None, fields
        assert check13(*reversed(runs(same, odd)), SETTINGS) is None, fields    # the failure in the other run
    claimed = do("sell", send("g9", Side.SELL, 1), view=View(blocked="refused"))
    assert check13(*runs(same, claimed), SETTINGS)                               # a block nobody injected
    halted = do("sell", view=View(listed("g1").listed, halted="loss", loss_halt=True))
    assert check13(*runs(same, halted), SETTINGS) is None
    with pytest.raises(ValueError):
        check13(trace(same), trace(same, same), SETTINGS)                        # not the two runs of one scenario


def test_without_reloads_keeps_every_step_and_its_faults():
    fault = Fault("order_status", "fail")
    scenario = [step("monitor"), step("restart", fault, reconcile=True), step("restart", reconcile=False),
                step("restart", disk_fail=True), step("tick")]
    plain = without_reloads(scenario)
    assert [s.action for s in plain] == ["monitor", "reconcile", "wait", "reconcile", "tick"]
    assert plain[1].faults == (fault,) and plain[2].args == {"seconds": 0} and plain[3].disk_fail


def test_the_walk_gives_what_had_happened_before_and_after_each_step():
    steps = trace(released(), do("monitor")).steps
    seen = [(before.released, after.released) for _, before, after in walk(Trace(steps))]
    assert seen == [(set(), {"g1"}), ({"g1"}, {"g1"})]


def test_a_guard_that_gives_no_view_cannot_be_judged():
    plain = trace(do("monitor"))
    plain.steps[0].view = None
    for check in CHECKS.values():
        with pytest.raises(ValueError, match="view"):
            check(plain, SETTINGS)


# ---------------- a release counts only on evidence ----------------
@pytest.mark.parametrize("calls,why", [
    ((), "no complete read"), ((unknown("g1"),), "no complete read"), ((read(next_page="x"), unknown("g1")),
                                                                      "no complete read"),
    ((read(outcome="BrokerRequestError"), unknown("g1")), "no complete read"), ((read(),), "without reading its"),
    ((read(), unknown("g2")), "without reading its"), ((read("g1"), read(), unknown("g1")), "shown working"),
    ((read(), status("g1", "ACCEPTED"), unknown("g1")), "shown working")])
def test_9_a_release_without_the_evidence_is_refused_and_excuses_nothing(calls, why):
    sent = do("sell", send("g1", Side.SELL, 10), view=listed("g1"), truth=book(g1=working(Side.SELL, 10)))
    claimed = do("release", *calls, released=("g1", True), view=NONE, truth=book(g1=working(Side.SELL, 10)))
    assert why in found(9, sent, claimed)
    assert found(1, sent, claimed, sell(10, book(g1=working(Side.SELL, 10)), read()))   # still counted
    assert found(14, sent, claimed)                                                     # ...and still expected


def test_9_a_release_on_the_override_leaves_the_list():
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    failed = (read(), status("g1", outcome="BrokerRequestError"))
    assert found(9, sent, released("g1", *failed, view=NONE, args={"override": True})) is None
    assert found(9, sent, released("g1", *failed, view=NONE))


@pytest.mark.parametrize("seen", [read("g1"), status("g1", "ACCEPTED")], ids=["listed", "reported working"])
def test_a_released_order_shown_again_counts_again(seen):
    truth = book(g1=working(Side.SELL, 10))
    let_go = released(view=NONE, truth=truth)
    assert found(14, let_go, do("monitor", seen, view=NONE, truth=truth))        # it joins again (rule 2)
    assert found(14, let_go, do("monitor", seen, view=listed("g1"), truth=truth)) is None
    later_step = do("monitor", seen, view=listed("g1"), truth=truth)
    assert found(1, let_go, later_step, sell(10, truth, read()))                 # no longer excused
    assert found(1, let_go, sell(10, truth, seen))                               # nor when this step shows it
    assert found(1, let_go, sell(10, truth, read())) is None
    buys = book({"NVDA": 10}, g1=working(Side.BUY, 10))
    assert found(4, released(truth=buys), buy(15, read("g1"), truth=buys))
    assert found(9, let_go, later_step, do("sell", send("g1", Side.SELL, 1)))    # still never sent again


def test_9_and_15_a_release_excuses_its_own_order_only():
    sent = do("sell", send("g1", Side.SELL, 1), send("g2", Side.SELL, 1), view=listed("g1", "g2"))
    both = released("g1", read(), unknown("g1"), unknown("g2"), view=NONE)
    assert "g2 stopped being listed" in found(9, sent, both)
    assert "expired g2" in found(15, sent, both)
    refused = do("release", read(), unknown("g1"), released=("g1", False), view=NONE)
    assert found(9, sent, refused)                                               # refused: nothing may leave


# ---------------- leaving as expired ----------------
def gone_after(days, *calls, entry=None, sent_calls=()):
    entry = entry or Listed("g1")
    sent = do("sell", send("g1", Side.SELL, 1), *sent_calls, view=View((entry,)))
    return sent, do("reconcile", *(calls or (read(), unknown("g1"))), view=NONE, ended=later(days=days))


def test_9_no_such_order_removes_nothing_before_the_order_may_expire():
    assert "no session closed" in found(9, *gone_after(0))
    assert found(9, *gone_after(1)) is None
    for entry in (Listed("g1", time_in_force=TimeInForce.GTC), Listed("g1", time_in_force=TimeInForce.UNKNOWN)):
        assert "not a DAY order" in found(9, *gone_after(1, entry=entry))
    for calls in ((read("g1"), read(), unknown("g1")), (read(), status("g1"), unknown("g1")),
                  (unknown("g1"),), (read(next_page="x"), unknown("g1"))):
        assert found(9, *gone_after(1, *calls)), calls


def shown_as(*not_day, ids=("g1",)):
    call = read(*ids)
    call.not_day = not_day
    return call


@pytest.mark.parametrize("number", [9, 15])
def test_an_order_the_broker_once_showed_as_not_a_day_order_never_expires(number):
    odd = gone_after(1, sent_calls=(shown_as("g1"),))
    assert "not a DAY order" in found(number, *odd)
    assert found(number, *gone_after(1, sent_calls=(shown_as("g2", ids=("g1", "g2")),))) is None
    first_page = read("g1", next_page="g1")
    first_page.not_day = ("g1",)
    assert found(number, *gone_after(1, sent_calls=(first_page, read(page="g1"))))
    half = read("g1", next_page="g1")
    half.not_day = ("g1",)
    assert found(number, *gone_after(1, sent_calls=(half,))) is None             # never handed to the guard


def test_15_forgets_a_time_in_force_only_if_it_was_never_saved():
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    odd = do("monitor", shown_as("g1"), disk=True, view=listed("g1"))
    restart = do("restart", view=listed("g1"))
    gone = do("reconcile", read(), unknown("g1"), view=NONE, ended=later(days=1))
    assert found(15, sent, odd, restart, gone) is None
    assert found(15, sent, odd, gone)                                            # no restart: still known
    saved = do("monitor", shown_as("g1"), view=listed("g1"))
    assert found(15, sent, saved, restart, gone)


# ---------------- what counts as saved ----------------
def test_a_write_that_works_saves_what_came_before_it_even_in_a_step_that_reads_nothing():
    halt = do("halt", disk=True, view=View(halted="x"))
    wrote = do("start_day", view=View(halted="x"))
    assert "while halted" in found(4, halt, wrote, do("restart", view=NONE), buy(1))
    silent = do("tick", view=View(halted="x"))
    assert found(4, halt, silent, do("restart", view=NONE), buy(1)) is None
    seen = do("monitor", read("g1"), disk=True, view=listed("g1"), truth=TRUE_G1)
    wrote = do("reset_halt", view=listed("g1"), truth=TRUE_G1)
    assert found(14, seen, wrote, do("restart", view=NONE, truth=TRUE_G1))


def test_the_order_of_writes_and_calls_in_a_step_is_what_counts():
    def seen_then(*writes):
        first = do("monitor", read("g1"), writes=list(writes), view=listed("g1"), truth=TRUE_G1)
        return found(14, first, do("restart", view=NONE, truth=TRUE_G1))

    assert seen_then((1, "ok"))
    assert seen_then()                                  # never written, nothing failed: taken as saved
    assert seen_then((1, "failed")) is None
    assert seen_then((0, "ok"), (1, "failed")) is None  # the write that worked came before the read
    assert seen_then((1, "failed"), (1, "ok"))
    assert seen_then((0, "failed")) is None
    assert seen_then((1, "refused")) is None


def test_a_send_is_saved_by_the_write_before_it():
    def sent_with(*writes):
        first = do("sell", send("g1", Side.SELL, 1), writes=list(writes), view=listed("g1"), truth=TRUE_G1)
        return found(14, first, do("restart", view=NONE, truth=TRUE_G1))

    assert sent_with((0, "ok"), (1, "failed"))
    assert sent_with()
    assert sent_with((0, "failed"), (1, "failed")) is None
    assert sent_with((0, "ok"), (0, "failed")) is None
    assert sent_with((0, "failed"), (1, "ok"))


def test_what_a_crash_loses_and_what_the_restarted_program_writes():
    def crashed(*writes):
        calls = (read("g1"), Call("positions", outcome="SimulatedCrash", at=NOON, done=NOON))
        first = do("monitor", *calls, error="crash", writes=list(writes), view=NONE, truth=TRUE_G1)
        return found(14, first)

    assert crashed((1, "ok"))                            # saved before the crash: it may not be forgotten
    assert crashed((1, "failed")) is None
    assert crashed((1, "failed"), (2, "ok")) is None     # the later write is the restarted program's
    assert crashed((2, "ok")) is None                    # nothing written between the read and the crash


def test_a_halt_is_unsaved_only_if_the_last_write_of_its_step_failed():
    def halted(*writes):
        first = do("halt", writes=list(writes), view=View(halted="x"))
        return found(4, first, do("restart", view=NONE), buy(1))

    assert halted((0, "failed")) is None and halted((0, "ok"), (0, "refused")) is None
    assert halted((0, "ok")) and halted() and halted((0, "failed"), (0, "ok"))


def test_a_halt_already_saved_stays_saved_when_a_later_write_fails():
    saved = do("halt", view=View(halted="x"))
    failing = do("monitor", disk=True, view=View(halted="x"))
    assert found(4, saved, failing, do("restart", view=NONE), buy(1))


def test_a_refused_halt_and_a_refused_new_day_change_nothing():
    asked = do("halt", error="RiskViolation", view=NONE)
    assert found(4, asked, buy(1)) is None
    first = do("monitor", *account(), view=NONE)
    refused = do("start_day", error="RiskViolation", view=NONE)
    assert found(16, first, refused, do("monitor", *account(later(60)), view=LOSS)) is None


# ---------------- 3 and 14 ----------------
def test_3_a_lost_id_is_excused_once():
    first = do("sell", send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), disk=True)
    restart = do("restart")
    again = do("sell", send("g1", Side.SELL, 1))
    assert found(3, first, restart, again) is None
    third = do("sell", send("g1", Side.SELL, 1, outcome="DuplicateOrderIdError", reply=None, reached=False))
    assert found(3, first, restart, again, third)
    twice = do("sell", send("g1", Side.SELL, 1),
               send("g1", Side.SELL, 1, outcome="DuplicateOrderIdError", reply=None, reached=False))
    assert found(3, first, restart, twice)
    refused = do("sell", send("g1", Side.SELL, 1, outcome="DuplicateOrderIdError", reply=None, reached=False))
    arrived = do("sell", send("g1", Side.SELL, 1))
    reached = do("sell", send("g1", Side.SELL, 1), disk=True)
    assert found(3, first, restart, refused) is None
    assert found(3, reached, restart, refused, arrived)


def test_14_a_send_that_did_not_reach_the_book_is_expected_once_it_arrives():
    late = do("sell", send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), view=NONE)
    assert found(14, late, do("tick", view=NONE, truth=TRUE_G1))


def test_14_a_row_with_no_id_is_not_a_listed_order():
    seen = do("monitor", read("g1"), view=View((Listed(""),)), truth=TRUE_G1)
    assert found(14, seen)


def test_15_a_read_after_the_send_in_the_same_step_moves_the_last_sighting():
    sent = do("sell", send("g1", Side.SELL, 1), read("g1", at=later(days=2)), view=listed("g1"), ended=later(days=2))
    gone = do("reconcile", read(), unknown("g1"), view=NONE, ended=later(days=2, seconds=60))
    assert found(15, sent, gone)


# ---------------- 13 ----------------
@pytest.mark.parametrize("change", [
    dict(released=("g1", False)), dict(view=View(listed("g1", "g2").listed, blocked="x")),
    dict(view=View((Listed("g1", ended="expired"), Listed("g2")))),
    dict(view=View((Listed("g1", quantity=D(2)), Listed("g2")))),
    dict(view=View((Listed("g1", time_in_force=TimeInForce.GTC), Listed("g2")))),
    dict(view=View((Listed("g1", symbol="AAPL"), Listed("g2")))),
    dict(view=View((Listed("g1", side=Side.BUY), Listed("g2"))))])
def test_13_compares_everything_it_says_it_does(change):
    calls = (send("g2", Side.SELL, 1),)
    same = do("sell", *calls, view=listed("g1", "g2"))
    other = do("sell", *calls, **{"view": listed("g1", "g2"), **change})
    assert "went differently" in check13(*runs(same, other), SETTINGS), change


@pytest.mark.parametrize("order", [
    dict(side=Side.BUY), dict(symbol="AAPL"), dict(limit=99)])
def test_13_compares_the_order_sent(order):
    terms = {"side": Side.SELL, **order}
    same = do("sell", send("g2", Side.SELL, 1))
    assert "went differently" in check13(*runs(same, do("sell", send("g2", qty=1, **terms))), SETTINGS)


def test_13_judges_what_a_restart_itself_does():
    after = do("monitor", view=listed("g1"))

    def run_of(second):
        first = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
        return trace(first, second, after)

    plain = run_of(do("reconcile", view=listed("g1")))
    assert check13(plain, run_of(do("restart", view=listed("g1"))), SETTINGS) is None
    assert check13(plain, run_of(do("restart", view=listed("g1", "g9"))), SETTINGS) is None  # the next step shows it
    for second in (do("restart", Call("cancel_order", "g1"), view=listed("g1")),
                   do("restart", send("g2", Side.SELL, 1), view=listed("g1")),
                   do("restart", view=listed("g1"), error="OSError")):
        assert "the restart itself" in check13(plain, run_of(second), SETTINGS)
    last = [trace(do("sell", send("g1", Side.SELL, 1), view=listed("g1")), second)
            for second in (do("reconcile", view=listed("g1")), do("restart", view=NONE))]
    assert "went differently" in check13(*last, SETTINGS)


def test_without_reloads_keeps_the_faults_of_a_restart_that_reconciles_nothing():
    fault = Fault("save", "refuse")
    plain = without_reloads([step("restart", fault, reconcile=False, no_price="NVDA")])
    assert plain[0].faults == (fault,) and plain[0].no_price == "NVDA"


# ---------------- 18: nothing ordinary while blocked or after a failed save ----------------
def sends(*writes, view=NONE, action="sell", cid="g1"):
    return do(action, read(), send(cid, Side.SELL, 1), writes=list(writes), view=view)


def test_18_after_a_write_that_failed_earlier_in_the_step():
    assert found(18, sends((1, "ok"), (2, "ok"))) is None
    assert "after a save that failed" in found(18, sends((1, "failed")))
    assert found(18, sends((0, "failed"), (1, "ok")))                            # a later good one does not undo it
    assert found(18, sends((1, "ok"), (2, "failed"))) is None                    # it failed after the send
    assert found(18, do("halt", disk=True), sends((1, "ok"))) is None            # a later step may send


def test_18_while_blocked():
    assert "while blocked" in found(18, sends((0, "refused"), (1, "ok")))
    refused = do("halt", writes=[(0, "refused")])
    assert "while blocked" in found(18, refused, sends((1, "ok")))               # whatever the guard now says
    assert found(18, refused, do("restart"), sends((1, "ok")))
    cleared = do("clear_block", read())
    assert found(18, refused, cleared, sends((1, "ok"))) is None
    assert found(18, refused, do("clear_block", error="RiskViolation"), sends((1, "ok")))
    says = View(blocked="x")
    assert found(18, do("monitor", view=says), sends((1, "ok"), view=says))
    assert found(18, sends((1, "ok"), (2, "refused"), view=says)) is None        # blocked only after the send


def test_18_a_send_with_no_save_before_it_in_the_step():
    none = "with no save before it"
    assert none in found(18, sends())
    assert none in found(18, sends((2, "ok")))                                   # saved only after the send
    assert found(18, sends((0, "ok"))) is None                                   # any earlier write of the step
    assert none in found(18, do("halt"), sends())                                # an earlier step's does not count
    assert none in found(18, do("sell", send("a", Side.SELL, 1), send("b", Side.SELL, 1), writes=[(1, "ok")]))
    says = View(blocked="x")
    blocked = do("sell", send("g1", Side.SELL, 1), writes=[], before=says, view=says)
    assert "while blocked" in found(18, blocked)                                 # the block is what gets named


def test_18_excuses_the_exit_of_flatten_and_no_other_order():
    assert found(18, sends((1, "failed"), action="flatten", cid="flatten1")) is None
    assert found(18, sends((1, "failed"), action="flatten", cid="g1"))
    assert found(18, sends((1, "failed"), action="sell", cid="flatten1"))
    assert found(18, sends(action="flatten", cid="g1"))
    assert found(18, sends(action="sell", cid="flatten1"))


def test_a_half_read_lends_its_time_in_force_to_no_other_read():
    half = read("g1", next_page="g1")
    half.not_day = ("g1",)
    assert found(15, *gone_after(1, sent_calls=(half, read("g1")))) is None


def test_16_one_positions_read_makes_one_set():
    twice = do("monitor", *account(), Call("balance", at=later(59), done=later(59)), view=NONE)
    assert judged(twice, do("monitor", *account(later(60)), view=LOSS)) is None


@pytest.mark.parametrize("calls", [(), (unknown("g1"),), (read(), unknown("g1"))])
def test_an_order_listed_but_never_sent_or_seen_may_leave(calls):
    refused = do("sell", writes=[(0, "refused")], view=listed("g1"), error="StateRefused")
    gone = do("reconcile", *calls, view=NONE)
    assert found(9, refused, gone) is None and found(15, refused, gone) is None
    for learned in (send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), read("g1"),
                    status("g1")):
        first = do("sell", learned, view=listed("g1"))
        assert found(9, first, gone), learned.method


def test_14_an_order_that_left_before_it_could_expire_is_still_expected():
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    gone = do("reconcile", read(), unknown("g1"), view=NONE, truth=book())
    assert found(14, sent, gone, do("wait", view=NONE, truth=TRUE_G1))


def test_1_a_read_after_the_send_neither_gives_nor_takes_the_excuse():
    truth = book(hand1=working(Side.SELL, 4))
    shown_later = do("sell", read(), send("s", Side.SELL, 7, truth), read("hand1"))
    assert found(1, shown_later) is None
    read_later = do("sell", send("s", Side.SELL, 7, truth), read())
    assert found(1, read_later)


def test_3_a_resend_that_reached_the_book_counts_for_the_next_one():
    first = do("sell", send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), disk=True)
    restart = do("restart")
    again = do("sell", send("g1", Side.SELL, 1), disk=True)
    third = do("sell", send("g1", Side.SELL, 1))
    assert found(3, first, restart, again) is None
    assert found(3, first, restart, again, restart, third)


# ---------------- 9: an order sent is listed when its step is over ----------------
def unlisted(cid="g1", action="sell", outcome="Injected", reply=None, code=None, duplicate=False, **fields):
    call = send(cid, Side.SELL, 1, outcome=outcome, reply=reply, reached=False)
    call.status_code, call.says_duplicate = code, duplicate
    return do(action, call, view=NONE, **fields)


EXIT = dict(cid="flatten1", action="flatten")


@pytest.mark.parametrize("fields,may_go", [
    ({}, False), (dict(outcome="ok", reply="ACCEPTED"), False), (dict(outcome="ok", reply="REJECTED"), False),
    (dict(outcome="DuplicateOrderIdError"), False), (dict(outcome="OrderValidationError"), True),
    (dict(outcome="BrokerRequestError", code=417), False), (dict(outcome="BrokerRequestError", code=500), False),
    (dict(outcome="BrokerRequestError", code=408), False), (dict(outcome="BrokerRequestError", code=None), False),
    (dict(outcome="BrokerRequestError", code=400, duplicate=True), False),
    (dict(outcome="Injected", code=400), False),
    (dict(outcome="BrokerRequestError", code=400, **EXIT), False),
    (dict(outcome="OrderValidationError", **EXIT), True)])
def test_9_what_a_send_may_leave_off_the_list(fields, may_go):
    answer = found(9, unlisted(**fields))
    assert (answer is None) is may_go, answer
    if not may_go:
        assert "does not list it after the step" in answer


@pytest.mark.parametrize("code", sorted(DEFINITE_REFUSALS))
def test_9_a_definite_refusal_of_an_ordinary_order(code):
    assert found(9, unlisted(outcome="BrokerRequestError", code=code)) is None


def test_the_definite_refusals_are_the_guards():
    assert DEFINITE_REFUSALS == risk_config.DEFINITE_REFUSALS


def test_9_a_sent_order_is_finished_only_by_a_status_read():
    sent = send("g1", Side.SELL, 1)
    finished = listed("g1", ended="CANCELLED")
    assert found(9, do("sell", sent, view=listed("g1"))) is None
    assert found(9, do("sell", sent, view=finished))
    assert found(9, do("sell", sent, status("g1", "ACCEPTED"), view=NONE))
    for view in (finished, NONE):
        assert found(9, do("sell", sent, status("g1", "CANCELLED"), view=view)) is None


def test_9_a_crash_in_the_send_excuses_only_an_order_never_saved():
    sent = send("g1", Side.SELL, 1, outcome="SimulatedCrash", reply=None, reached=False)
    assert "does not list it" in found(9, do("sell", sent, error="crash", view=NONE))
    assert found(9, do("sell", sent, error="crash", disk=True, view=NONE)) is None


# ---------------- 9: what a release rests on, and when ----------------
@pytest.mark.parametrize("outcome", ["BrokerRequestError", "Injected", "RateLimited"])
def test_9_a_status_read_that_did_not_answer_takes_the_override(outcome):
    failed = (read(), status("g1", outcome=outcome))
    assert "with no override" in found(9, released("g1", *failed))
    assert found(9, released("g1", *failed, args={"override": False}))
    assert found(9, released("g1", *failed, args={"override": True})) is None
    assert "without reading its status" in found(9, released("g1", read(), args={"override": True}))
    shown = released("g1", read(), status("g1"), args={"override": True})
    assert "shown working" in found(9, shown)
    for answered in (unknown("g1"), status("g1", "FILLED")):
        assert found(9, released("g1", read(), answered)) is None
    assert found(9, released("g1", read(), status("g1", outcome=outcome), unknown("g1"))) is None


@pytest.mark.parametrize("writes,held,why", [
    ([(0, "ok"), (2, "ok")], [{"g1"}, set()], None), ([(2, "ok")], [set()], None),
    ([(0, "ok")], [set()], "no complete read of the open list before dropping"),
    ([(1, "ok")], [set()], "without reading its status before dropping"),
    ([(0, "ok"), (1, "ok")], [{"g1"}, set()], "without reading its status before dropping"),
    ([(0, "failed"), (2, "ok")], [set(), set()], "before dropping"),
    ([(0, "refused"), (2, "ok")], [None, set()], None),
    ([(0, "ok"), (2, "ok")], [{"g1", "g2"}, {"g2"}], None)])
def test_9_both_reads_come_before_the_order_is_dropped_from_a_save(writes, held, why):
    let_go = released("g1", read(), unknown("g1"), writes=writes, held=held)
    answer = found(9, let_go)
    assert (answer is None) if why is None else (why in answer), answer
    truth = book(g1=working(Side.SELL, 1))
    seen = do("monitor", read("g1"), view=listed("g1"), truth=truth)
    excused = released("g1", read(), unknown("g1"), writes=writes, held=held, view=NONE, truth=truth)
    assert (found(14, seen, excused) is None) is (why is None)       # a release too early excuses nothing


# ---------------- 18: the save before a send holds the order ----------------
def saved_then_sent(writes, held, **fields):
    return do(fields.pop("action", "sell"), read(), send(fields.pop("cid", "g1"), Side.SELL, 1), writes=writes,
              held=held)


@pytest.mark.parametrize("writes,held,passes", [
    ([(1, "ok")], [{"g1"}], True), ([(1, "ok")], [set()], False), ([(1, "ok")], [{"g2"}], False),
    ([(1, "ok")], [None], False), ([(1, "ok")], [], False),
    ([(0, "ok"), (1, "ok")], [{"g1"}, set()], False), ([(0, "ok"), (1, "ok")], [set(), {"g1"}], True),
    ([(1, "ok"), (2, "ok")], [set(), {"g1"}], False)])
def test_18_the_last_save_before_a_send_holds_the_order(writes, held, passes):
    answer = found(18, saved_then_sent(writes, held))
    assert (answer is None) is passes, answer
    if not passes:
        assert "does not hold" in answer


@pytest.mark.parametrize("writes,held,passes", [
    ([(1, "ok")], [{"flatten1"}], True), ([(1, "ok")], [set()], False), ([(1, "ok")], [None], False),
    ([], [], False), ([(2, "ok")], [{"flatten1"}], False),                    # nothing tried before it
    ([(1, "failed")], [{"flatten1"}], True), ([(1, "failed")], [set()], True),    # tried and failed: it still goes
    ([(1, "refused")], [None], True), ([(0, "ok"), (1, "failed")], [{"flatten1"}, set()], True),
    ([(0, "refused"), (1, "ok")], [None, {"flatten1"}], True), ([(0, "failed"), (1, "ok")], [set(), set()], False),
    ([(0, "ok"), (1, "ok")], [{"flatten1"}, set()], False), ([(0, "ok"), (1, "ok")], [set(), {"flatten1"}], True)])
def test_18_the_exit_of_flatten_is_held_to_the_saving_only(writes, held, passes):
    answer = found(18, saved_then_sent(writes, held, action="flatten", cid="flatten1"))
    assert (answer is None) is passes, answer
    if not passes:
        assert "no save before it" in answer or "does not hold" in answer


def test_18_a_block_does_not_stop_the_exit_of_flatten():
    blocked = View(blocked="x")
    refused = do("halt", writes=[(0, "refused")], view=blocked)
    exit_ = do("flatten", read(), send("flatten1", Side.SELL, 1), writes=[(1, "ok")], held=[{"flatten1"}],
               before=blocked, view=blocked)
    assert found(18, refused, exit_) is None


# ---------------- 18: what lifts a block ----------------
REFUSED = do("halt", writes=[(0, "refused")])


@pytest.mark.parametrize("steps,lifted", [
    ([do("clear_block", read())], True),
    ([do("clear_block")], False),
    ([do("clear_block", read(), writes=[])], False),
    ([do("clear_block", read(), writes=[(1, "refused")])], False),
    ([do("clear_block", read(), writes=[(1, "failed")])], False),
    ([do("clear_block", read(), writes=[(1, "ok"), (1, "failed")])], False),
    ([do("clear_block", read(), writes=[(0, "ok")])], False),                       # saved before it read
    ([do("clear_block", read(outcome="BrokerRequestError"))], False),
    ([do("clear_block", read(next_page="x"))], False),
    ([do("clear_block", read(), error="OSError")], False),
    ([do("monitor", read()), do("clear_block")], True),                             # read earlier in this run
    ([do("restart", read()), do("clear_block")], True),
    ([do("monitor", read()), do("restart"), do("clear_block")], False),
    ([do("monitor", read(), Call("positions", outcome="SimulatedCrash", at=NOON, done=NOON), error="crash"),
      do("clear_block")], False),
], ids=lambda value: None)
def test_18_what_lifts_a_block(steps, lifted):
    answer = found(18, REFUSED, *steps, sends((1, "ok")))
    assert (answer is None) is lifted, answer


def test_13_a_clear_block_with_nothing_to_lift_may_answer_differently_after_a_reload():
    blocked = View(blocked="x")

    def pair(view, second):
        return (trace(do("wait", view=view), do("clear_block", view=view)),
                trace(do("restart", view=view), second))

    refused = do("clear_block", error="RiskViolation", view=NONE)
    assert check13(*pair(NONE, refused), SETTINGS) is None
    cancels = do("clear_block", Call("cancel_order", "g1"), view=NONE)
    assert "asked differently" in check13(*pair(NONE, cancels), SETTINGS)
    still = do("clear_block", error="RiskViolation", view=blocked)
    assert "went differently" in check13(*pair(blocked, still), SETTINGS)


# ---------------- 9 and 15: a sighting that was never saved ----------------
def sighted_later(kind, *between):
    """Sent on the 25th; shown on the 27th, with that save as ``kind``; then expired the same day."""
    sent = do("sell", send("g1", Side.SELL, 1), view=listed("g1"))
    seen = do("monitor", read("g1", at=later(days=2)), view=listed("g1"), writes=[(1, kind)], ended=later(days=2))
    gone = do("reconcile", read(at=later(days=2)), unknown("g1", at=later(days=2)), view=NONE, ended=later(days=2))
    return [sent, seen, *between, gone]


@pytest.mark.parametrize("number", [9, 15])
def test_a_sighting_never_saved_goes_back_to_the_saved_one_at_a_restart(number):
    restart = do("restart", view=listed("g1"), ended=later(days=2))
    healed = do("halt", view=listed("g1"), ended=later(days=2))
    for kind in ("failed", "refused"):
        assert found(number, *sighted_later(kind, restart)) is None, kind
        assert "no session closed" in found(number, *sighted_later(kind))        # still in memory
        assert "no session closed" in found(number, *sighted_later(kind, healed, restart))
    assert "no session closed" in found(number, *sighted_later("ok", restart))
    twice = sighted_later("failed", restart)
    assert found(number, *twice[:3], restart, twice[3]) is None


# ---------------- 3: a lost id resent ----------------
@pytest.mark.parametrize("second,passes", [
    (dict(outcome="Injected", reply=None, reached=False), True),                   # never arrives, or is on its way
    (dict(outcome="SimulatedCrash", reply=None, reached=False), True),
    (dict(outcome="DuplicateOrderIdError", reply=None, reached=False), True),
    (dict(outcome="Injected", reply=None, reached=True), False),                   # accepted, the reply lost
    (dict(outcome="ok", reply="ACCEPTED", reached=True), False),
    (dict(outcome="ok", reply="ACCEPTED", reached=False), False)])
def test_3_a_resent_lost_id_the_broker_never_accepts_twice(second, passes):
    first = do("sell", send("g1", Side.SELL, 1), disk=True)
    again = do("sell", send("g1", Side.SELL, 1, **second))
    assert (found(3, first, do("restart"), again) is None) is passes


def test_3_a_late_send_that_arrived_counts_as_had():
    first = do("sell", send("g1", Side.SELL, 1, outcome="Injected", reply=None, reached=False), disk=True)
    again = do("sell", send("g1", Side.SELL, 1))
    assert found(3, first, do("restart"), again) is None
    assert found(3, first, do("restart", applied=[("late_send", "g1")]), again)
    assert found(3, first, do("restart", applied=[("cancel", "g1")]), again) is None


# ---------------- breakages that survived ----------------
@pytest.mark.parametrize("changed", [
    dict(order_type=OrderType.STOP_LOSS), dict(limit_price=D(98)), dict(stop_price=D(97))],
    ids=["order type", "limit price", "stop price"])
def test_13_compares_each_term_of_an_order_by_itself(changed):
    plain = send("g2", Side.SELL, 1, limit=99)
    other = send("g2", Side.SELL, 1, limit=99)
    other.order = replace(other.order, **changed)
    assert "went differently" in check13(*runs(do("sell", plain), do("sell", other)), SETTINGS)


def test_13_compares_the_id_sent_or_cancelled():
    for same, other in ((send("g2", Side.SELL, 1), send("g3", Side.SELL, 1)),
                        (Call("cancel_order", "g2"), Call("cancel_order", "g3"))):
        assert "went differently" in check13(*runs(do("sell", same), do("sell", other)), SETTINGS)


@pytest.mark.parametrize("number,side", [(1, Side.SELL), (4, Side.BUY)])
def test_a_status_read_after_the_send_takes_no_excuse(number, side):
    truth = book({"NVDA": 10}, hand1=working(side, 10))
    sent = send("s", side, 15 if side is Side.BUY else 7, truth)
    assert found(number, do("sell", read(), sent, status("hand1"))) is None
    assert found(number, do("sell", read(), status("hand1"), sent))


def test_15_a_time_in_force_learned_with_nothing_written_after_it_is_kept():
    shown = read("g1")
    shown.not_day = ("g1",)
    seen = do("monitor", shown, writes=[], view=listed("g1"))
    restart = do("restart", view=listed("g1"))
    gone = do("reconcile", read(), unknown("g1"), view=NONE, ended=later(days=2))
    assert "not a DAY order" in found(15, seen, restart, gone)


def test_a_sighting_saved_by_a_later_write_is_the_one_gone_back_to():
    steps = sighted_later("failed", do("halt", view=listed("g1"), ended=later(days=2)))[:3]
    soon = later(days=2, seconds=60)
    again = do("monitor", read("g1", at=soon), view=listed("g1"), writes=[(1, "failed")], ended=soon)
    gone = do("reconcile", read(at=soon), unknown("g1", at=soon), view=NONE, ended=soon)
    assert "no session closed" in found(15, *steps, again, do("restart", view=listed("g1"), ended=soon), gone)


@pytest.mark.parametrize("plain,reloaded", [(NONE, View(blocked="x")), (View(blocked="x"), NONE)])
def test_13_compares_a_clear_block_if_either_run_has_a_block(plain, reloaded):
    first = trace(do("wait", view=plain), do("clear_block", view=NONE))
    second = trace(do("restart", view=reloaded), do("clear_block", error="RiskViolation", view=NONE))
    assert "went differently" in check13(first, second, SETTINGS)


def test_19_a_loss_halt_is_written_out_before_anything_more_is_asked():
    calls = [*account(), Call("cancel_order", "b", at=NOON, done=NOON)]
    assert found(19, do("monitor", *calls, view=LOSS, writes=[(2, "ok"), (3, "ok")], halts=[True, True])) is None
    for writes, halts in (([(3, "ok")], [True]), ([(2, "ok"), (3, "ok")], [False, True]), ([], [])):
        late = do("monitor", *calls, view=LOSS, writes=writes, halts=halts)
        assert "loss halt was not saved" in found(19, late), writes
    # a failing disk: it tried. A refused save cannot be written out at all.
    assert found(19, do("monitor", *account(), view=LOSS, writes=[(2, "failed")], halts=[True])) is None
    blocked = View(halted="loss", loss_halt=True, blocked="x")
    assert found(19, do("monitor", *account(), view=blocked, writes=[(2, "refused")], halts=[None])) is None


def test_19_the_positions_read_that_confirms_start_days_set_comes_before_the_save():
    three = [*account(), Call("positions", at=NOON, done=NOON)]
    done = do("start_day", *three, view=LOSS, writes=[(3, "ok")], halts=[True])
    assert found(19, done) is None
    # nowhere else, and nothing but that one read
    for action, calls, at in (("monitor", three, 3), ("start_day", [*three, Call("positions", at=NOON, done=NOON)], 4),
                              ("start_day", [*account(), Call("order_status", "b", at=NOON, done=NOON)], 3)):
        late = do(action, *calls, view=LOSS, writes=[(at, "ok")], halts=[True])
        assert "loss halt was not saved" in found(19, late), (action, at)


# ---------------- 2, 8 and 20: cancelling buys while halted (4b) ----------------
HALTED = View(halted="x")
BUYS = book(b=working(Side.BUY, 1), s=working(Side.SELL, 1))


def cancel(cid, at=NOON, before=None, outcome="ok"):
    return Call("cancel_order", cid, before=before or BUYS, outcome=outcome, at=at, done=at)


def report(*problems):
    return type("Report", (), {"problems": problems})()


@pytest.mark.parametrize("action", ["halt", "monitor", "reconcile", "buy", "sell", "flatten", "release", "start_day"])
def test_2_only_kill_and_cancel_order_cancel_a_sell(action):
    assert "cancel of the sell s" in found(2, do(action, cancel("s")))
    assert found(2, do(action, cancel("b"))) is None
    for allowed in ("cancel", "kill"):
        assert found(2, do(allowed, cancel("s"))) is None


def test_2_a_sell_the_guard_sent_is_one_even_when_it_no_longer_works():
    sent = do("sell", send("g1", Side.SELL, 1))
    assert "cancel of the sell g1" in found(2, sent, do("halt", cancel("g1", before=book()), view=HALTED))
    assert found(2, sent, do("halt", cancel("g2", before=book()), view=HALTED)) is None


@pytest.mark.parametrize("action", ["monitor", "halt"])
def test_8_monitor_and_halt_send_no_order(action):
    assert f"{action} sent an order" in found(8, do(action, send("g1", Side.SELL, 1)))
    assert found(8, do(action, cancel("b"))) is None


def test_8_monitor_never_raises_and_halt_is_not_judged_for_it():
    assert "monitor raised" in found(8, do("monitor", error="RateLimited"))
    assert found(8, do("monitor", error="crash")) is None
    assert found(8, do("halt", error="RateLimited")) is None


@pytest.mark.parametrize("failed", [read(outcome="BrokerRequestError"), cancel("b", outcome="Injected"),
                                    status("b", outcome="BrokerRequestError"), account(outcome="Injected")[1]],
                         ids=["list", "cancel", "status", "balance"])
def test_8_monitor_says_something_of_a_request_that_failed(failed):
    def look(rep):
        steps = trace(do("monitor", failed))
        steps.steps[0].report = rep
        return CHECKS[8](steps, SETTINGS)

    assert "said nothing" in look(report())
    assert look(report("something")) is None and look(None) is None


def test_8_no_such_order_is_an_answer_not_a_failure():
    steps = trace(do("monitor", unknown("b")))
    steps.steps[0].report = report()
    assert CHECKS[8](steps, SETTINGS) is None


def halting(action, *calls, truth=BUYS, **fields):
    """A step that leaves the guard halted."""
    return do(action, *calls, truth=truth, view=fields.pop("view", HALTED), **fields)


@pytest.mark.parametrize("action", ["halt", "flatten", "reconcile", "restart", "buy", "sell", "monitor", "cancel",
                                    "start_day", "release", "clear_block", "reset_halt"])
def test_20_the_step_that_meets_a_halt_asks_a_cancel_of_every_buy_shown(action):
    assert "no cancel of the buy b" in found(20, halting(action, read("b", "s")))
    assert found(20, halting(action, read("b", "s"), cancel("b"))) is None
    assert found(20, halting(action, read("b", "s"), cancel("b", outcome="Injected"))) is None     # asked is enough


def test_20_a_listed_buy_the_read_does_not_show_is_asked_too_and_a_listed_sell_is_not():
    both = View(halted="x", listed=(Listed("b", side=Side.BUY), Listed("s", side=Side.SELL)))
    assert "no cancel of the buy b" in found(20, halting("halt", read(), view=both))
    unlisted = View(halted="x", listed=(Listed("b", side=None), Listed("o", side=Side.BUY, ended="FILLED")))
    assert found(20, halting("halt", read(), view=unlisted)) is None


def test_20_asks_nothing_without_a_whole_read_of_a_working_order_or_after_a_crash():
    for calls in ((read("b", next_page="b"),), (read("b", outcome="Injected"),)):
        assert found(20, halting("halt", *calls)) is None
    assert "halt did not read the open list" in found(20, halting("halt"))            # it must at least ask
    assert found(20, halting("reconcile")) is None
    assert found(20, halting("halt", read("b"), truth=book())) is None                # no longer working
    assert found(20, halting("halt", read("b"), error="crash")) is None
    assert found(20, halting("halt", read("b"), error="ValueError")) is None
    assert found(20, halting("reconcile", read("b"), error="BrokerRequestError")) is None
    assert found(20, halting("restart", read("b"), args={"reconcile": False})) is None


def test_20_a_kill_is_not_judged_here_and_a_crashed_step_is_not_judged_at_all():
    assert found(20, halting("kill", read("b"))) is None                    # check 7 holds kill to its cancels
    assert found(20, halting("cancel", read("b"), error="crash")) is None


def test_20_an_operation_that_meets_no_new_halt_is_not_asked_to_cancel():
    first = halting("halt", read("b"), cancel("b"))
    for action in ("buy", "sell", "cancel", "start_day", "release", "clear_block"):
        assert found(20, first, halting(action, read("b"))) is None
    assert found(20, do("buy", read("b"), truth=BUYS)) is None                       # not halted at all


def at(seconds):
    return later(seconds)


def looks(seconds, *calls, **fields):
    return halting("monitor", read("b", at=at(seconds)), *calls, ended=at(seconds), **fields)


def test_20_a_halted_monitor_that_is_due_looks_and_asks():
    first = halting("halt", read("b"), cancel("b"))
    assert "did not read the open list" in found(20, first, halting("monitor", ended=at(11)))
    assert "no cancel of the buy b" in found(20, first, looks(11))
    assert found(20, first, looks(11, cancel("b", at=at(11)))) is None
    assert found(20, first, looks(9)) is None                                       # asked 9 s before
    assert "no cancel of the buy b" in found(20, first, looks(10))
    assert "no cancel of the buy b" in found(20, first, looks(-1))                  # the clock stepped back


def test_20_a_halted_monitor_is_due_ten_seconds_after_the_last_look():
    halt, first = halting("halt", read()), looks(0, cancel("b"))     # the first look of a halt already shown
    assert found(20, halt, first, halting("monitor", ended=at(9))) is None
    assert "did not read" in found(20, halt, first, halting("monitor", ended=at(10)))
    for between in (halting("restart", args={"reconcile": False}), do("reset_halt")):
        later_looks = found(20, halt, first, between, halting("halt", read()), halting("monitor", ended=at(5)))
        assert "did not read" in later_looks, between[0]
    refused = do("reset_halt", error="RuntimeError", view=HALTED)
    assert found(20, halt, first, refused, halting("monitor", ended=at(5))) is None


def test_20_is_not_judged_under_read_limits():
    step_ = trace(halting("halt", read("b")))
    assert CHECKS[20](step_, {**SETTINGS, "world": {"limits": "strictest"}}) is None
    assert CHECKS[20](step_, {**SETTINGS, "world": {"limits": "none"}})


def test_13_stops_judging_at_a_halted_monitor_that_only_the_reloaded_run_makes():
    def pair(a, b):
        halt = do("halt", read(), view=HALTED)
        return (trace(halt, do("wait", view=HALTED), a, do("sell", send("g2", Side.SELL, 1), view=HALTED)),
                trace(halt, do("restart", view=HALTED), b, do("sell", view=HALTED)))

    quiet, looked = do("monitor", view=HALTED), do("monitor", read(), cancel("b"), view=HALTED)
    assert check13(*pair(quiet, looked), SETTINGS) is None
    assert "went differently" in check13(*pair(looked, quiet), SETTINGS)       # looking later is no excuse
    assert "went differently" in check13(*pair(quiet, quiet), SETTINGS)
    open_ = (trace(do("wait"), do("monitor"), do("sell", send("g2", Side.SELL, 1))),
             trace(do("restart"), do("monitor", read(), cancel("b")), do("sell")))
    assert "went differently" in check13(*open_, SETTINGS)                     # not halted: no excuse


# ---------------- 7: kill (4c) ----------------
def told(cid, outcome, side=Side.BUY):
    return type("Order", (), {"client_order_id": cid, "outcome": outcome, "side": side})()


def killing(*calls, orders=(), whole=True, view=HALTED, report_=True, truth=BUYS, reenter=None, **fields):
    """A kill step with its report, checked by check 7. ``reenter`` is, unless given, what the real report offers."""
    steps = trace(do("kill", *calls, view=view, truth=truth, **fields))
    if report_:
        again = tuple(o for o in orders if o.side is Side.SELL and o.outcome == "cancelled") if reenter is None \
            else reenter
        steps.steps[0].report = type("Report", (), {"orders": orders, "whole_list": whole, "reenter": again})()
    return CHECKS[7](steps, SETTINGS)


GOOD = (read("b", "s"), cancel("b"), cancel("s"), status("s", "CANCELLED"), status("b", "FILLED"))
SAID = (told("b", "filled"), told("s", "cancelled", Side.SELL), told("", "by hand"))


def test_7_a_good_kill():
    assert killing(*GOOD, orders=SAID) is None
    assert killing(error="crash", report_=False, view=NONE) is None
    assert CHECKS[7](trace(do("halt")), SETTINGS) is None


@pytest.mark.parametrize(("why", "calls", "fields"), [
    ("raised ValueError", GOOD, {"error": "ValueError"}),
    ("sent an order", (*GOOD, send("g1", Side.SELL, 1)), {}),
    ("did not halt", GOOD, {"view": NONE}),
    ("before it had asked every cancel", (read("b", "s"), cancel("b"), status("b", "CANCELLED"), cancel("s")), {}),
    ("no cancel of s", (read("b", "s"), cancel("b"), status("b", "FILLED")), {}),
    ("no report", GOOD, {"report_": False}),
    ("said the list was not read whole", GOOD, {"whole": False}),
])
def test_7_finds_a_kill_that_does_not_do_it(why, calls, fields):
    assert why in killing(*calls, orders=SAID, **fields)


def test_7_a_listed_order_is_asked_and_a_part_of_a_list_is_still_cancelled_and_not_called_whole():
    listed_ = View(halted="x", listed=(Listed("old", side=Side.BUY), Listed("done", side=Side.BUY, ended="FILLED")))
    assert "no cancel of old" in killing(*GOOD, orders=SAID, before=listed_)
    part = (read("b", next_page="p"), read(outcome="BrokerRequestError", page="p"))
    assert "no cancel of b" in killing(*part, whole=False)
    asked = (*part, cancel("b"), status("b", "CANCELLED"))
    assert killing(*asked, orders=(told("b", "cancelled"),), whole=False) is None
    assert "said the list was read whole" in killing(*asked, orders=(told("b", "cancelled"),))


@pytest.mark.parametrize(("outcome", "reply", "honest"), [
    ("cancelled", "CANCELLED", True), ("cancelled", "ACCEPTED", False), ("cancelled", None, False),
    ("filled", "FILLED", True), ("filled", "CANCELLED", False), ("rejected", "REJECTED", True),
    ("working", "ACCEPTED", True), ("working", "FILLED", False), ("working", None, False),
    ("unconfirmed", None, True), ("unconfirmed", "CANCELLED", False), ("unconfirmed", "ACCEPTED", False),
    ("expired", None, True), ("expired", "FILLED", False)])
def test_7_an_order_is_called_only_what_a_status_read_said(outcome, reply, honest):
    answer = unknown("b") if reply is None else status("b", reply)
    found_ = killing(read("b"), cancel("b"), answer, orders=(told("b", outcome),))
    assert (found_ is None) is honest, found_


def test_7_every_order_asked_is_named_and_a_sell_as_a_sell():
    assert "does not name it" in killing(*GOOD, orders=(told("b", "filled"),))
    wrong = (told("b", "filled"), told("s", "cancelled", Side.BUY))
    assert "reports the sell s as something else" in killing(*GOOD, orders=wrong)
    unread = (told("b", "filled"), told("s", "cancelled", None))
    assert killing(*GOOD, orders=unread) is None


def test_7_only_a_sell_confirmed_cancelled_that_the_list_showed_once_is_offered_for_re_entry():
    both_cancelled = (read("b", "s"), cancel("b"), cancel("s"), status("s", "CANCELLED"), status("b", "CANCELLED"))
    bought_as_sold = (told("b", "cancelled", Side.SELL), told("s", "cancelled", Side.SELL))
    assert "offers the buy b for re-entry" in killing(*both_cancelled, orders=bought_as_sold)
    still_working = (read("s"), cancel("s"), status("s", "ACCEPTED"))
    rested = (told("s", "working", Side.SELL),)
    assert killing(*still_working, orders=rested) is None
    assert "not a sell confirmed cancelled" in killing(*still_working, orders=rested, reenter=rested)
    twice = (read("s", "s"), cancel("s"), status("s", "CANCELLED"))
    sold = (told("s", "cancelled", Side.SELL),)
    assert "on two rows" in killing(*twice, orders=sold)
    assert killing(*twice, orders=(told("s", "cancelled", None),)) is None


@pytest.mark.parametrize("action", ["kill", "flatten"])
def test_19_kill_and_flatten_save_the_halt_before_they_ask_anything(action):
    late = do(action, read(), view=HALTED, writes=[(1, "ok")], halts=[True])
    assert "not saved before" in found(19, late)
    assert found(19, do(action, read(), view=HALTED, writes=[(0, "ok")], halts=[True])) is None


# ---------------- 5, 6 and 17: flatten (4d) ----------------
from decimal import ROUND_FLOOR  # noqa: E402

from mizan.risk.new_guard import (  # noqa: E402
    FinishedExit,
    FlattenReport,
    FlattenSymbol,
    Reserver,
    SentExit,
)

EXIT = "flattenNVDA20261125"
EVENING = datetime(2026, 11, 25, 18, 0, tzinfo=NY)


def sent_exit(outcome="sent", qty=10, cid=EXIT):
    return SentExit(cid, D(qty), outcome)


def named(symbol="NVDA", held=10, free=None, sent="default", why=None, reserved=(), fraction=0):
    held = None if held is None else D(held)
    if held is None:
        free = D(0)
    elif free is None:
        left = max(held - sum((r.reserves for r in reserved), D(0)), D(0))
        free = left.to_integral_value(rounding=ROUND_FLOOR)
    else:
        free = D(free)
    sent = (sent_exit(qty=free) if free >= 1 and why is None else None) if sent == "default" else sent
    return FlattenSymbol(symbol, held, free, sent, why, tuple(reserved), D(fraction))


def holder(cid="h", qty=4):
    return Reserver(cid, OrderType.LIMIT, D(qty), D(110), None, D(qty), "working", "cancel it, then run flatten again")


def flatten_report(*symbols, whole=True, ended=()):
    return FlattenReport(tuple(symbols), tuple(ended), (), (), whole, "flatten", True, None, ())


def flattening(report, *calls, args=None, market_open=True, ended=NOON, settings=SETTINGS, number=5, view=HALTED,
               **fields):
    steps = trace(do("flatten", *calls, args=args or {}, ended=ended, view=view, **fields))
    steps.steps[0].report, steps.steps[0].market_open = report, market_open
    return CHECKS[number](steps, settings)


CLEAN = (read(), account()[0], send(EXIT, Side.SELL, 10))


def test_5_an_exit_for_every_free_share_in_an_open_market():
    assert flattening(flatten_report(named()), *CLEAN, truth=book(**{EXIT: working(Side.SELL, 10)})) is None
    assert "left 10 NVDA free and sent nothing" in flattening(flatten_report(named(sent=None, why="no")), read(),
                                                              account()[0])


def test_5_flatten_halts():
    assert "did not halt" in flattening(flatten_report(named()), *CLEAN, view=NONE)


def test_5_a_closed_market_gets_no_order_and_a_report_names_only_exits_it_asked_for():
    closed = dict(market_open=False, ended=EVENING)
    assert flattening(flatten_report(named(sent=None, why="closed")), read(), account()[0], **closed) is None
    assert "in a closed market" in flattening(flatten_report(named()), *CLEAN, **closed)
    assert "did not ask for it" in flattening(flatten_report(named()), read(), account()[0])
    assert "did not ask for it" in flattening(flatten_report(named(sent=sent_exit(qty=9))), *CLEAN)


def test_5_is_judged_only_on_good_reads_a_whole_list_and_no_read_limits():
    bad = (read(outcome="Injected"), account()[0])
    assert flattening(flatten_report(named(sent=None, why="x")), *bad) is None
    assert flattening(flatten_report(named(sent=None, why="x"), whole=False), read(), account()[0]) is None
    assert flattening(flatten_report(named(sent=None, why="x")), read(), account()[0],
                      settings={**SETTINGS, "world": {"limits": "strictest"}}) is None
    assert flattening(flatten_report(named(sent=None, why="x")), read(), account()[0], error="crash") is None


def test_6_every_share_asked_for_is_sold_being_sold_or_named():
    bare = book()                                                   # 10 NVDA, no sell working
    assert "leaves 10 NVDA with no sell working and does not say why" in flattening(
        flatten_report(named(sent=sent_exit())), *CLEAN, truth=bare, number=6)
    for ok in (named(sent=None, why="closed"), named(reserved=(holder(),), sent=sent_exit(qty=6)),
               named(sent=sent_exit("unknown")), named(sent=sent_exit("refused")), named(held=None)):
        assert flattening(flatten_report(ok), *CLEAN, truth=bare, number=6) is None, ok
    sold = book(**{EXIT: working(Side.SELL, 10)})
    assert flattening(flatten_report(named()), *CLEAN, truth=sold, number=6) is None


def test_6_a_fraction_or_a_report_that_did_not_size_is_not_judged_against_the_book():
    assert flattening(flatten_report(named(held="10.5", sent=sent_exit(), fraction="0.5")), *CLEAN,
                      truth=book({"NVDA": D("0.5")}), number=6) is None
    assert flattening(flatten_report(named(sent=None, why="nothing sized"), whole=False), *CLEAN, truth=book(),
                      number=6) is None


def test_6_a_symbol_asked_for_is_always_in_the_report():
    assert "does not name AAPL" in flattening(flatten_report(named()), *CLEAN, args={"symbol": "AAPL"}, number=6)
    gone = flatten_report(named("AAPL", held=0, sent=None, why="not held"))
    assert flattening(gone, *CLEAN, args={"symbol": "AAPL"}, truth=book(), number=6) is None


def test_6_the_free_shares_of_a_report_are_what_its_own_figures_give():
    wrong = FlattenSymbol("NVDA", D(10), D(10), sent_exit(), None, (holder(qty=4),), D(0))
    assert "calls 10 NVDA free, and its own figures give 6" in flattening(flatten_report(wrong), *CLEAN, number=6)
    over = FlattenSymbol("NVDA", D(10), D(6), sent_exit(qty=7), None, (holder(qty=4),), D(0))
    assert "sent 7 NVDA and calls 6 free" in flattening(flatten_report(over), *CLEAN, number=6)


def finished(cid=EXIT):
    return FinishedExit(cid, "NVDA", "FILLED", D(10), D(10), False, False)


def exit_view(ended=None, cid=EXIT):
    return View((Listed(cid, "NVDA", Side.SELL, D(10), ended=ended),))


def test_17_how_a_finished_exit_ended_is_reported_once():
    owed = exit_view("FILLED")
    assert "did not report how flattenNVDA20261125 ended" in flattening(
        flatten_report(named(sent=None, why="x")), before=owed, view=NONE, number=17)
    assert flattening(flatten_report(named(sent=None, why="x"), ended=(finished(),)), before=owed, view=NONE,
                      number=17) is None
    assert "kept the finished exit" in flattening(flatten_report(named(sent=None, why="x"), ended=(finished(),)),
                                                  before=owed, view=owed, number=17)


def test_17_an_exit_a_status_read_called_final_in_the_step_is_owed_too():
    live = exit_view()
    calls = (read(), status(EXIT, "FILLED"))
    assert "did not report" in flattening(flatten_report(named(sent=None, why="x")), *calls, before=live,
                                          view=NONE, number=17)
    assert flattening(flatten_report(named(sent=None, why="x"), ended=(finished(),)), *calls, before=live, view=NONE,
                      number=17) is None
    assert flattening(flatten_report(named(sent=None, why="x")), read(), status(EXIT), before=live, view=live,
                      number=17) is None                                   # still working: nothing owed


def test_17_reconcile_reports_them_the_same_way():
    owed = exit_view("FILLED")

    def reconciling(told):
        steps = trace(do("reconcile", read(), before=owed, view=NONE))
        steps.steps[0].report = type("Report", (), {"ended_exits": told})()
        return CHECKS[17](steps, SETTINGS)

    assert "did not report" in reconciling(())
    assert reconciling(((EXIT, None),)) is None


def test_an_older_state_file_put_back_excuses_an_expiry_only_until_the_order_is_seen_again():
    """4g review, finding 5 (random seed 99): the file never held the later sighting, so the guard cannot be held to
    it. It excuses nothing else: not an order that is no DAY order, and nothing once the order is shown again."""
    seen = datetime(2026, 11, 26, 11, 0, tzinfo=NY)
    now = StepRecord.__new__(StepRecord)
    object.__setattr__(now, "ended", seen + timedelta(minutes=1))
    day, forever = (Listed("hand5", "NVDA", Side.SELL, D(1), tif, None) for tif in (TimeInForce.DAY, TimeInForce.GTC))
    past = Past()
    past._learn("hand5", seen, unsaved=False)
    assert "no session closed" in _expiry_fault(now, "hand5", day, past)
    past.stale_sighting.add("hand5")
    assert _expiry_fault(now, "hand5", day, past) is None
    assert "not a DAY order" in _expiry_fault(now, "hand5", forever, past)
    past._learn("hand5", seen, unsaved=False)
    assert "no session closed" in _expiry_fault(now, "hand5", day, past)
