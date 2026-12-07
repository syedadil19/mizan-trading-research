"""The rebuilt guard (``mizan.risk.new_guard``): start-up and loading, the block, rule 3 and the send path, reconcile,
release, clear_block, start_day, halt and the public reads (6f); rule 4's reads and sizing (6g); the daily-loss judge
and ``monitor`` (6h); and the faults found by the reviews of those pieces."""
import dataclasses
import inspect
import itertools
import json
import os
import shutil
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal as D

import pytest
from chaos.runner import CALENDAR, _order
from chaos.sim import ChaosSim

from mizan.brokers.base import (
    BrokerRequestError,
    OrderEvent,
    OrderStatus,
    OrderValidationError,
    Side,
)
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import (
    NO_LIMITS,
    WEBULL_STRICTEST,
    Call,
    Caller,
    Limiter,
    LimiterError,
    Limits,
    RateLimited,
    Window,
)
from mizan.data.bars import Bar
from mizan.risk import new_guard as new_guard_module
from mizan.risk import state as state_module
from mizan.risk.config import Quote, RiskConfig
from mizan.risk.new_guard import NewGuard, NotWritten, SharesMoved, UnusableRead
from mizan.risk.order_list import ReleaseRefused
from mizan.risk.session import NY
from mizan.risk.state import BlockChanged, StateRefused

TUE = datetime(2026, 11, 24, 10, 0, tzinfo=NY)       # a normal session
CONFIG = RiskConfig(universe=frozenset({"NVDA", "AAPL"}), max_order_qty=D(100), max_order_notional=D(5000),
                    max_position_notional=D(2500), max_total_exposure=D(4000), max_daily_loss=D(500),
                    max_price_deviation=D("0.05"), calendar=CALENDAR)


class Clock:
    def __init__(self):
        self.now = TUE

    def __call__(self):
        return self.now

    def monotonic(self):
        return (self.now - TUE).total_seconds()

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)


class Flaky(ChaosSim):
    """The true book, with requests that can be made to fail, to lose their reply, or to be watched."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.fail, self.lose_reply, self.calls, self.sent, self.on_place = {}, set(), Counter(), [], None
        self.returns_rejected = False
        self.extra_rows, self.log, self.before_balance = [], [], None

    def _go(self, method):
        self.calls[method] += 1
        self.log.append(method)
        if method in self.fail:
            raise self.fail[method]

    def place_order(self, order):
        self._go("place_order")
        if self.on_place:
            self.on_place(order)
        self.sent.append(order.client_order_id)
        if self.returns_rejected:
            return OrderEvent(order.client_order_id, OrderStatus.REJECTED, message="refused by the book")
        event = super().place_order(order)
        if "place_order" in self.lose_reply:
            raise BrokerRequestError(None, "TIMEOUT", "reply lost")
        return event

    def order_status(self, cid):
        self._go("order_status")
        return super().order_status(cid)

    def cancel_order(self, cid):
        self._go("cancel_order")
        return super().cancel_order(cid)

    def open_orders_page(self, page):
        self._go("open_orders")
        rows, token = super().open_orders_page(page)
        if page is None and self.extra_rows:
            rows = [*rows, *self.extra_rows]
        return rows, token

    def positions(self):
        self._go("positions")
        return super().positions()

    def balance(self):
        self._go("balance")
        if self.before_balance:
            self.before_balance()
        return super().balance()


_BARS = itertools.count(1)


def bars(price=100):
    ts = f"t{next(_BARS):06d}"
    return {"NVDA": Bar(ts, D(price), D(price), D(price), D(price), D(10_000)),
            "AAPL": Bar(ts, D(200), D(200), D(200), D(200), D(10_000))}


class Rig:
    def __init__(self, tmp_path, limits=NO_LIMITS, config=None, **kw):
        self.clock, self.limits, self.kw, self.config = Clock(), limits, kw, config or CONFIG
        self.prices = {"NVDA": D(100), "AAPL": D(200)}
        self.sim = Flaky(D(100_000), refuse_repeated_ids=True)
        self.sim.on_bars(bars())
        self.sim.place_order(_order("NVDA", Side.BUY, "market", 10, D(100), "seedNVDA"))
        self.sim.on_bars(bars())
        self.sim.sent.clear()
        self.sim.calls.clear()                       # the seeding is not the guard's
        self.sim.log.clear()
        self.path = tmp_path / "state" / "state.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)  # made at setup, never by the guard
        self.make()

    def quote(self, symbol):
        price = self.prices.get(symbol)
        return None if price is None else Quote(price, self.clock.now)

    def make(self, **kw):
        """A new guard on the same state, as at a program start."""
        self.limiter = Limiter(self.limits, self.clock.monotonic, self.clock.sleep, self.clock)
        self.broker = LimitedBroker(self.sim, self.limiter)
        self.guard = NewGuard(self.broker, self.config, self.clock, self.quote, self.path, **{**self.kw, **kw})
        return self.guard

    def order(self, cid="g1", side=Side.SELL, kind="limit", qty=1, symbol="NVDA"):
        return _order(symbol, side, kind, qty, D(100) if symbol == "NVDA" else D(200), cid)

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def saved_ids(self):
        return [e["client_order_id"] for e in self.saved()["orders"]["entries"]]

    def hand(self, cid="hand1", side=Side.SELL, kind="limit", qty=1):
        ChaosSim.place_order(self.sim, self.order(cid, side, kind, qty))   # not the guard's: not counted

    def listed(self):
        return [e.client_order_id for e in self.guard.entries()]


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def marker(rig):
    return rig.path.with_name(rig.path.name + ".blocked")


def refuse_saves(monkeypatch):
    def boom(state, now):
        raise ValueError("injected: cannot be written out")

    monkeypatch.setattr(state_module, "_checked_text", boom)


def refuse_when_listed(monkeypatch, cid):
    """Only the save that holds ``cid`` is refused: the reads' saves before it work."""
    real = state_module._checked_text

    def check(state, now):
        if state.orders.get(cid) is not None:
            raise ValueError("injected: cannot be written out")
        return real(state, now)

    monkeypatch.setattr(state_module, "_checked_text", check)


def fail_when_listed(monkeypatch, cid, after_send=False):
    """Only the save that holds ``cid`` fails (with ``after_send``: only once its send has ended)."""
    real = new_guard_module.save_state

    def save(path, state, now):
        e = state.orders.get(cid)
        if e is not None and (e.sent is not None or not after_send):
            raise OSError("injected: disk")
        real(path, state, now)

    monkeypatch.setattr(new_guard_module, "save_state", save)


def fail_saves(monkeypatch):
    def boom(path, state, now):
        raise OSError("injected: disk")

    monkeypatch.setattr(new_guard_module, "save_state", boom)


# ---------------- start-up ----------------
def test_a_fresh_start_makes_the_folder_saves_a_state_and_is_neither_blocked_nor_halted(rig):
    assert rig.path.exists() and rig.guard.blocked is None and rig.guard.halted is None
    assert rig.saved()["version"] == 5 and rig.saved()["orders"]["entries"] == []


def test_a_restart_has_the_orders_the_last_run_listed(rig):
    rig.guard.place_order(rig.order("g1"))
    again = rig.make()
    assert [e.client_order_id for e in again.entries()] == ["g1"]
    again.place_order(rig.order("g1"))
    assert rig.sim.sent == ["g1"]                                      # the id came back with the state: not resent


def test_order_send_times_are_counted_again_after_a_restart(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.place_order(rig.order("g1"))
    assert len(rig.limiter.made(Call.PLACE)) == 1
    rig.make()
    assert len(rig.limiter.made(Call.PLACE)) == 1


@pytest.mark.parametrize("text", ["{not json", "[]", json.dumps({"version": 4}), ""])
def test_a_state_that_cannot_be_read_blocks_and_halts_and_is_never_written_over(rig, text):
    rig.path.write_text(text, encoding="utf-8")
    guard = rig.make()
    assert "cannot be read" in guard.blocked and guard.halted is not None
    guard.halt("again")
    guard.place_order(rig.order("g1"))
    guard.reconcile()
    guard.reset_halt() if False else None
    with pytest.raises(NotWritten):
        guard.clear_block("looked")
    assert rig.path.read_text(encoding="utf-8") == text and rig.sim.sent == []
    assert marker(rig).exists()                          # the one thing written: the block, beside the file


def test_an_unreadable_state_writes_the_block_beside_it_and_says_so(rig):
    rig.path.write_text("{not json", encoding="utf-8")
    guard = rig.make()
    lines = marker(rig).read_text(encoding="utf-8").splitlines()
    assert lines[0] == guard.blocked and "cannot be read" in lines[0] and "clear_block" in lines[1]
    assert "on disk" in guard.block_note() and "NOT on disk" not in guard.block_note()
    assert rig.path.read_text(encoding="utf-8") == "{not json"


def test_after_the_unreadable_file_is_moved_away_the_start_is_blocked_halted_and_empty(rig):
    rig.hand("hand1")
    rig.guard.place_order(rig.order("g1"))
    rig.path.write_text("{not json", encoding="utf-8")
    rig.make()
    rig.path.unlink()                                   # the operator moves it away
    guard = rig.make()
    assert guard.blocked is not None and "cannot be read" in guard.blocked and guard.halted.startswith("blocked:")
    assert guard.entries() == () and rig.saved()["halted"] == guard.halted and marker(rig).exists()
    with pytest.raises(RuntimeError, match="blocked"):
        guard.reset_halt()


def test_after_the_file_is_repaired_the_start_is_blocked_until_clear_block_and_keeps_its_orders(rig):
    rig.guard.place_order(rig.order("g1"))
    good = rig.path.read_text(encoding="utf-8")
    rig.path.write_text("{not json", encoding="utf-8")
    rig.make()
    rig.path.write_text(good, encoding="utf-8")         # repaired by hand
    guard = rig.make()
    assert guard.blocked is not None and guard.halted is not None and rig.listed() == ["g1"]
    assert guard.place_order(rig.order("g2")).status is OrderStatus.REJECTED and rig.sim.sent == ["g1"]
    guard.clear_block("looked at Webull")
    assert guard.blocked is None and not marker(rig).exists() and guard.halted is not None


def test_a_block_already_there_keeps_what_it_says_when_the_state_cannot_be_read(rig):
    marker(rig).write_text("refused earlier\nnote\n", encoding="utf-8")
    rig.path.write_text("{not json", encoding="utf-8")
    guard = rig.make()
    assert marker(rig).read_text(encoding="utf-8") == "refused earlier\nnote\n" and "cannot be read" in guard.blocked


def test_a_block_that_could_not_be_written_is_said_and_written_at_the_next_try(rig, monkeypatch):
    def cannot_open(*args, **kw):
        raise OSError("injected: the block cannot be written")

    rig.path.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(state_module, "open", cannot_open, raising=False)
    guard = rig.make()
    assert not marker(rig).exists() and "NOT on disk" in guard.block_note()
    monkeypatch.undo()
    guard.halt("again")                                 # a save is tried, and the block is tried again first
    assert marker(rig).exists() and "NOT on disk" not in guard.block_note()
    assert rig.path.read_text(encoding="utf-8") == "{not json"


def test_a_block_is_not_written_for_a_state_that_is_not_blocked(rig):
    with pytest.raises(ValueError, match="no block"):
        state_module.write_block(rig.path, state_module.GuardState())
    assert not marker(rig).exists()


def test_a_folder_that_is_not_there_blocks_with_no_block_on_disk(rig):
    guard = NewGuard(rig.broker, rig.config, rig.clock, rig.quote, rig.path.parent / "nowhere" / "state.json")
    assert guard.blocked is not None and "NOT on disk" in guard.block_note() and guard.halted is not None


def test_kill_and_flatten_with_an_unreadable_state_run_from_webull_and_write_nothing_over_the_file(rig):
    rig.hand("hand1")
    rig.path.write_text("{not json", encoding="utf-8")
    guard = rig.make()
    killed = guard.kill("stop")
    assert killed.orders and not killed.saved and "cannot be read" in killed.blocked
    report = guard.flatten()
    assert exit_of(report).sent.outcome == "sent" and not report.saved and "cannot be read" in report.blocked
    assert any("could not be saved" in p for p in report.problems)
    assert rig.path.read_text(encoding="utf-8") == "{not json" and marker(rig).exists()


def test_an_unreadable_state_still_lets_the_reads_cancel_and_release_work(rig):
    rig.hand("hand1")
    rig.path.write_text("{not json", encoding="utf-8")
    guard = rig.make()
    assert [r.client_order_id for r in guard.open_orders()] == ["hand1"]
    assert guard.cancel_order("hand1").status is OrderStatus.CANCELLED
    assert rig.path.read_text(encoding="utf-8") == "{not json"


def test_a_block_found_at_start_halts_and_the_halt_is_saved_at_once(rig):
    marker(rig).write_text("a save was refused\nnote\n", encoding="utf-8")
    guard = rig.make()
    assert guard.blocked == "a save was refused" and guard.halted.startswith("blocked:")
    assert rig.saved()["halted"] == guard.halted


def test_a_blocked_start_with_no_state_file_is_halted_and_saves_its_halt(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "state.json.blocked").write_text("refused earlier\n", encoding="utf-8")
    rig = Rig(tmp_path)
    assert rig.guard.blocked == "refused earlier" and rig.saved()["halted"].startswith("blocked:")


def test_a_folder_that_cannot_be_listed_starts_blocked_not_stopped(rig, monkeypatch):
    def denied(*a):
        raise PermissionError("cannot list")

    monkeypatch.setattr(state_module.os, "listdir", denied)
    guard = rig.make()
    assert "cannot be checked" in guard.blocked and guard.halted is not None
    assert guard.place_order(rig.order("g1")).status is OrderStatus.REJECTED and rig.sim.sent == []


def test_an_unusable_clock_stops_the_start_and_is_not_taken_for_a_refused_save(rig):
    rig.clock.now = datetime(2026, 11, 24, 10, 0)                      # no UTC offset
    with pytest.raises(ValueError, match="UTC offset"):
        rig.make()
    assert not marker(rig).exists()


def test_the_guard_needs_a_limited_broker(rig):
    with pytest.raises(TypeError, match="LimitedBroker"):
        NewGuard(rig.sim, CONFIG, rig.clock, rig.quote, rig.path)


# ---------------- the send path ----------------
def test_the_order_is_in_the_saved_state_when_it_reaches_the_broker(rig):
    seen = []
    rig.sim.on_place = lambda o: seen.append(rig.saved_ids())
    rig.guard.place_order(rig.order("g1"))
    assert seen == [["g1"]]
    assert rig.saved()["ids"]["g1"]["fp"]


def test_an_order_is_listed_working_and_its_send_ended(rig):
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is not OrderStatus.REJECTED
    (e,) = rig.guard.entries()
    assert e.client_order_id == "g1" and e.sent is not None


def test_when_the_state_cannot_be_written_nothing_is_sent_listed_or_burned(rig, monkeypatch):
    fail_when_listed(monkeypatch, "g1")
    with pytest.raises(OSError, match="injected"):
        rig.guard.place_order(rig.order("g1"))
    assert rig.sim.sent == [] and rig.listed() == [] and "g1" not in rig.guard._state.ids
    monkeypatch.undo()
    assert rig.guard.place_order(rig.order("g1")).status is not OrderStatus.REJECTED
    assert rig.sim.sent == ["g1"]


def test_a_save_that_fails_in_the_reads_stops_the_order_before_it_is_listed(rig, monkeypatch):
    fail_saves(monkeypatch)
    with pytest.raises(NotWritten, match="save failed"):
        rig.guard.place_order(rig.order("g1"))
    assert rig.sim.sent == [] and rig.listed() == [] and "g1" not in rig.guard._state.ids


def test_a_refused_save_in_the_reads_blocks_at_once_and_the_order_is_not_sized_or_sent(rig, monkeypatch):
    refuse_saves(monkeypatch)
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and "blocked" in event.message and rig.sim.sent == []
    assert rig.guard.blocked and rig.guard.halted and marker(rig).exists() and "g1" not in rig.guard._state.ids


def test_a_refused_save_blocks_at_once_halts_writes_the_marker_and_sends_nothing(rig, monkeypatch):
    refuse_when_listed(monkeypatch, "g1")
    with pytest.raises(StateRefused):
        rig.guard.place_order(rig.order("g1"))
    assert rig.sim.sent == [] and rig.listed() == [] and rig.guard.blocked and rig.guard.halted
    assert marker(rig).exists()
    monkeypatch.undo()                                                 # saving works again: orders stay blocked
    event = rig.guard.place_order(rig.order("g2"))
    assert event.status is OrderStatus.REJECTED and "blocked" in event.message and rig.sim.sent == []
    assert "g2" not in rig.guard._state.ids                            # a block burns no id


def test_the_block_holds_at_the_next_start_and_a_sell_is_refused_too(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    again = rig.make()
    assert again.blocked and again.halted
    assert again.place_order(rig.order("g3", side=Side.SELL)).status is OrderStatus.REJECTED
    assert rig.sim.sent == []


def test_a_block_another_process_wrote_stops_the_next_order(rig):
    marker(rig).write_text("written by someone else\n", encoding="utf-8")
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and "someone else" in event.message and rig.sim.sent == []
    assert set(rig.sim.calls) == {"open_orders"}     # no sizing; the halt first met here looks for buys to cancel
    assert rig.guard.blocked == "written by someone else" and rig.guard.halted


def test_a_save_that_fails_after_the_send_does_not_make_the_send_look_failed(rig, monkeypatch):
    fail_when_listed(monkeypatch, "g1", after_send=True)
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is not OrderStatus.REJECTED and rig.sim.sent == ["g1"] and rig.listed() == ["g1"]


def test_an_order_is_not_sent_after_any_save_failed_in_the_same_operation(rig, monkeypatch):
    rules = rig.guard._rule_reasons

    def after_a_failed_save(order):
        rig.guard._save_failed = True
        return rules(order)

    monkeypatch.setattr(rig.guard, "_rule_reasons", after_a_failed_save)
    with pytest.raises(NotWritten):
        rig.guard.place_order(rig.order("g1"))
    assert rig.sim.sent == []


def test_an_answer_that_may_not_have_arrived_leaves_the_order_listed_and_never_resends_it(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    assert rig.listed() == ["g1"] and rig.saved_ids() == ["g1"]
    rig.sim.fail.clear()
    again = rig.guard.place_order(rig.order("g1"))
    assert again.status is OrderStatus.PENDING and rig.sim.calls["place_order"] == 1
    again = rig.make().place_order(rig.order("g1"))                    # and not after a restart either
    assert again.status is OrderStatus.PENDING and rig.sim.calls["place_order"] == 1
    assert rig.listed() == ["g1"]


def test_a_reply_that_got_lost_after_the_order_arrived_is_answered_with_the_brokers_status(rig):
    rig.sim.lose_reply.add("place_order")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.lose_reply.clear()
    again = rig.guard.place_order(rig.order("g1"))
    assert again.client_order_id == "g1" and again.status in (OrderStatus.ACCEPTED, OrderStatus.PENDING)
    assert rig.sim.sent == ["g1"]


def test_a_status_that_cannot_be_read_says_the_outcome_is_unknown_and_sends_nothing(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "no status")
    again = rig.guard.place_order(rig.order("g1"))
    assert again.status is OrderStatus.PENDING and "unknown" in again.message
    assert rig.sim.calls["place_order"] == 1                           # asked once, never again


@pytest.mark.parametrize("status", [400, 401, 403, 404, 405, 415, 422, 429])
def test_a_definite_refusal_is_a_rejection_and_the_same_one_the_next_time(rig, status):
    rig.sim.fail["place_order"] = BrokerRequestError(status, "NO", "refused")
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and rig.listed() == [] and rig.saved_ids() == []
    rig.sim.fail.clear()
    again = rig.guard.place_order(rig.order("g1"))
    assert again.status is OrderStatus.REJECTED and again.message == rig.guard._state.ids["g1"]["reject"]
    assert rig.sim.calls["place_order"] == 1


@pytest.mark.parametrize("error", [BrokerRequestError(409, "CONFLICT", "x"), BrokerRequestError(408, None, None),
                                   BrokerRequestError(400, "DUPLICATE_ORDER", "dup"), OSError("reset")])
def test_a_failure_that_does_not_prove_the_order_never_arrived_keeps_it_listed(rig, error):
    rig.sim.fail["place_order"] = error
    with pytest.raises(type(error)):
        rig.guard.place_order(rig.order("g1"))
    assert rig.listed() == ["g1"] and rig.guard._state.ids["g1"]["reject"] is None


def test_a_request_the_limiter_stopped_was_not_sent_and_its_id_is_free(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.sim.fail["place_order"] = LimiterError("not sent")
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and rig.listed() == [] and "g1" not in rig.guard._state.ids
    assert rig.saved_ids() == []
    rig.sim.fail.clear()
    assert rig.guard.place_order(rig.order("g1")).status is not OrderStatus.REJECTED


def test_an_order_the_broker_returns_as_rejected_stays_listed_until_a_status_read_says_so(rig):
    rig.sim.returns_rejected = True
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and rig.listed() == ["g1"]
    assert rig.guard._state.ids["g1"]["reject"] is None            # no verdict on the order: it may be live


def test_a_repeated_id_with_another_request_is_rejected_and_says_nothing_of_the_first(rig):
    rig.guard.place_order(rig.order("g1", qty=1))
    other = rig.guard.place_order(rig.order("g1", qty=2))
    assert other.status is OrderStatus.REJECTED and "different request" in other.message
    assert rig.sim.sent == ["g1"] and rig.listed() == ["g1"] and rig.guard._state.ids["g1"]["reject"] is None


def test_an_id_already_sent_is_answered_by_the_brokers_status_and_not_sent_again(rig):
    rig.guard.place_order(rig.order("g1"))
    again = rig.guard.place_order(rig.order("g1"))
    assert again.client_order_id == "g1" and rig.sim.sent == ["g1"] and rig.sim.calls["order_status"] == 1


def test_a_final_status_read_takes_the_order_off_the_list_and_the_id_stays_used(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    assert rig.guard.place_order(rig.order("g1")).status is OrderStatus.CANCELLED
    assert rig.listed() == [] and "g1" in rig.guard._state.ids
    assert rig.guard.place_order(rig.order("g1")).status is OrderStatus.CANCELLED and rig.sim.sent == ["g1"]


def test_a_released_id_answers_pending_without_a_status_read_and_is_never_sent_again(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    rig.guard.release("g1", "checked at Webull", override=False)
    reads = rig.sim.calls["order_status"]
    answer = rig.guard.place_order(rig.order("g1"))
    assert answer.status is OrderStatus.PENDING and "released" in answer.message
    assert rig.guard.order_status("g1").status is OrderStatus.PENDING
    assert rig.sim.calls["order_status"] == reads and rig.sim.sent == ["g1"]


def test_a_buy_is_refused_and_its_id_burned_while_halted_and_a_sell_is_not(rig):
    rig.guard.halt("test")
    buy = rig.guard.place_order(rig.order("b1", side=Side.BUY))
    assert buy.status is OrderStatus.REJECTED and "halted" in buy.message and rig.sim.sent == []
    assert rig.guard.place_order(rig.order("b1", side=Side.BUY)).message == buy.message
    assert rig.guard._state.ids["b1"]["reject"] == buy.message and rig.saved()["ids"]["b1"]["reject"] == buy.message
    assert rig.guard.place_order(rig.order("s1", side=Side.SELL)).status is not OrderStatus.REJECTED
    assert rig.sim.sent == ["s1"]


def test_a_buy_of_a_share_off_the_universe_is_refused(rig):
    more = bars()
    more["TSLA"] = Bar(more["NVDA"].ts, D(50), D(50), D(50), D(50), D(10_000))
    rig.sim.on_bars(more)
    event = rig.guard.place_order(rig.order("b1", side=Side.BUY, symbol="TSLA"))
    assert event.status is OrderStatus.REJECTED and "universe" in event.message and rig.sim.sent == []


def test_no_ordinary_order_may_carry_an_exit_id(rig):
    event = rig.guard.place_order(rig.order("flattenNVDA1"))
    assert event.status is OrderStatus.REJECTED and rig.sim.sent == [] and rig.listed() == []


def test_a_bad_order_is_refused_before_anything_is_looked_at(rig):
    with pytest.raises(OrderValidationError):
        rig.guard.place_order(rig.order("g1", qty=0))
    assert rig.sim.sent == []


def test_a_buy_asks_as_general_and_a_sell_as_a_sell(rig):
    rig.guard.start_day()
    asked = []
    rig.sim.on_place = lambda o: asked.append((o.side, rig.limiter._asked()[0]))
    rig.guard.place_order(rig.order("b1", side=Side.BUY))
    rig.guard.place_order(rig.order("s1", side=Side.SELL))
    assert asked == [(Side.BUY, Caller.GENERAL), (Side.SELL, Caller.SELL)]


def test_the_id_of_an_order_the_list_already_holds_is_not_used_for_a_new_one(rig):
    rig.hand("hand1")
    rig.guard.open_orders()
    event = rig.guard.place_order(rig.order("hand1"))
    assert event.status is OrderStatus.REJECTED and "already listed" in event.message and rig.sim.sent == []


# ---------------- the public reads, cancel, halt ----------------
def test_the_open_list_read_is_recorded_and_saved(rig):
    rig.hand("hand1")
    assert [r.client_order_id for r in rig.guard.open_orders()] == ["hand1"]
    assert rig.listed() == ["hand1"] and rig.saved_ids() == ["hand1"]


def test_a_failed_save_after_a_read_does_not_fail_the_read(rig, monkeypatch):
    rig.hand("hand1")
    fail_saves(monkeypatch)
    assert [r.client_order_id for r in rig.guard.open_orders()] == ["hand1"] and rig.listed() == ["hand1"]


def test_cancel_sends_the_cancel_notes_it_and_removes_nothing(rig):
    rig.hand("hand1")
    rig.guard.open_orders()
    assert rig.guard.cancel_order("hand1").status is OrderStatus.CANCELLED
    (e,) = rig.guard.entries()
    assert e.cancel_asked is not None


def test_account_state_is_two_reads_started_only_if_both_fit(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    state = rig.guard.account_state()
    assert state.positions and rig.sim.calls["positions"] == 1 and rig.sim.calls["balance"] == 1
    for _ in range(2):
        rig.guard.account_state()
    with pytest.raises(RateLimited, match="no room"):                  # 6 of the 10 places are used; 4 are kept back
        rig.guard.account_state()
    assert rig.sim.calls["positions"] == 3 and rig.sim.calls["balance"] == 3


def test_halt_is_saved_whatever_the_disk_does_and_reset_halt_keeps_it_if_it_cannot_clear_it(rig, monkeypatch):
    fail_saves(monkeypatch)
    rig.guard.halt("stop")
    assert rig.guard.halted == "stop"
    with pytest.raises(OSError):
        rig.guard.reset_halt()
    assert rig.guard.halted == "stop"
    monkeypatch.undo()
    rig.guard.reset_halt()
    assert rig.guard.halted is None and rig.saved()["halted"] is None


def test_halt_is_on_disk_before_it_asks_the_broker_anything(rig):
    seen, real = [], rig.sim._go

    def go(method):
        seen.append((method, rig.saved()["halted"]))
        real(method)

    rig.sim._go = go
    rig.guard.halt("stop")
    assert seen == [("open_orders", "stop")]


def test_reset_halt_is_refused_while_blocked(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    with pytest.raises(RuntimeError, match="clear_block"):
        rig.guard.reset_halt()
    assert rig.guard.halted


# ---------------- reconcile ----------------
def test_reconcile_lists_what_the_broker_shows_settles_what_it_says_and_saves(rig):
    rig.hand("hand1")
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    report = rig.guard.reconcile()
    assert rig.listed() == ["hand1"] and report.unconfirmed == () and report.problems == () and report.saved
    assert rig.saved_ids() == ["hand1"]


def test_an_order_whose_status_cannot_be_read_still_counts_and_is_named(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "x")
    report = rig.guard.reconcile()
    assert rig.listed() == ["g1"] and report.problems and "status of g1" in report.problems[0]


def test_an_order_the_broker_has_no_record_of_is_not_dropped_the_same_day(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail.clear()
    report = rig.guard.reconcile()
    assert rig.listed() == ["g1"] and report.unconfirmed == ("g1",)


def test_an_order_that_never_arrived_leaves_by_expiry_once_a_session_has_closed(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail.clear()
    rig.clock.now = TUE + timedelta(days=1, hours=1)
    rig.guard.reconcile()
    assert rig.listed() == []


def test_an_open_list_that_cannot_be_read_judges_nothing(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.fail["open_orders"] = BrokerRequestError(500, "DOWN", "x")
    with pytest.raises(BrokerRequestError):
        rig.guard.reconcile()
    assert rig.listed() == ["g1"]


def test_status_reads_past_the_operations_deadline_are_not_made_and_those_orders_still_count(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST, status_seconds=0)
    for n in range(3):
        rig.hand(f"hand{n}")
    rig.guard.open_orders()
    rig.clock.now += timedelta(seconds=60)
    report = rig.guard.reconcile()
    assert len(rig.listed()) == 3
    assert rig.sim.calls["order_status"] < 3 and report.problems


# ---------------- release ----------------
def test_release_needs_the_order_off_the_list_and_a_status_that_says_it_is_done(rig):
    rig.hand("hand1")
    rig.guard.open_orders()
    with pytest.raises(ReleaseRefused, match="working"):
        rig.guard.release("hand1", "looked")
    assert rig.listed() == ["hand1"]
    rig.sim.cancel_order("hand1")
    rig.guard.release("hand1", "cancelled at Webull")
    assert rig.listed() == [] and rig.guard._state.ids["hand1"] == {"fp": None, "reject": None,
                                                                   "note": "cancelled at Webull"}


def test_a_released_order_mizan_sent_keeps_its_fingerprint(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    rig.guard.release("g1", "gone")
    rec = rig.guard._state.ids["g1"]
    assert rec["fp"] and rec["note"] == "gone"
    assert rig.saved()["ids"]["g1"]["note"] == "gone"


def test_a_failed_status_read_releases_only_on_the_operators_override(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "x")
    with pytest.raises(ReleaseRefused, match="override"):
        rig.guard.release("g1", "looked", override=False)
    assert rig.listed() == ["g1"]
    rig.guard.release("g1", "looked at Webull by hand", override=True)
    assert rig.listed() == [] and any("override" in n for n in rig.guard.notes)


def test_a_status_that_says_working_is_never_released_even_with_the_override(rig):
    rig.guard.place_order(rig.order("g1"))
    with pytest.raises(ReleaseRefused):
        rig.guard.release("g1", "x", override=True)                    # the open list shows it
    assert rig.listed() == ["g1"]


def test_a_release_answers_yes_though_its_save_fails_and_the_order_is_gone_from_memory(rig, monkeypatch):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    fail_saves(monkeypatch)
    rig.guard.release("g1", "gone")
    assert rig.listed() == [] and rig.guard._state.ids["g1"]["note"] == "gone"


def test_a_release_with_an_unreadable_open_list_removes_nothing(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    rig.sim.fail["open_orders"] = BrokerRequestError(500, "DOWN", "x")
    with pytest.raises(ReleaseRefused, match="open list"):
        rig.guard.release("g1", "gone")
    assert rig.listed() == ["g1"]


@pytest.mark.parametrize("reason", ["", "  ", None])
def test_a_release_needs_a_reason(rig, reason):
    rig.guard.place_order(rig.order("g1"))
    with pytest.raises(ReleaseRefused, match="reason"):
        rig.guard.release("g1", reason)


def test_a_released_hand_order_id_cannot_be_used_for_an_order_of_ours(rig):
    rig.hand("hand1")
    rig.guard.open_orders()
    rig.sim.cancel_order("hand1")
    rig.guard.release("hand1", "gone")
    event = rig.guard.place_order(rig.order("hand1"))
    assert event.status is OrderStatus.REJECTED and rig.sim.sent == []


# ---------------- clear_block ----------------
def blocked_rig(rig, monkeypatch):
    refuse_saves(monkeypatch)
    event = rig.guard.place_order(rig.order("g0"))        # the save after its first read is refused
    assert event.status is OrderStatus.REJECTED and rig.guard.blocked and rig.sim.sent == []
    monkeypatch.undo()


def test_clear_block_reads_the_broker_saves_then_lifts_and_leaves_the_halt(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    said = rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked is None and not marker(rig).exists() and rig.guard.halted and "baseline" in said
    assert rig.guard.place_order(rig.order("g1", side=Side.SELL)).status is not OrderStatus.REJECTED
    assert rig.make().blocked is None


def test_clear_block_is_refused_while_the_open_list_cannot_be_read(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    rig.sim.fail["open_orders"] = BrokerRequestError(500, "DOWN", "x")
    with pytest.raises(BrokerRequestError):
        rig.guard.clear_block("checked")
    assert rig.guard.blocked and marker(rig).exists()


def test_clear_block_does_not_lift_if_the_save_is_refused_again(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    refuse_saves(monkeypatch)
    with pytest.raises(StateRefused):
        rig.guard.clear_block("checked")
    assert rig.guard.blocked and marker(rig).exists()


def test_a_save_refused_during_the_clearing_itself_keeps_the_block(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    rig.hand("hand1")
    real = state_module._checked_text
    calls = []

    def once(state, now):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("injected: refused once")
        return real(state, now)

    monkeypatch.setattr(state_module, "_checked_text", once)
    with pytest.raises(StateRefused, match="again"):
        rig.guard.clear_block("checked")
    assert rig.guard.blocked and marker(rig).exists()
    monkeypatch.undo()
    rig.guard.clear_block("checked again")
    assert rig.guard.blocked is None and not marker(rig).exists()


def test_clear_block_needs_a_reason(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    with pytest.raises(ValueError, match="reason"):
        rig.guard.clear_block(" ")


# ---------------- start_day ----------------
def test_start_day_records_the_baseline_and_saves_it(rig):
    equity = rig.guard.start_day()
    assert equity == D(100_000) - D(1000) + D(1000) or equity > 0
    assert rig.saved()["baseline"]["date"] == "2026-11-24"
    with pytest.raises(RuntimeError, match="already ran"):
        rig.guard.start_day()
    with pytest.raises(ValueError, match="reason"):
        rig.guard.start_day(force=True)
    rig.guard.start_day(force=True, reason="test")
    assert len(rig.saved()["baseline_history"]) == 2


def test_start_day_is_refused_while_blocked(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    with pytest.raises(RuntimeError, match="clear_block"):
        rig.guard.start_day()


def test_a_baseline_that_could_not_be_saved_is_not_taken(rig, monkeypatch):
    fail_saves(monkeypatch)
    with pytest.raises(OSError):
        rig.guard.start_day()
    assert rig.guard._state.baseline is None and rig.guard._state.baseline_history == []


def test_start_day_fails_closed_on_a_missing_or_old_price(rig):
    rig.quote = lambda symbol: None
    rig.make()
    with pytest.raises(ValueError, match="no market price"):
        rig.guard.start_day()
    rig.quote = lambda symbol: Quote(D(100), rig.clock.now - timedelta(minutes=5))
    rig.make()
    with pytest.raises(ValueError, match="stale"):
        rig.guard.start_day()


def test_a_second_baseline_after_a_loss_over_the_limit_needs_accept_loss(rig):
    rig.guard.start_day()
    rig.sim.on_bars(bars(price=10))                                     # the holding falls in value
    rig.quote = lambda symbol: Quote(D(10), rig.clock.now) if symbol == "NVDA" else Quote(D(200), rig.clock.now)
    rig.make()
    with pytest.raises(RuntimeError, match="accept_loss"):
        rig.guard.start_day(force=True, reason="x")
    rig.guard.start_day(force=True, reason="x", accept_loss=True)


def test_the_guard_says_it_sizes_orders(rig):
    assert NewGuard.SIZES_ORDERS is True


# ---------------- what the other operations do when the state will not save ----------------
def test_a_refused_save_in_a_read_blocks_and_halts_too_not_only_one_in_a_send(rig, monkeypatch):
    rig.hand("hand1")
    refuse_saves(monkeypatch)
    rig.guard.open_orders()
    assert rig.guard.blocked and rig.guard.halted and marker(rig).exists()


def test_a_clock_that_goes_wrong_in_the_middle_stops_an_order_and_not_a_halt(rig):
    rig.clock.now = datetime(2026, 11, 24, 10, 0)
    rig.guard.halt("stop")                                             # the halt goes on; its save is the clock's loss
    assert rig.guard.halted == "stop"
    with pytest.raises(ValueError, match="UTC offset"):
        rig.guard.place_order(rig.order("g1"))
    assert rig.sim.sent == []


def test_reconcile_reports_how_a_finished_exit_ended_once_and_drops_it(rig):
    exit_order = rig.order("flattenNVDA1", kind="market", qty=2)
    rig.guard._state.orders.sending(exit_order, rig.clock.now, exit_order=True)
    rig.guard._state.orders.send_ended("flattenNVDA1", rig.clock.now)
    ChaosSim.place_order(rig.sim, exit_order)
    rig.sim.on_bars(bars())                                            # the sale fills
    report = rig.guard.reconcile()
    assert [cid for cid, _ in report.ended_exits] == ["flattenNVDA1"] and report.ended_exits[0][1].status
    assert rig.listed() == [] and rig.guard.reconcile().ended_exits == ()


def test_an_unreadable_state_lets_halt_and_the_reads_through_and_reset_halt_stays_refused(rig):
    rig.path.write_text("{not json", encoding="utf-8")
    guard = rig.make()
    guard.halt("more")
    with pytest.raises(RuntimeError, match="blocked"):
        guard.reset_halt()
    assert guard.positions() and guard.balance()
    assert rig.path.read_text(encoding="utf-8") == "{not json"


# ---------------- the lock rule (review-6b-fixes, finding 1) ----------------
def test_no_send_comes_between_an_open_list_request_and_the_recording_of_its_reply(rig):
    """The lock is held from before the request until the reply is recorded, so a send on another thread waits."""
    import threading
    rig.hand("hand1")
    done, order_of_events, fired = threading.Event(), [], []
    real = rig.sim.open_orders_page

    def other_thread():
        order_of_events.append("send started")
        rig.guard.place_order(rig.order("g1"))
        order_of_events.append("send done")
        done.set()

    def watched(page):
        if not fired:                                       # the other thread's own sizing reads come through here too
            fired.append(1)
            threading.Thread(target=other_thread).start()
            assert not done.wait(0.3), "a send went through while the open list was being read"
            order_of_events.append("read going on")
        return real(page)

    rig.sim.open_orders_page = watched
    rows = rig.guard.open_orders()
    assert done.wait(5) and [r.client_order_id for r in rows] == ["hand1"]
    assert order_of_events == ["send started", "read going on", "send done"] and rig.sim.sent == ["g1"]
    assert sorted(rig.listed()) == ["g1", "hand1"]


def test_a_folder_that_cannot_be_listed_later_blocks_the_next_order(rig, monkeypatch):
    def denied(*a):
        raise PermissionError("cannot list")

    monkeypatch.setattr(state_module.os, "listdir", denied)
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and "cannot be checked" in event.message and rig.sim.sent == []
    assert rig.guard.blocked and rig.guard.halted


def test_the_public_status_read_answers_a_burned_id_without_the_broker_and_feeds_the_list(rig):
    rig.guard.halt("test")
    burned = rig.guard.place_order(rig.order("b1", side=Side.BUY))
    assert rig.guard.order_status("b1").message == burned.message and rig.sim.calls["order_status"] == 0
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    assert rig.guard.order_status("g1").status is OrderStatus.CANCELLED
    assert rig.listed() == [] and rig.sim.calls["order_status"] == 1


def test_an_order_that_is_shown_by_no_read_and_whose_status_fails_is_unconfirmed(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "x")
    report = rig.guard.reconcile()
    assert report.unconfirmed == ("g1",) and report.problems and rig.listed() == ["g1"]


# ---------------- rule 4: an order is sized only from fresh reads (piece 6g) ----------------
from mizan.brokers.base import OpenOrder, OrderRequest, OrderType, Position, TimeInForce  # noqa: E402


def sized(event, rig, sent=1):
    """The guard let it through: it reached the book and was not rejected for a rule."""
    return event.status is not OrderStatus.REJECTED and len(rig.sim.sent) == sent


def refused(event, rig, words):
    return event.status is OrderStatus.REJECTED and words in event.message and rig.sim.sent == []


def hand_row(cid="hand1", symbol="NVDA", side=Side.SELL, quantity=D(4), kind=OrderType.LIMIT, limit=D(104), stop=None,
             tif=TimeInForce.DAY):
    return OpenOrder(client_order_id=cid, symbol=symbol, side=side, order_type=kind, quantity=quantity,
                     time_in_force=tif, limit_price=limit, stop_price=stop)


def test_the_reads_come_in_the_plans_order_and_the_balance_only_for_a_buy(rig):
    rig.guard.start_day()
    rig.sim.log.clear()
    rig.guard.place_order(rig.order("s1", side=Side.SELL))
    assert rig.sim.log == ["open_orders", "positions", "balance", "place_order"]      # nothing judged yet: L5
    rig.sim.log.clear()
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "x")        # s1 is listed and shown: no status read
    rig.guard.place_order(rig.order("b1", side=Side.BUY))
    assert rig.sim.log == ["open_orders", "positions", "balance", "place_order"]
    assert rig.sim.calls["order_status"] == 0


def test_a_sell_of_more_than_the_free_shares_is_refused_and_its_id_burned(rig):
    event = rig.guard.place_order(rig.order("s1", qty=11))
    assert refused(event, rig, "sellable 10")
    assert rig.guard._state.ids["s1"]["reject"] == event.message
    assert rig.guard.place_order(rig.order("s1", qty=11)).message == event.message
    assert rig.sim.calls["open_orders"] == 1                         # the repeat reads nothing
    assert sized(rig.guard.place_order(rig.order("s2", qty=10)), rig)


def test_a_listed_sell_reserves_its_shares_whether_or_not_the_broker_shows_it(rig):
    assert sized(rig.guard.place_order(rig.order("s1", qty=6)), rig)
    assert refused_after(rig, rig.guard.place_order(rig.order("s2", qty=6)), "sellable 4")
    rig.sim.cancel_order("s1")                                        # the book forgets it; the guard has not asked
    rig.sim.sent.clear()
    assert sized(rig.guard.place_order(rig.order("s3", qty=6)), rig)  # the status read says cancelled: freed


def refused_after(rig, event, words):
    return event.status is OrderStatus.REJECTED and words in event.message


def test_a_sell_whose_status_cannot_be_read_still_counts_and_is_named(rig):
    rig.guard.place_order(rig.order("s1", qty=6))
    rig.sim.cancel_order("s1")
    rig.sim.fail["order_status"] = BrokerRequestError(500, "DOWN", "x")
    event = rig.guard.place_order(rig.order("s2", qty=6))
    assert refused_after(rig, event, "sellable 4") and any("counted although unread" in n for n in rig.guard.notes)


def test_a_hand_sell_the_open_list_shows_reserves_shares(rig):
    rig.hand("hand1", qty=7)
    assert refused_after(rig, rig.guard.place_order(rig.order("s1", qty=4)), "sellable 3")
    assert sized(rig.guard.place_order(rig.order("s2", qty=3)), rig, sent=1)


@pytest.mark.parametrize("row", [hand_row(symbol=None), hand_row(symbol="NVDA.US"), hand_row(side=None),
                                 hand_row(cid="", symbol=None)])
def test_an_order_that_may_belong_to_any_share_counts_against_every_symbol_by_its_quantity(rig, row):
    rig.sim.extra_rows = [row]
    assert refused_after(rig, rig.guard.place_order(rig.order("s1", qty=7)), "sellable 6")
    assert sized(rig.guard.place_order(rig.order("s2", qty=6)), rig)          # every sell may use the shares left


def test_an_order_of_unreadable_symbol_blocks_buys_and_names_itself(rig):
    rig.guard.start_day()
    rig.sim.extra_rows = [hand_row(symbol=None)]
    event = rig.guard.place_order(rig.order("b1", side=Side.BUY))
    assert refused_after(rig, event, "blocks buys") and rig.sim.sent == []


def test_a_sell_that_got_no_answer_reserves_its_shares_for_good(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("s1", qty=6))
    rig.sim.fail.clear()
    assert refused_after(rig, rig.guard.place_order(rig.order("s2", qty=6)), "sellable 4")   # D-B: not presumed lost


def test_only_the_statuses_that_could_matter_are_read(rig):
    rig.guard.start_day()
    rig.guard.place_order(rig.order("s1", qty=1))
    rig.guard.place_order(rig.order("b1", side=Side.BUY, qty=1))
    rig.sim.cancel_order("s1")
    rig.sim.cancel_order("b1")
    rig.sim.calls.clear()
    rig.guard.place_order(rig.order("b2", side=Side.BUY, qty=1))
    assert rig.sim.calls["order_status"] == 1                                 # b1, not s1
    rig.sim.calls.clear()
    rig.guard.place_order(rig.order("s2", qty=1))
    assert rig.sim.calls["order_status"] == 1                                 # s1 (b2 is shown working)


def test_a_buy_needs_a_baseline_of_today(rig):
    assert refused_after(rig, rig.guard.place_order(rig.order("b1", side=Side.BUY)), "start_day")
    rig.guard.start_day()
    assert sized(rig.guard.place_order(rig.order("b2", side=Side.BUY)), rig)
    rig.clock.now += timedelta(days=1)
    assert refused_after(rig, rig.guard.place_order(rig.order("b3", side=Side.BUY)), "baseline is from")


def buying(rig, cid, qty, symbol="NVDA", **kw):
    return rig.guard.place_order(rig.order(cid, side=Side.BUY, qty=qty, symbol=symbol, **kw))


def test_a_buy_over_the_buying_power_the_order_size_or_a_cap_is_refused(rig):
    rig.guard.start_day()
    assert refused(buying(rig, "b1", 101, kind="market"), rig, "max_order_qty")
    assert refused(buying(rig, "b2", 60, kind="market"), rig, "max_order_notional")
    rig.sim._settled = D(100)                                                # little cash left
    assert refused(buying(rig, "b3", 2), rig, "buying power")


def test_listed_buys_count_toward_the_position_and_total_caps_whether_shown_or_not(rig):
    rig.guard.start_day()
    assert sized(buying(rig, "b1", 15), rig)                                  # 1000 held + 1485 = 2485 of 2500
    assert refused_after(rig, buying(rig, "b2", 1), "max_position_notional")
    rig.sim.cancel_order("b1")                                                # the book forgets it; the list does not
    event = buying(rig, "b3", 15)
    assert sized(event, rig, sent=2)                                          # the status read frees b1
    assert refused_after(rig, buying(rig, "b4", 8, symbol="AAPL"), "max_total_exposure")


def test_a_buy_whose_order_never_reached_the_book_still_counts_toward_the_caps(rig):
    rig.guard.start_day()
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        buying(rig, "b1", 15)
    rig.sim.fail.clear()
    assert refused_after(rig, buying(rig, "b2", 15), "max_position_notional")


def test_a_fat_finger_price_is_refused_and_a_market_sell_needs_no_price(rig):
    wild = OrderRequest("NVDA", Side.SELL, OrderType.LIMIT, D(1), limit_price=D(160), client_order_id="s1")
    assert refused_after(rig, rig.guard.place_order(wild), "deviates")
    far = OrderRequest("NVDA", Side.SELL, OrderType.STOP_LOSS, D(1), stop_price=D(70), client_order_id="s2")
    assert refused_after(rig, rig.guard.place_order(far), "below market")
    rig.quote = lambda symbol: None
    rig.make()
    assert refused_after(rig, rig.guard.place_order(rig.order("s3", kind="stop")), "no market price")
    market = rig.guard.place_order(rig.order("s4", kind="market", qty=2))
    assert market.status is not OrderStatus.REJECTED and rig.sim.sent == ["s4"]


def test_a_buy_with_no_price_or_an_old_one_is_refused(rig):
    rig.guard.start_day()
    rig.quote = lambda symbol: Quote(D(100), rig.clock.now - timedelta(minutes=5))
    rig.make()
    assert refused_after(rig, buying(rig, "b1", 1), "stale")


def test_hours_are_judged_after_the_reads(rig):
    rig.clock.now = TUE.replace(hour=17)
    event = rig.guard.place_order(rig.order("s1"))
    assert refused_after(rig, event, "regular session")
    assert rig.sim.calls["open_orders"] == 1 and rig.sim.calls["positions"] == 1       # the reads came first


def test_the_last_seconds_before_the_close_are_refused(rig):
    rig.clock.now = TUE.replace(hour=15, minute=59, second=57)
    assert rig.guard.place_order(rig.order("s1")).status is OrderStatus.REJECTED


@pytest.mark.parametrize(("failing", "words"), [("open_orders", "open orders"), ("positions", "account")])
def test_a_read_that_fails_means_nothing_is_sized_nothing_sent_and_no_id_burned(rig, failing, words):
    rig.sim.fail[failing] = BrokerRequestError(500, "DOWN", "x")
    event = rig.guard.place_order(rig.order("s1"))
    assert refused(event, rig, "nothing sized") and words in event.message and "s1" not in rig.guard._state.ids
    rig.sim.fail.clear()
    assert sized(rig.guard.place_order(rig.order("s1")), rig)


def test_a_buys_balance_read_failing_stops_the_buy_and_a_sell_never_asks_for_it(rig):
    rig.guard.start_day()
    rig.sim.fail["balance"] = BrokerRequestError(500, "DOWN", "x")
    assert refused(buying(rig, "b1", 1), rig, "nothing sized")
    assert sized(rig.guard.place_order(rig.order("s1")), rig)


def test_a_buy_is_not_started_without_room_for_both_account_reads(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.start_day()
    for _ in range(2):
        rig.guard.account_state()                               # 6 of the 10 places in the window
    event = buying(rig, "b1", 1)
    assert refused_after(rig, event, "no room") and "b1" not in rig.guard._state.ids
    assert sized(rig.guard.place_order(rig.order("s1")), rig)   # a sell may use the reserve


def test_a_sell_reads_as_a_sell_and_a_buy_as_general(rig):
    rig.guard.start_day()
    asked = []
    real = rig.sim.open_orders_page

    def watched(page):
        asked.append(rig.limiter._asked()[0])
        return real(page)

    rig.sim.open_orders_page = watched
    rig.guard.place_order(rig.order("s1"))
    buying(rig, "b1", 1)
    assert asked == [Caller.SELL, Caller.GENERAL]


def test_a_read_whose_save_fails_stops_the_order_after_it_was_sized(rig, monkeypatch):
    fail_saves(monkeypatch)
    with pytest.raises(NotWritten):
        rig.guard.place_order(rig.order("s1"))
    assert rig.sim.sent == [] and rig.sim.calls["positions"] == 1       # sized first, then refused for the save


def test_a_listed_sell_that_never_arrived_expires_during_the_next_days_sizing(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("s1", qty=6))
    rig.sim.fail.clear()
    assert refused_after(rig, rig.guard.place_order(rig.order("s2", qty=6)), "sellable 4")
    rig.clock.now += timedelta(days=1, hours=1)                   # a session has closed since: DAY order, no such order
    rig.sim.sent.clear()
    assert sized(rig.guard.place_order(rig.order("s3", qty=6)), rig) and "s1" not in rig.listed()


def test_a_buy_is_priced_at_its_own_limit_and_a_market_buy_at_the_collar(rig):
    rig.guard.start_day()                                          # 10 NVDA held: 1000 of the 2500 position cap
    wide = OrderRequest("NVDA", Side.BUY, OrderType.LIMIT, D(15), limit_price=D(104), client_order_id="b1")
    assert refused(rig.guard.place_order(wide), rig, "max_position_notional")       # 15 * 104 = 1560, not 1500
    assert refused(buying(rig, "b2", 15, kind="market"), rig, "max_position_notional")   # 15 * 102 = 1530
    assert sized(buying(rig, "b3", 14, kind="market"), rig)                         # 14 * 102 = 1428


def test_a_sell_is_priced_at_its_own_limit_for_the_order_size_cap(tmp_path):
    small = RiskConfig(universe=CONFIG.universe, max_order_qty=D(100), max_order_notional=D(1020),
                       max_position_notional=D(2500), max_total_exposure=D(4000), max_daily_loss=D(500),
                       max_price_deviation=D("0.05"), calendar=CALENDAR)
    rig = Rig(tmp_path, config=small)
    assert refused(rig.guard.place_order(rig.order("s1", qty=10)), rig, "max_order_notional")   # 10 * 103 > 1020
    assert sized(rig.guard.place_order(rig.order("s2", qty=9)), rig)


# ---------------- the daily-loss limit, the halt flag and monitor (piece 6h; rule 4, L1 to L5) ----------------
SECOND = timedelta(seconds=1)


def crash_price(rig, price=40):
    """NVDA falls: 10 shares held, baseline 100,000, a loss of 600 at 40 against the limit of 500."""
    rig.prices["NVDA"] = D(price)


def monitored(rig):
    return rig.guard.monitor()


def test_monitor_without_a_baseline_of_today_judges_nothing_and_reads_nothing(rig):
    report = monitored(rig)
    assert not report.judged and "no baseline" in report.problems[0] and sum(rig.sim.calls.values()) == 0


def test_monitor_judges_a_set_and_reads_the_account_only_when_nothing_was_judged_for_ten_seconds(rig):
    rig.guard.start_day()
    rig.sim.log.clear()
    report = monitored(rig)
    assert report.judged and report.verdict == "ok" and rig.sim.log == ["positions", "balance"]
    assert rig.guard.last_judged == rig.clock.now
    rig.clock.now += 9 * SECOND
    assert monitored(rig).problems == () and rig.sim.log == ["positions", "balance"]          # L4: nothing read
    rig.clock.now += 1 * SECOND
    assert monitored(rig).judged and rig.sim.log == ["positions", "balance", "positions", "balance"]


def test_one_breach_sets_nothing_and_is_not_saved_two_breaches_apart_set_the_halt(rig):
    rig.guard.start_day()
    crash_price(rig)
    assert monitored(rig).verdict == "breach" and rig.guard.halted is None
    assert rig.saved()["halted"] is None
    again = rig.make()                                                   # a restart forgets the first breach
    rig.clock.now += 10 * SECOND
    assert again.monitor().verdict == "breach" and again.halted is None  # ... so this is a first one again
    rig.clock.now += 10 * SECOND
    assert again.monitor().halted.startswith("daily loss limit reached")
    assert rig.saved()["halted"].startswith("daily loss limit reached")  # saved at once


def test_two_sets_less_than_two_seconds_apart_do_not_confirm_a_breach(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.clock.now += SECOND
    rig.guard.account_state()
    assert rig.guard.halted is None                                      # a fill between two calls can fake one
    rig.clock.now += 2 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted.startswith("daily loss")                    # the first one still stands (no age limit)


def test_a_set_without_a_breach_clears_the_first_one(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()                                            # first breach
    rig.prices["NVDA"] = D(100)
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()                                            # no breach: clears it
    crash_price(rig)
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()                                            # a first breach again, not a second
    assert rig.guard.halted is None
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted.startswith("daily loss")


def test_a_new_baseline_clears_the_first_one(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.guard.start_day(force=True, reason="new baseline", accept_loss=True)
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()                                            # the loss against the new baseline is nil
    assert rig.guard.halted is None


def test_a_set_that_cannot_be_judged_changes_nothing(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()                                            # first breach
    price = rig.prices.pop("NVDA")                                       # no price: the set cannot be judged
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted is None and not rig.guard.monitor().judged
    rig.prices["NVDA"] = price
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()                                            # the first breach still stands
    assert rig.guard.halted.startswith("daily loss")


def test_a_breach_refuses_the_buy_that_read_it_and_the_second_one_halts(rig):
    rig.guard.start_day()
    crash_price(rig)
    first = buying(rig, "b1", 1, kind="market")
    assert refused(first, rig, "daily loss limit") and rig.guard.halted is None
    rig.clock.now += 3 * SECOND
    second = buying(rig, "b2", 1, kind="market")
    assert refused(second, rig, "daily loss limit") and rig.guard.halted.startswith("daily loss")
    assert refused(buying(rig, "b3", 1, kind="market"), rig, "halted")


def test_a_sell_reads_the_balance_when_nothing_was_judged_for_ten_seconds_and_a_failed_read_does_not_stop_it(rig):
    rig.guard.start_day()
    rig.sim.log.clear()
    assert sized(rig.guard.place_order(rig.order("s1", kind="market", qty=1)), rig)
    assert rig.sim.log == ["open_orders", "positions", "balance", "place_order"]       # L5
    rig.sim.log.clear()
    assert sized(rig.guard.place_order(rig.order("s2", kind="market", qty=1)), rig, sent=2)
    assert "balance" not in rig.sim.log                                  # judged a moment ago
    rig.clock.now += 11 * SECOND
    rig.sim.fail["balance"] = BrokerRequestError(500, "DOWN", "x")
    assert sized(rig.guard.place_order(rig.order("s3", kind="market", qty=1)), rig, sent=3)
    assert any("balance not read" in n for n in rig.guard.notes)


def test_a_sells_set_judges_the_loss_too_and_the_sell_itself_goes_on(rig):
    rig.guard.start_day()
    crash_price(rig)
    assert sized(rig.guard.place_order(rig.order("s1", kind="market", qty=1)), rig)       # the first breach
    rig.clock.now += 11 * SECOND
    assert sized(rig.guard.place_order(rig.order("s2", kind="market", qty=1)), rig, sent=2)
    assert rig.guard.halted.startswith("daily loss")                    # the halt stops buys, not sells


def test_monitor_never_raises_for_a_broker_error_and_says_what_it_could_not_do(rig):
    rig.guard.start_day()
    rig.sim.fail["positions"] = BrokerRequestError(500, "DOWN", "x")
    report = monitored(rig)
    assert not report.judged and "could not be read" in report.problems[0]
    rig.sim.fail.clear()
    rig.prices.pop("NVDA")
    rig.clock.now += 10 * SECOND                                   # (it tries at most every 10 s)
    report = monitored(rig)
    assert not report.judged and "price" in report.problems[0]


def test_monitor_while_halted_judges_nothing_and_reads_no_account(rig):
    rig.guard.start_day()
    rig.guard.halt("stop")
    rig.sim.calls.clear()
    report = monitored(rig)
    assert report.halted == "stop" and not report.judged and report.problems == ()
    assert set(rig.sim.calls) == {"open_orders"}


def test_monitor_is_refused_a_set_without_room_and_says_so(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.start_day()
    for _ in range(2):
        rig.guard.account_state()
    rig.clock.now += 11 * SECOND
    report = monitored(rig)
    assert not report.judged and "could not be read" in report.problems[0]


def test_a_loss_halt_blocks_a_forced_baseline_until_it_is_reset(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    with pytest.raises(RuntimeError, match="daily-loss"):
        rig.guard.start_day(force=True, reason="x")
    rig.guard.reset_halt()
    assert rig.guard.halted is None


def test_d1_a_sale_between_the_two_reads_hides_the_loss_and_clears_a_pending_first_breach(rig):
    """Recorded, not decided (review-6d D1): the positions are read before the sale and the balance after it, so the
    shares and the proceeds both count, and the equity read is higher than the true one."""
    rig.guard.start_day()
    crash_price(rig)
    assert monitored(rig).verdict == "breach"                            # a first breach is pending
    rig.hand("sale", kind="market", qty=10)                              # a resting sale of every share
    rig.sim.before_balance = lambda: rig.sim.on_bars(bars(price=40))     # it fills between the two reads
    rig.clock.now += 11 * SECOND
    report = monitored(rig)
    assert report.verdict == "ok"                                        # 400 of shares and 400 of proceeds: 99,800
    rig.sim.before_balance = None
    rig.clock.now += 11 * SECOND
    assert monitored(rig).verdict == "breach" and rig.guard.halted is None   # the first breach was cleared


def test_a_loss_exactly_at_the_limit_is_a_breach(rig):
    rig.guard.start_day()
    crash_price(rig, 50)                                                  # 10 shares fall by 50: a loss of exactly 500
    assert monitored(rig).verdict == "breach"


def test_a_new_baseline_really_clears_a_first_breach(tmp_path):
    low = RiskConfig(universe=CONFIG.universe, max_order_qty=D(100), max_order_notional=D(5000),
                     max_position_notional=D(2500), max_total_exposure=D(4000), max_daily_loss=D(100),
                     max_price_deviation=D("0.05"), calendar=CALENDAR)
    rig = Rig(tmp_path, config=low)
    rig.guard.start_day()
    rig.prices["NVDA"] = D(85)                                           # a loss of 150 against the limit of 100
    rig.guard.account_state()                                            # a first breach
    rig.guard.start_day(force=True, reason="new baseline", accept_loss=True)   # its set breaches too, too close
    rig.prices["NVDA"] = D(70)                                           # a fresh loss of 150 against the new baseline
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted is None                                      # a first breach again, not a second one
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted.startswith("daily loss")


def test_a_reset_of_the_halt_clears_a_first_breach(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.guard.halt("by hand")
    rig.guard.reset_halt()
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted is None


def test_yesterdays_baseline_judges_nothing(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.clock.now += timedelta(days=1)
    rig.guard.account_state()
    rig.clock.now += 3 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted is None and rig.guard.last_judged is None


@pytest.mark.parametrize("operation", ["reset_halt", "start_day", "clear_block"])
def test_a_refused_save_in_these_operations_leaves_a_halt_with_the_block(rig, monkeypatch, operation):
    """Only the save the operation itself makes is refused (for clear_block, the lift's: the second)."""
    real = state_module._checked_text
    calls = []

    def second_or_first(state, now):
        calls.append(1)
        if len(calls) == (2 if operation == "clear_block" else 1):
            raise ValueError("injected: refused")
        return real(state, now)

    monkeypatch.setattr(state_module, "_checked_text", second_or_first)
    with pytest.raises(StateRefused):
        {"reset_halt": rig.guard.reset_halt, "start_day": rig.guard.start_day,
         "clear_block": lambda: rig.guard.clear_block("checked")}[operation]()
    assert rig.guard.blocked and rig.guard.halted and marker(rig).exists()


# ---------------- what the guard is FED (self-review of 6f to 6h): ids, reasons, figures, prices, clock -----------
LONE_HALF = chr(0xD800)                                  # half a surrogate pair: text that cannot be saved as it is


@pytest.mark.parametrize("bad", ["", "   ", None, 123, LONE_HALF])
def test_an_order_id_that_could_not_be_saved_is_refused_before_anything_is_stored(rig, bad):
    rig.guard.halt("test")                                          # so that a rule would refuse it, and burn the id
    rig.sim.calls.clear()
    order = OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(1), client_order_id=bad)
    with pytest.raises(OrderValidationError, match="client_order_id"):
        rig.guard.place_order(order)
    assert rig.guard.blocked is None and not marker(rig).exists() and sum(rig.sim.calls.values()) == 0
    assert rig.guard.place_order(rig.order("s1", kind="market")).status is not OrderStatus.REJECTED


@pytest.mark.parametrize("bad", [object(), 5, "  ", LONE_HALF])
def test_a_start_day_reason_that_is_not_text_is_refused_and_blocks_nothing(rig, bad):
    with pytest.raises(ValueError, match="text"):
        rig.guard.start_day(force=True, reason=bad)
    assert rig.guard.blocked is None and rig.guard.halted is None and rig.guard.baseline is None


@pytest.mark.parametrize("bad", [None, 7, object(), LONE_HALF, ""])
def test_a_halt_acts_whatever_it_is_given_as_a_reason(rig, bad):
    rig.guard.halt(bad)
    assert rig.guard.halted == "halt (no usable reason given)" and rig.guard.blocked is None
    assert rig.saved()["halted"] == rig.guard.halted


def test_a_release_or_clear_block_reason_that_cannot_be_saved_is_refused(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.sim.cancel_order("g1")
    with pytest.raises(ReleaseRefused, match="reason"):
        rig.guard.release("g1", LONE_HALF)
    assert rig.listed() == ["g1"] and rig.guard.blocked is None


def rows(*quantities, symbol="NVDA"):
    return lambda: tuple(Position(symbol, q, D(100)) for q in quantities)


def test_the_position_cap_counts_what_is_held_and_a_sell_only_the_largest_row(rig):
    rig.guard.start_day()
    rig.sim.positions = rows(D(22))                                     # 2200 of the 2500 position cap
    assert refused(buying(rig, "b1", 5, kind="market"), rig, "max_position_notional")
    rig.sim.positions = rows(D(2), D(3))
    assert refused_after(rig, rig.guard.place_order(rig.order("s1", kind="market", qty=4)), "sellable 3")
    assert sized(rig.guard.place_order(rig.order("s2", kind="market", qty=3)), rig)


@pytest.mark.parametrize("bad", [D("NaN"), D("Infinity"), 10.0, None, D(10) ** 20])
def test_a_position_that_cannot_be_counted_is_a_failed_read(rig, bad):
    rig.sim.positions = rows(bad)
    event = rig.guard.place_order(rig.order("s1", kind="market"))
    assert refused(event, rig, "nothing sized") and "s1" not in rig.guard._state.ids
    with pytest.raises(UnusableRead):
        rig.guard.account_state()


@pytest.mark.parametrize("bad", [D("NaN"), D("Infinity"), D("-Infinity"), 100.0, D(10) ** 20])
def test_a_cash_figure_that_cannot_be_counted_stops_a_buy_and_never_a_sell_and_judges_nothing(rig, bad):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()                                           # a first breach is pending
    rig.sim._settled = bad
    rig.clock.now += 11 * SECOND
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "nothing sized")
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)
    assert any("balance not read" in n for n in rig.guard.notes)
    report = rig.guard.monitor()
    assert not report.judged and "could not be read" in report.problems[0] and rig.guard.halted is None


def broken_feed(rig, symbol):
    real = rig.quote

    def quote(asked):
        if asked == symbol:
            raise ConnectionError("feed down")
        return real(asked)

    rig.quote = quote
    return rig.make()


def test_a_price_feed_that_raises_for_another_share_never_stops_a_closing_market_sell(rig):
    rig.guard.start_day()
    rig.sim.positions = lambda: (Position("NVDA", D(10), D(100)), Position("AAPL", D(1), D(200)))
    guard = broken_feed(rig, "AAPL")
    event = guard.place_order(rig.order("s1", kind="market"))
    assert event.status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]
    assert guard.last_judged is None                                     # that account could not be judged
    buy = guard.place_order(rig.order("b1", side=Side.BUY, kind="market"))
    assert buy.status is OrderStatus.REJECTED and "no market price for AAPL" in buy.message


def test_a_price_feed_that_raises_for_the_share_sold_still_lets_a_market_sell_out(rig):
    guard = broken_feed(rig, "NVDA")
    event = guard.place_order(rig.order("s1", kind="market"))
    assert event.status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]
    limit = guard.place_order(rig.order("s2", kind="limit"))
    assert limit.status is OrderStatus.REJECTED and "no market price" in limit.message


@pytest.mark.parametrize("quote", [Quote(D("NaN"), TUE), Quote(100.0, TUE), Quote(D(100), datetime(2026, 11, 24, 10)),
                                   Quote(D(100), None), object()])
def test_a_price_that_cannot_be_used_is_a_missing_price(rig, quote):
    rig.quote = lambda symbol: quote
    guard = rig.make()
    event = guard.place_order(rig.order("s1", kind="limit"))
    assert event.status is OrderStatus.REJECTED and "no market price" in event.message and rig.sim.sent == []


def test_any_other_failure_while_judging_stops_a_buy_and_not_a_sell(rig, monkeypatch):
    rig.guard.start_day()

    def broken(*args):
        raise RuntimeError("judging went wrong")

    monkeypatch.setattr(rig.guard, "_judge", broken)
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "could not be judged")
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)
    assert any("not judged" in n for n in rig.guard.notes)


def test_a_clock_that_fails_after_the_send_does_not_make_the_send_look_failed(rig):
    rig.sim.on_place = lambda o: setattr(rig.guard, "_clock", lambda: datetime(2026, 11, 24, 10, 0))
    event = rig.guard.place_order(rig.order("s1"))
    assert event.status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]
    (entry,) = rig.guard.entries()
    assert entry.sent is not None and any("clock failed" in n for n in rig.guard.notes)


# ---------------- the independent review of 6f to 6h ----------------
def asked_prices(rig, answers=()):
    """A price function that counts its calls and gives ``answers`` first (an exception is raised), then the truth."""
    real, calls, queue = rig.quote, Counter(), list(answers)

    def quote(symbol):
        calls[symbol] += 1
        if queue:
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return real(symbol)

    rig.quote = quote
    rig.make()
    return calls


@pytest.mark.parametrize("first", [ConnectionError("feed"), Quote(D(40), TUE - timedelta(seconds=60)), None])
def test_a_price_that_is_bad_once_cannot_let_a_buy_out_unjudged(rig, first):
    rig.guard.start_day()
    crash_price(rig)                                                      # a loss of 600 against the limit of 500
    asked_prices(rig, [first])
    event = buying(rig, "b1", 1, kind="market")
    assert event.status is OrderStatus.REJECTED and "price" in event.message and rig.sim.sent == []


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_an_order_asks_each_price_once_and_judges_and_sizes_with_that_answer(rig, side):
    rig.guard.start_day()
    rig.sim.positions = lambda: (Position("NVDA", D(10), D(100)), Position("AAPL", D(1), D(200)))
    calls = asked_prices(rig, [])
    rig.guard.place_order(rig.order("g1", side=side, kind="market"))
    assert calls == Counter(NVDA=1, AAPL=1) and rig.sim.sent == ["g1"]


def test_monitor_and_start_day_ask_each_price_once(rig):
    calls = asked_prices(rig)
    rig.guard.start_day()
    assert calls == Counter(NVDA=1)
    rig.clock.now += 11 * SECOND
    assert rig.guard.monitor().judged and calls == Counter(NVDA=2)


def test_the_baseline_is_valued_at_the_prices_its_set_was_judged_with(rig):
    asked_prices(rig, [Quote(D(90), TUE)])                              # asked a second time it would answer 100
    cash = rig.sim.balance().cash
    assert rig.guard.start_day() == cash + 10 * D(90)


def test_a_buy_whose_own_set_was_not_judged_goes_nowhere_and_burns_nothing(rig, monkeypatch):
    rig.guard.start_day()
    monkeypatch.setattr(rig.guard, "_judge", lambda *a: None)
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "was not judged") and "b1" not in rig.guard._state.ids
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)


def slow_prices(rig, seconds, symbol=None):
    real = rig.quote

    def quote(asked):
        answer = real(asked)
        if symbol is None or asked == symbol:
            rig.clock.now += seconds
        return answer

    rig.quote = quote
    rig.make()


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_a_price_function_that_takes_past_the_close_stops_the_order(rig, side):
    rig.guard.start_day()
    rig.clock.now = TUE.replace(hour=15, minute=59, second=30)
    slow_prices(rig, 40 * SECOND)
    assert refused(rig.guard.place_order(rig.order("g1", side=side, kind="market")), rig, "outside regular session")


def test_a_price_that_grows_old_while_the_others_are_asked_is_stale(rig):
    rig.guard.start_day()
    rig.sim.positions = lambda: (Position("NVDA", D(10), D(100)), Position("AAPL", D(1), D(200)))
    slow_prices(rig, 20 * SECOND, "NVDA")                                # AAPL is asked first: 20 s older at the end
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "stale price for AAPL")


def priced(cid, side, kind, qty, limit=None, stop=None):
    return OrderRequest("NVDA", side, kind, D(qty), client_order_id=cid,
                        limit_price=None if limit is None else D(limit), stop_price=None if stop is None else D(stop))


@pytest.mark.parametrize("kind, limit, stop", [(OrderType.MARKET, 100, None), (OrderType.MARKET, None, 100),
                                               (OrderType.STOP_LOSS, 100, 104)])
def test_a_price_field_the_order_type_does_not_use_cannot_shrink_the_order(rig, kind, limit, stop):
    rig.guard.start_day()                                               # 1000 held; 15 more at the true price is 1500+
    event = rig.guard.place_order(priced("b1", Side.BUY, kind, 15, limit, stop))
    assert refused(event, rig, "max_position_notional")


def test_a_listed_buy_counts_at_its_types_price_whatever_other_field_it_carries(rig):
    rig.guard.start_day()
    assert sized(rig.guard.place_order(priced("b1", Side.BUY, OrderType.MARKET, 14, limit=100)), rig)
    event = rig.guard.place_order(priced("b2", Side.BUY, OrderType.LIMIT, 1, limit=100))
    assert event.status is OrderStatus.REJECTED and "max_position_notional" in event.message     # 1000 + 1428 + 100


def test_a_listed_buy_of_unknown_type_counts_at_the_higher_of_its_prices(rig):
    rig.guard.start_day()
    rig.sim.extra_rows = [OpenOrder(client_order_id="h1", symbol="NVDA", side=Side.BUY, order_type=OrderType.OTHER,
                                    quantity=D(10), limit_price=D(100), stop_price=D(140),
                                    time_in_force=TimeInForce.DAY)]
    assert refused(buying(rig, "b1", 2, kind="market"), rig, "max_position_notional")           # 1000 + 1400 + 204


def test_a_missing_state_folder_is_not_a_fresh_start_and_is_not_made(rig):
    rig.guard.start_day()
    rig.guard.halt("stop")
    shutil.rmtree(rig.path.parent)
    guard = rig.make()
    assert guard.blocked is not None and guard.halted is not None and not rig.path.parent.exists()
    assert guard.place_order(rig.order("g1")).status is OrderStatus.REJECTED and rig.sim.sent == []


def test_a_first_breach_stamped_ahead_of_the_clock_does_not_hold_the_halt_off(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.clock.now += timedelta(hours=1)
    rig.guard.account_state()
    rig.clock.now -= timedelta(hours=1)                                  # the clock is corrected
    rig.guard.account_state()                                            # a first breach again
    assert rig.guard.halted is None
    rig.clock.now += 10 * SECOND
    rig.guard.account_state()
    assert rig.guard.halted.startswith("daily loss")


def test_clear_block_on_a_block_it_had_not_seen_yet_leaves_a_halt(rig):
    marker(rig).write_text("written by another program\n", encoding="utf-8")
    rig.guard.clear_block("checked")
    assert rig.guard.halted.startswith("blocked:") and rig.saved()["halted"] == rig.guard.halted
    assert not marker(rig).exists() and rig.guard.blocked is None


def test_a_cancel_goes_out_whatever_the_clock_does(rig):
    rig.guard.place_order(rig.order("g1"))
    rig.guard._clock = lambda: None
    assert rig.guard.cancel_order("g1").status is OrderStatus.CANCELLED
    assert rig.sim.calls["cancel_order"] == 1 and any("cancel is sent" in n for n in rig.guard.notes)


def test_a_refusal_the_open_list_disproves_is_dropped(rig):
    real = rig.sim.place_order

    def taken_then_refused(order):
        real(order)
        raise BrokerRequestError(429, "TOO_MANY_REQUESTS", "slow down")

    rig.sim.place_order = taken_then_refused
    order = rig.order("g1")
    assert rig.guard.place_order(order).status is OrderStatus.REJECTED and rig.listed() == []
    rig.sim.place_order = real
    assert rig.guard.order_status("g1").status is OrderStatus.REJECTED   # nothing has contradicted it yet
    rig.guard.open_orders()
    assert rig.listed() == ["g1"] and any("yet the broker lists it" in n for n in rig.guard.notes)
    assert rig.guard.order_status("g1").status is not OrderStatus.REJECTED
    again = rig.guard.place_order(order)
    assert again.status is not OrderStatus.REJECTED and again.client_order_id == "g1" and rig.sim.sent == ["g1"]
    assert rig.saved()["ids"]["g1"]["reject"] is None


# broken copies of the review's own that passed the tests
def test_the_two_seconds_run_to_the_start_of_the_second_set_not_to_its_end(rig):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.clock.now += 1 * SECOND                                          # too soon, however long the set then takes
    rig.sim.before_balance = lambda: setattr(rig.clock, "now", rig.clock.now + 5 * SECOND)
    rig.guard.account_state()
    assert rig.guard.halted is None


def test_the_brokers_buying_power_counts_when_it_is_less_than_the_cash(rig):
    rig.guard.start_day()
    real = rig.sim.balance
    rig.sim.balance = lambda: dataclasses.replace(real(), buying_power=D(100))
    assert refused(buying(rig, "b1", 2, kind="market"), rig, "buying power 100")


@pytest.mark.parametrize("bad", [D("NaN"), D("Infinity"), 100.0, None])
def test_a_buying_power_that_cannot_be_counted_is_a_failed_read(rig, bad):
    rig.guard.start_day()
    real = rig.sim.balance
    rig.sim.balance = lambda: dataclasses.replace(real(), buying_power=bad)
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "nothing sized")


def test_a_price_from_the_future_is_not_used(rig):
    rig.quote = lambda symbol: Quote(D(100), TUE + 30 * SECOND)
    rig.make()
    assert refused(rig.guard.place_order(rig.order("s1")), rig, "in the future")


def test_a_sell_stop_far_above_the_market_is_refused(rig):
    event = rig.guard.place_order(priced("s1", Side.SELL, OrderType.STOP_LOSS, 1, stop=110))
    assert refused(event, rig, "above market")


def test_a_stop_limits_limit_is_judged_against_its_stop_not_the_market(rig):
    event = rig.guard.place_order(priced("s1", Side.SELL, OrderType.STOP_LOSS_LIMIT, 1, limit=89, stop=90))
    assert sized(event, rig)                                             # 1% from the stop, 11% from the market


def test_a_repeated_call_never_answers_with_another_orders_status(rig):
    order = rig.order("g1")
    rig.guard.place_order(order)
    rig.sim.order_status = lambda cid: OrderEvent("other", OrderStatus.FILLED)
    event = rig.guard.place_order(order)
    assert event.client_order_id == "g1" and event.status is OrderStatus.PENDING


def test_sizings_status_reads_share_one_deadline(rig, monkeypatch):
    for cid in ("s1", "s2"):                                             # two listed sells the list does not show
        rig.guard.place_order(rig.order(cid))
        rig.sim.cancel_order(cid)
        rig.sim.order_status = lambda c: (_ for _ in ()).throw(TimeoutError())
    waits, real = [], rig.limiter.asking

    def asking(caller, within=None):
        if within is not None:
            waits.append(within)
        return real(caller, within=within)

    def slow(cid):
        rig.clock.now += 30 * SECOND
        raise TimeoutError()

    rig.sim.order_status = slow
    monkeypatch.setattr(rig.limiter, "asking", asking)
    rig.guard.place_order(rig.order("s3"))
    assert waits == [20.0, 0.0]


# ---------------- design choices of 2026-12-04: start_day and position rows ----------------
def test_start_day_leaves_a_finished_exit_for_reconcile_to_report(rig):
    exit_order = rig.order("flattenNVDA1", kind="market", qty=2)
    rig.guard._state.orders.sending(exit_order, rig.clock.now, exit_order=True)
    rig.guard._state.orders.send_ended("flattenNVDA1", rig.clock.now)
    ChaosSim.place_order(rig.sim, exit_order)
    rig.sim.on_bars(bars())                                              # the sale fills
    rig.guard.start_day()
    assert [cid for cid, _ in rig.guard.reconcile().ended_exits] == ["flattenNVDA1"]


def test_a_finished_order_the_list_still_shows_does_not_stop_start_day(rig):
    rig.hand("hand1")
    (row,) = rig.sim.open_orders_page(None)[0]
    rig.sim.cancel_order("hand1")
    rig.sim.extra_rows = [row]                                           # a lagging list
    assert rig.guard.start_day() == rig.guard.baseline[1]


def test_start_day_with_an_unreadable_open_list_takes_nothing(rig):
    rig.sim.fail["open_orders"] = TimeoutError()
    with pytest.raises(TimeoutError):
        rig.guard.start_day()
    assert rig.guard.baseline is None and rig.sim.calls["positions"] == 0


@pytest.mark.parametrize("quantities, may, may_not", [((10, 10), 10, 11), ((10, -3), 7, 8), ((20, 2), 20, 21)])
def test_a_sell_is_measured_against_one_row_and_never_more_than_the_sum(rig, quantities, may, may_not):
    rig.sim.positions = rows(*(D(q) for q in quantities))
    event = rig.guard.place_order(rig.order("s1", kind="market", qty=may_not))
    assert refused(event, rig, f"sellable {may}")
    assert sized(rig.guard.place_order(rig.order("s2", kind="market", qty=may)), rig)


def with_bad_row(rig, quantity=None, symbol="AAPL"):
    rig.sim.positions = lambda: (Position("NVDA", D(10), D(100)), Position(symbol, quantity, D(200)))


@pytest.mark.parametrize("bad", [None, D("NaN"), 3.0])
@pytest.mark.parametrize("kind", ["market", "limit"])
def test_an_unreadable_row_of_another_share_does_not_stop_a_sell_and_judges_nothing(rig, bad, kind):
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()                                            # a first breach is pending
    rig.clock.now += 11 * SECOND
    rig.prices["NVDA"] = D(100) if kind == "limit" else D(40)
    with_bad_row(rig, bad)
    rig.sim.calls.clear()
    assert sized(rig.guard.place_order(rig.order("s1", kind=kind)), rig)
    assert rig.sim.calls["balance"] == 0 and rig.guard.halted is None
    assert any("unusable position row for AAPL" in n for n in rig.guard.notes)


def test_an_unreadable_row_stops_its_own_share_every_buy_and_the_whole_account_reads(rig):
    rig.guard.start_day()
    with_bad_row(rig)
    sell = rig.guard.place_order(rig.order("s1", kind="market", symbol="AAPL"))
    assert refused(sell, rig, "nothing sized")
    assert refused(buying(rig, "b1", 1, kind="market"), rig, "nothing sized") and "b1" not in rig.guard._state.ids
    with pytest.raises(UnusableRead):
        rig.guard.account_state()
    with pytest.raises(UnusableRead):
        rig.guard.start_day(force=True, reason="again")
    rig.clock.now += 11 * SECOND
    assert not rig.guard.monitor().judged


@pytest.mark.parametrize("symbol", [None, "", 7])
def test_a_row_with_no_symbol_stops_every_sell(rig, symbol):
    with_bad_row(rig, D(1), symbol)
    assert refused(rig.guard.place_order(rig.order("s1", kind="market")), rig, "nothing sized")


def test_a_negative_row_stops_buys_and_not_sells_of_other_shares(rig):
    rig.sim.positions = lambda: (Position("NVDA", D(10), D(100)), Position("AAPL", D(-10), D(200)))
    rig.guard.start_day()
    event = buying(rig, "b1", 1, symbol="AAPL", kind="market")
    assert refused(event, rig, "negative") and "b1" not in rig.guard._state.ids
    assert refused(buying(rig, "b2", 1, kind="market"), rig, "negative")
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)


def test_a_baseline_whose_own_save_is_refused_is_not_taken_and_leaves_a_halt(rig, monkeypatch):
    real = state_module._checked_text

    def refuse_a_baseline(state, now):
        if state.baseline is not None:
            raise ValueError("injected: cannot be written out")
        return real(state, now)

    monkeypatch.setattr(state_module, "_checked_text", refuse_a_baseline)   # the reads' saves before it work
    with pytest.raises(StateRefused):
        rig.guard.start_day()
    assert rig.guard.baseline is None and rig.guard.blocked is not None and rig.guard.halted.startswith("blocked:")
    assert rig.sim.calls["positions"] == 1                                  # it got past the working-orders check


# ---------------- 4a: callers, the one cancel, half-read lists, monitor's spacing, a failing clock ----------------
@pytest.mark.parametrize("helper", ["_read_list", "_read_open", "_status", "_cancel"])
def test_no_helper_chooses_its_own_caller(helper):
    assert inspect.signature(getattr(NewGuard, helper)).parameters["caller"].default is inspect.Parameter.empty


def askers(rig):
    """(method, who asked) of every request that reaches the book."""
    seen, real = [], rig.sim._go

    def go(method):
        seen.append((method, rig.limiter._asked()[0]))
        real(method)

    rig.sim._go = go
    return seen


def test_each_helper_asks_as_the_caller_it_is_given(rig):
    rig.hand("h1")
    asked = askers(rig)
    with rig.guard._lock:
        rig.guard._read_open(Caller.EMERGENCY)
        rig.guard._status("h1", caller=Caller.EMERGENCY)
        rig.guard._cancel("h1", caller=Caller.EMERGENCY)
    assert asked == [(m, Caller.EMERGENCY) for m in ("open_orders", "order_status", "cancel_order")]


def test_a_sell_asks_as_a_sell_throughout_and_a_cancel_of_ones_own_as_anyone(rig):
    rig.hand("h1")
    rig.guard.open_orders()
    ChaosSim.cancel_order(rig.sim, "h1")                       # gone from the list: its status is read when sizing
    asked = askers(rig)
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)
    assert {who for _, who in asked} == {Caller.SELL} and "order_status" in [m for m, _ in asked]
    asked.clear()
    rig.guard.cancel_order("s1")
    assert asked == [("cancel_order", Caller.GENERAL)]


def test_a_cancel_that_fails_is_still_saved_as_asked(rig):
    rig.guard.place_order(rig.order("s1"))
    rig.clock.now += 5 * SECOND
    rig.sim.fail["cancel_order"] = BrokerRequestError(None, "TIMEOUT", "reply lost")
    with pytest.raises(BrokerRequestError):
        rig.guard.cancel_order("s1")
    assert datetime.fromisoformat(rig.saved()["orders"]["entries"][0]["cancel_asked"]) == rig.clock.now


def broken_clock():
    raise RuntimeError("clock")


@pytest.mark.parametrize("which", ["guard", "limiter"])
def test_a_clock_that_fails_in_any_way_stops_no_cancel_and_no_halt(rig, which):
    rig.guard.place_order(rig.order("s1"))
    if which == "guard":
        rig.guard._clock = broken_clock
    else:
        rig.limiter._wall = broken_clock                       # read for the request times a save holds
    assert rig.guard.cancel_order("s1").client_order_id == "s1"
    assert rig.guard.halt("x") == [] and rig.guard.halted == "x"
    assert rig.guard.monitor().halted == "x"
    assert rig.sim.calls["cancel_order"] == 1


@pytest.mark.parametrize("which", ["guard", "limiter"])
def test_a_clock_that_fails_is_a_value_error_to_whoever_saves(rig, which):
    if which == "guard":
        rig.guard._clock = broken_clock
    else:
        rig.limiter._wall = broken_clock
    with pytest.raises(ValueError, match="clock failed"):
        rig.guard._save()


def test_an_order_whose_save_meets_a_broken_clock_is_not_sent_and_not_listed(rig):
    rig.limiter._wall = broken_clock
    with pytest.raises(ValueError, match="clock failed"):
        rig.guard._send(rig.order("s1"))
    assert rig.sim.sent == [] and rig.listed() == [] and "s1" not in rig.guard._state.ids


def two_pages(rig):
    """The open list comes in two pages and the second fails: the first holds the first row only."""
    real = rig.sim.open_orders_page

    def pages(page):
        if page is None:
            return real(None)[0][:1], "2"
        raise BrokerRequestError(None, "TIMEOUT", "page 2")

    rig.sim.open_orders_page = pages


def test_a_list_that_fails_part_way_lists_what_it_gave_saves_it_and_still_fails(rig):
    rig.hand("h1")
    rig.hand("h2")
    two_pages(rig)
    with pytest.raises(BrokerRequestError, match="page 2"):
        rig.guard.open_orders()
    assert rig.listed() == ["h1"] and rig.saved_ids() == ["h1"]
    rows, why = rig.guard._read_list(Caller.GENERAL)
    assert [r.client_order_id for r in rows] == ["h1"] and isinstance(why, BrokerRequestError)


def test_a_list_that_fails_part_way_changes_nothing_listed_and_is_no_read(rig):
    rig.hand("h1", qty=8)
    rig.guard.open_orders()
    listed, mark = rig.guard.entries(), rig.guard._state.orders.mark()
    shown = rig.sim.open_orders_page(None)[0][0]

    def pages(page):
        if page is None:
            return [dataclasses.replace(shown, quantity=D(1))], "2"
        raise BrokerRequestError(None, "TIMEOUT", "page 2")

    rig.sim.open_orders_page = pages
    rig.clock.now += 5 * SECOND
    with pytest.raises(BrokerRequestError):
        rig.guard.open_orders()
    assert rig.guard.entries() == listed and rig.guard._state.orders.mark() == mark


def test_a_release_refused_for_a_working_status_keeps_that_the_order_was_seen_working(rig):
    rig.hand("h1")
    rig.guard.open_orders()
    rig.sim.open_orders_page = lambda page: ([], None)         # the list lags; the status still says working
    rig.clock.now += 5 * SECOND
    with pytest.raises(ReleaseRefused, match="it is working"):
        rig.guard.release("h1", "checked")
    assert rig.guard.entries()[0].last_working == rig.clock.now
    saved = rig.saved()["orders"]["entries"][0]["last_working"]
    assert datetime.fromisoformat(saved) == rig.clock.now


def test_an_order_seen_on_half_a_list_counts_against_the_next_sell(rig):
    rig.hand("h1", qty=8)
    rig.hand("h2", qty=1)
    real = rig.sim.open_orders_page
    two_pages(rig)
    assert refused(rig.guard.place_order(rig.order("s1", qty=1)), rig, "nothing sized")
    rig.sim.open_orders_page = lambda page: ([], None)         # a whole list that lags and shows neither
    assert refused(rig.guard.place_order(rig.order("s2", qty=5)), rig, "reserved by listed sells 8")
    rig.sim.open_orders_page = real


@pytest.mark.parametrize("operation", ["place", "reconcile", "release", "start_day"])
def test_nothing_is_judged_or_sized_from_half_a_list(rig, operation):
    rig.hand("h1")
    rig.hand("h2")
    two_pages(rig)
    if operation == "place":
        assert refused(rig.guard.place_order(rig.order("s1")), rig, "nothing sized")
    else:
        call = {"reconcile": rig.guard.reconcile, "release": lambda: rig.guard.release("h1", "checked"),
                "start_day": rig.guard.start_day}[operation]
        with pytest.raises(ReleaseRefused if operation == "release" else BrokerRequestError):
            call()
    assert rig.sim.calls["positions"] == rig.sim.calls["order_status"] == 0


def test_a_refused_id_that_half_a_list_shows_was_not_refused(rig):
    rig.hand("r1")
    rig.hand("h2")
    rig.guard._state.ids["r1"] = {"fp": None, "reject": "not sent (x)", "note": None}
    two_pages(rig)
    with pytest.raises(BrokerRequestError):
        rig.guard.open_orders()
    assert rig.guard._state.ids["r1"]["reject"] is None


def test_a_list_of_which_nothing_came_records_nothing(rig):
    before = rig.path.read_text(encoding="utf-8")
    rig.clock.now += 5 * SECOND
    rig.sim.fail["open_orders"] = BrokerRequestError(None, "TIMEOUT", "x")
    with pytest.raises(BrokerRequestError):
        rig.guard.open_orders()
    assert rig.path.read_text(encoding="utf-8") == before


def test_monitor_tries_at_most_every_ten_seconds_while_the_loss_cannot_be_judged(rig):
    rig.guard.start_day()
    del rig.prices["NVDA"]
    rig.sim.calls.clear()
    first = monitored(rig)
    assert not first.judged and "price" in first.problems[0]
    rig.clock.now += 9 * SECOND
    again = monitored(rig)
    assert not again.judged and "last try" in again.problems[0] and rig.sim.calls["positions"] == 1
    rig.clock.now += SECOND
    monitored(rig)
    assert rig.sim.calls["positions"] == 2
    rig.clock.now -= 3600 * SECOND                             # a clock that stepped back holds nothing up
    monitored(rig)
    assert rig.sim.calls["positions"] == 3


def test_a_try_that_failed_to_read_is_spaced_too_and_is_forgotten_once_a_set_is_judged(rig):
    rig.guard.start_day()
    rig.sim.fail["positions"] = BrokerRequestError(500, "DOWN", "x")
    monitored(rig)
    rig.sim.fail.clear()
    rig.sim.calls.clear()
    assert "last try" in monitored(rig).problems[0] and sum(rig.sim.calls.values()) == 0
    rig.guard.account_state()                                  # another reader judges
    assert monitored(rig).problems == ()


# ---------------- design choices of 2026-12-05: orders resting at the day's start, a share listed twice ----------
def nvda(*quantities):
    return tuple(Position("NVDA", D(q), D(100)) for q in quantities)


def reads_positions(rig, *reads):
    """Each positions read gives the next of ``reads``, the last one from then on."""
    left = list(reads)

    def positions():
        rig.sim._go("positions")
        return left.pop(0) if len(left) > 1 else left[0]

    rig.sim.positions = positions


def resting(rig, who):
    """Something working or unconfirmed when the day starts."""
    if who == "ours":
        rig.guard.place_order(rig.order("g1"))
    elif who == "hand":
        rig.hand("hand1")
    elif who == "no id":
        rig.sim.extra_rows = [OpenOrder(client_order_id=None, symbol="NVDA", side=Side.SELL, quantity=D(1),
                                        order_type=OrderType.LIMIT, limit_price=D(103), stop_price=None,
                                        time_in_force=TimeInForce.DAY)]
    else:
        rig.sim.fail["place_order"] = TimeoutError()
        with pytest.raises(TimeoutError):
            rig.guard.place_order(rig.order("g1"))
        del rig.sim.fail["place_order"]
        if who == "status unread":
            rig.sim.fail["order_status"] = TimeoutError()
    rig.sim.log.clear()


def account_reads(rig):
    return [m for m in rig.sim.log if m in ("positions", "balance")]


def untaken(rig, error, words):
    with pytest.raises(error, match=words):
        rig.guard.start_day()
    return rig.guard.baseline is None and not rig.saved()["baseline"]


@pytest.mark.parametrize("who", ["ours", "hand", "no id", "send never seen", "status unread"])
def test_with_anything_working_or_unconfirmed_the_positions_are_read_again_after_the_balance(rig, who):
    resting(rig, who)
    equity = rig.guard.start_day()
    assert account_reads(rig) == ["positions", "balance", "positions"]
    assert equity == rig.guard.baseline[1] == rig.sim.balance().cash + 10 * D(100)
    assert any("taken with orders working or unconfirmed" in n for n in rig.guard.notes)
    assert any("counted although unread" in n for n in rig.guard.notes) == (who == "status unread")


def test_with_nothing_resting_the_account_is_read_once(rig):
    rig.sim.log.clear()
    rig.guard.start_day()
    assert account_reads(rig) == ["positions", "balance"] and not rig.guard.notes


@pytest.mark.parametrize("after", [nvda(9), nvda(11), (), nvda(10) + (Position("AAPL", D(1), D(200)),)],
                         ids=["sold", "bought", "gone", "a new share"])
def test_shares_that_change_around_the_balance_give_no_baseline_and_it_is_said_loudly(rig, after):
    resting(rig, "hand")
    reads_positions(rig, nvda(10), after)
    assert untaken(rig, SharesMoved, "changed between")
    (note,) = [n for n in rig.guard.notes if "NO BASELINE" in n]
    assert "hand1" in note and "nothing is bought and the day's loss is not watched" in note


def test_a_refused_second_baseline_of_the_day_says_the_first_one_stays(rig):
    first = rig.guard.start_day()
    resting(rig, "hand")
    reads_positions(rig, nvda(10), nvda(9))
    with pytest.raises(SharesMoved):
        rig.guard.start_day(force=True, reason="again")
    assert rig.guard.baseline[1] == first
    assert "earlier baseline stays" in [n for n in rig.guard.notes if "NO BASELINE" in n][0]


def test_an_empty_row_or_another_order_of_the_rows_is_no_change(rig):
    resting(rig, "hand")
    one, two = Position("NVDA", D(10), D(100)), Position("AAPL", D(1), D(200))
    reads_positions(rig, (one, two), (two, Position("MSFT", D(0), D(1)), one))
    assert rig.guard.start_day() == rig.sim.balance().cash + 10 * D(100) + D(200)


def test_the_three_reads_are_started_only_if_all_three_fit(tmp_path):
    window = Window("account", frozenset({Call.POSITIONS, Call.BALANCE}), 2, 30.0)
    rig = Rig(tmp_path, limits=Limits((window,)))
    resting(rig, "hand")
    assert untaken(rig, RateLimited, "no room") and account_reads(rig) == []
    assert any("NO BASELINE" in n for n in rig.guard.notes)


def test_a_second_positions_read_that_fails_gives_no_baseline(rig):
    resting(rig, "hand")
    reads_positions(rig, nvda(10), (Position("NVDA", None, D(100)),))
    assert untaken(rig, UnusableRead, "unusable position row")


def breach_pending(rig):
    """A baseline, then one breaching set: a second one, at least 2 s later, would halt."""
    rig.guard.start_day()
    crash_price(rig)
    rig.guard.account_state()
    rig.clock.now += 3 * SECOND


def test_three_reads_that_agree_are_judged_like_any_set(rig):
    breach_pending(rig)
    resting(rig, "hand")
    with pytest.raises(RuntimeError, match="already reaches the daily limit"):
        rig.guard.start_day(force=True, reason="again")
    assert rig.guard.halted.startswith("daily loss")


def test_three_reads_that_disagree_judge_nothing(rig):
    breach_pending(rig)
    resting(rig, "hand")
    reads_positions(rig, nvda(10), nvda(9))
    with pytest.raises(SharesMoved):
        rig.guard.start_day(force=True, reason="again")
    assert rig.guard.halted is None and rig.guard._first_breach is not None


def test_a_send_that_never_arrived_asks_for_the_third_read_only_until_it_expires(rig):
    resting(rig, "send never seen")
    rig.guard.start_day()
    assert len(account_reads(rig)) == 3
    rig.clock.now = TUE + timedelta(days=1)
    rig.sim.log.clear()
    rig.guard.start_day()
    assert len(account_reads(rig)) == 2


@pytest.mark.parametrize("symbol", ["NVDA", "AAPL"])
def test_a_share_listed_twice_stops_every_buy_and_burns_no_id(rig, symbol):
    rig.guard.start_day()
    rig.sim.positions = lambda: nvda(5, 5)
    event = buying(rig, "b1", 1, symbol=symbol, kind="market")
    assert refused(event, rig, "NVDA listed twice") and "b1" not in rig.guard._state.ids


def test_the_public_reads_return_every_row_of_a_share_listed_twice(rig):
    rig.sim.positions = lambda: nvda(5, 5)
    assert rig.guard.positions() == nvda(5, 5) and rig.guard.account_state().positions == nvda(5, 5)


def test_a_share_listed_twice_judges_no_loss_and_the_monitor_says_why(rig):
    breach_pending(rig)
    rig.sim.positions = lambda: nvda(5, 5)
    rig.clock.now += 11 * SECOND
    report = rig.guard.monitor()
    assert not report.judged and report.problems == ("NVDA listed twice in positions: the loss could not be judged",)
    assert rig.guard.halted is None and rig.guard._first_breach is not None


def test_a_sell_beside_a_share_listed_twice_goes_reads_no_balance_and_says_so(rig):
    breach_pending(rig)
    rig.sim.positions = lambda: nvda(10, 10)
    rig.clock.now += 11 * SECOND
    rig.sim.calls.clear()
    assert sized(rig.guard.place_order(rig.order("s1", kind="market")), rig)
    assert rig.sim.calls["balance"] == 0 and rig.guard.halted is None
    assert any("NVDA listed twice" in n and "not judged" in n for n in rig.guard.notes)


@pytest.mark.parametrize("who", [None, "hand"])
def test_a_share_listed_twice_gives_no_baseline(rig, who):
    if who:
        resting(rig, who)
    reads_positions(rig, nvda(5, 5))
    assert untaken(rig, ValueError, "NVDA listed twice")
    assert any("NO BASELINE" in n for n in rig.guard.notes) == bool(who)


def test_a_share_told_once_and_then_twice_is_a_change(rig):
    resting(rig, "hand")
    reads_positions(rig, nvda(10), nvda(5, 5))
    assert untaken(rig, SharesMoved, "changed between")


# ---------------- 4b: cancelling the buys while halted ----------------
def cancels(rig):
    return [cid for cid, in rig.sim.cancelled]


def watch_cancels(rig):
    """Every cancel that reaches the book, in order."""
    rig.sim.cancelled, real = [], rig.sim.cancel_order

    def cancel(cid):
        rig.sim.cancelled.append((cid,))
        return real(cid)

    rig.sim.cancel_order = cancel
    return rig


def book_of_orders(rig):
    """Resting at the broker: a buy of the guard's, a hand buy, a sell of the guard's and a hand sell."""
    rig.guard.start_day()
    watch_cancels(rig)
    assert sized(buying(rig, "ours", 1), rig)
    rig.hand("hand-buy", side=Side.BUY)
    rig.guard.place_order(rig.order("our-sell"))
    rig.hand("hand-sell")
    rig.clock.now += 11 * SECOND
    rig.sim.calls.clear()


def working(rig):
    return sorted(rig.sim.working_ids())


def test_a_halt_asks_a_cancel_of_every_buy_shown_or_listed_and_of_no_sell(rig):
    book_of_orders(rig)
    replies = rig.guard.halt("stop")
    assert cancels(rig) == ["hand-buy", "ours"] and [r.client_order_id for r in replies] == ["hand-buy", "ours"]
    assert working(rig) == ["hand-sell", "our-sell"] and rig.guard.notes == []
    assert set(rig.sim.calls) == {"open_orders", "cancel_order"}


def test_a_halt_acts_again_though_already_halted(rig):
    book_of_orders(rig)
    rig.sim.fail["cancel_order"] = TimeoutError()
    assert rig.guard.halt("stop") == [] and len(rig.guard.notes) == 2
    assert all("failed (TimeoutError" in n for n in rig.guard.notes)
    del rig.sim.fail["cancel_order"]
    assert len(rig.guard.halt("again")) == 2 and rig.guard.halted == "stop"


def test_a_cancel_that_fails_stops_no_other(rig):
    book_of_orders(rig)
    real = rig.sim.cancel_order

    def first_fails(cid):
        if cid == "hand-buy":
            raise BrokerRequestError(None, "TIMEOUT", "x")
        return real(cid)

    rig.sim.cancel_order = first_fails
    assert [r.client_order_id for r in rig.guard.halt("stop")] == ["ours"]
    assert any("cancel of hand-buy failed" in n for n in rig.guard.notes)


def test_a_halt_whose_open_read_fails_still_cancels_the_listed_buys(rig):
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.sim.fail["open_orders"] = TimeoutError()
    rig.guard.halt("stop")
    assert cancels(rig) == ["hand-buy", "ours"]
    assert any("could not be read whole" in n for n in rig.guard.notes)


def test_a_halt_cancels_the_buys_on_the_pages_that_came(rig):
    rig.guard.start_day()
    watch_cancels(rig)
    rig.hand("hand-buy", side=Side.BUY)
    rig.hand("hand-buy2", side=Side.BUY)
    two_pages(rig)
    rig.guard.halt("stop")
    assert cancels(rig) == ["hand-buy"] and any("could not be read whole" in n for n in rig.guard.notes)


@pytest.mark.parametrize("which", ["guard", "limiter"])
def test_a_clock_that_fails_stops_no_cancel_of_a_buy_it_only_just_saw(rig, which):
    watch_cancels(rig)
    rig.hand("hand-buy", side=Side.BUY)
    if which == "guard":
        rig.guard._clock = broken_clock
    else:
        rig.limiter._wall = broken_clock
    rig.guard.halt("stop")
    assert cancels(rig) == ["hand-buy"]
    assert rig.guard.monitor().cancel_asked in ((), ("hand-buy",)) and rig.guard.halted == "stop"


def row(cid, side, qty=1, kind=OrderType.LIMIT):
    return OpenOrder(client_order_id=cid, symbol="NVDA", side=side, order_type=kind, quantity=D(qty),
                     limit_price=D(100), stop_price=None, time_in_force=TimeInForce.DAY)


def test_an_order_whose_side_cannot_be_told_is_named_and_not_cancelled(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("blind", None), row("two-faced", Side.BUY), row("later", Side.BUY)]
    rig.guard.open_orders()
    rig.sim.extra_rows = [row("blind", None), row("two-faced", Side.SELL), row("later", None)]
    rig.guard.halt("stop")
    assert cancels(rig) == ["later"]                    # once told as a buy and never otherwise: it is a buy
    named = [n for n in rig.guard.notes if "side cannot be told" in n]
    assert [n.split(":")[1].strip() for n in named] == ["blind", "two-faced"]


def test_a_row_that_says_buy_for_a_listed_sell_cancels_nothing_it_names_it(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("s", Side.SELL)]
    rig.guard.open_orders()
    rig.sim.fail["open_orders"] = TimeoutError()        # so that only the listed entry and a fresh row speak
    del rig.sim.fail["open_orders"]
    real = rig.sim.open_orders_page

    def part(page):
        if page is None:
            return [row("s", Side.BUY)], "2"
        raise BrokerRequestError(None, "TIMEOUT", "page 2")

    rig.sim.open_orders_page = part
    rig.guard.halt("stop")
    assert cancels(rig) == [] and any("s: its side cannot be told" in n for n in rig.guard.notes)
    rig.sim.open_orders_page = real


@pytest.mark.parametrize("cid", [None, "", "  "])
def test_a_buy_with_no_usable_id_is_named_to_be_cancelled_by_hand(rig, cid):
    watch_cancels(rig)
    rig.sim.extra_rows = [row(cid, Side.BUY)]
    rig.guard.halt("stop")
    assert cancels(rig) == [] and any("cancel it by hand" in n for n in rig.guard.notes)


def test_a_sell_with_no_usable_id_is_not_asked_to_be_cancelled(rig):
    rig.sim.extra_rows = [row(None, Side.SELL)]
    rig.guard.halt("stop")
    assert not rig.guard.notes


def test_an_exit_is_never_cancelled_whatever_a_read_calls_it(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("flattenNVDA20261201", Side.BUY)]
    rig.guard.halt("stop")
    assert cancels(rig) == []


def test_an_unconfirmed_buy_is_cancelled_by_its_id_and_asked_again_every_ten_seconds(rig):
    rig.guard.start_day()
    watch_cancels(rig)
    rig.sim.fail["place_order"] = TimeoutError()
    with pytest.raises(TimeoutError):
        buying(rig, "lost", 1)
    del rig.sim.fail["place_order"]
    rig.guard.halt("stop")
    assert cancels(rig) == ["lost"]
    rig.clock.now += 9 * SECOND
    assert rig.guard.monitor().cancel_asked == ()
    rig.clock.now += 11 * SECOND
    report = rig.guard.monitor()
    assert report.cancel_asked == ("lost",) and report.still_listed == ("lost",)


def test_a_halted_monitor_looks_at_most_every_ten_seconds_and_repeats_what_it_could_not_do(rig):
    book_of_orders(rig)
    rig.guard.halt("stop")
    rig.sim.fail["open_orders"] = TimeoutError()
    rig.clock.now += 11 * SECOND
    first = rig.guard.monitor()
    assert first.halted == "stop" and not first.judged and "could not be read whole" in first.problems[0]
    asked = sum(rig.sim.calls.values())
    rig.clock.now += 9 * SECOND
    again = rig.guard.monitor()
    assert again.problems == first.problems and sum(rig.sim.calls.values()) == asked
    del rig.sim.fail["open_orders"]
    rig.clock.now += 1 * SECOND
    assert rig.guard.monitor().problems == () and sum(rig.sim.calls.values()) > asked


def test_a_halted_monitor_does_not_ask_again_a_cancel_asked_just_before(rig):
    watch_cancels(rig)
    rig.hand("hand-buy", side=Side.BUY)
    rig.sim.fail["cancel_order"] = TimeoutError()
    rig.guard.halt("stop")
    rig.clock.now += 9 * SECOND
    assert rig.guard.monitor().cancel_asked == ()              # its first look, and the halt asked 9 s ago
    rig.clock.now += 11 * SECOND
    assert rig.guard.monitor().cancel_asked == ("hand-buy",)


def test_a_halted_monitor_reads_the_status_of_a_buy_the_list_drops_and_no_sells(rig):
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.guard._state.halted = "stop"                           # halted with nothing cancelled yet
    rig.sim.open_orders_page = lambda page: ([], None)
    asked = []
    real = rig.sim.order_status
    rig.sim.order_status = lambda cid: asked.append(cid) or real(cid)
    report = rig.guard.monitor()
    assert sorted(asked) == ["hand-buy", "ours"] and report.cancel_asked == ("hand-buy", "ours")
    assert report.still_listed == () and sorted(rig.listed()) == ["hand-sell", "our-sell"]
    assert rig.saved_ids() == rig.listed()


def test_a_halted_monitor_whose_status_reads_fail_says_so_and_raises_nothing(rig):
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.guard._state.halted = "stop"
    rig.sim.open_orders_page = lambda page: ([], None)
    rig.sim.fail["order_status"] = TimeoutError()
    report = rig.guard.monitor()
    assert report.still_listed == ("hand-buy", "ours") and any("status of ours" in p for p in report.problems)


def test_after_a_reset_the_next_halt_is_looked_at_at_once(rig):
    rig.guard.halt("stop")
    rig.guard.monitor()
    rig.guard.reset_halt()
    rig.guard._state.halted = "again"
    rig.sim.calls.clear()
    rig.guard.monitor()
    assert rig.sim.calls["open_orders"] == 1


def test_reconcile_while_halted_cancels_the_buys_after_its_statuses_and_says_which(rig):
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.guard._state.halted = "stop"
    report = rig.guard.reconcile()
    assert report.cancel_asked == ("hand-buy", "ours") and cancels(rig) == ["hand-buy", "ours"]
    assert report.problems == () and rig.sim.calls["open_orders"] == 2        # the one it read serves


def test_reconcile_that_is_not_halted_cancels_nothing(rig):
    book_of_orders(rig)
    assert rig.guard.reconcile().cancel_asked == () and cancels(rig) == []


def test_reconcile_whose_list_fails_still_cancels_while_halted_and_raises(rig):
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.guard._state.halted = "stop"
    rig.sim.fail["open_orders"] = TimeoutError()
    with pytest.raises(TimeoutError):
        rig.guard.reconcile()
    assert cancels(rig) == ["hand-buy", "ours"] and any(n.startswith("reconcile:") for n in rig.guard.notes)


def halt_by_loss(rig):
    """Two breaching sets apart: the second sets the halt."""
    rig.guard.account_state()
    rig.clock.now += 3 * SECOND


def test_a_loss_halt_met_by_monitor_cancels_the_buys_at_the_end_of_that_look(rig):
    book_of_orders(rig)
    crash_price(rig)
    halt_by_loss(rig)
    rig.clock.now += 11 * SECOND
    report = rig.guard.monitor()
    assert report.verdict == "breach" and report.halted.startswith("daily loss")
    assert report.cancel_asked == ("hand-buy", "ours") and working(rig) == ["hand-sell", "our-sell"]


@pytest.mark.parametrize("ends", ["sent", "unanswered"])
def test_a_loss_halt_met_by_an_order_cancels_the_buys_at_its_end_whatever_it_does(rig, ends):
    book_of_orders(rig)
    crash_price(rig)
    halt_by_loss(rig)
    rig.clock.now += 11 * SECOND
    if ends == "unanswered":
        rig.sim.lose_reply.add("place_order")
        with pytest.raises(BrokerRequestError, match="reply lost"):
            rig.guard.place_order(rig.order("s9", kind="market"))
    else:
        assert rig.guard.place_order(rig.order("s9", kind="market")).status is not OrderStatus.REJECTED
    assert rig.guard.halted.startswith("daily loss") and cancels(rig) == ["hand-buy", "ours"]
    assert rig.sim.log.index("place_order") < rig.sim.log.index("cancel_order")


def test_a_halt_that_was_there_before_the_order_cancels_nothing_at_its_end(rig):
    book_of_orders(rig)
    rig.guard._state.halted = "stop"
    assert rig.guard.place_order(rig.order("s9", kind="market")).status is not OrderStatus.REJECTED
    assert cancels(rig) == []


def test_a_cancel_round_that_breaks_never_replaces_what_the_order_returns(rig, monkeypatch):
    def broken(*args, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(rig.guard, "_cancel_buys", broken)
    marker(rig).write_text("someone else\n", encoding="utf-8")
    event = rig.guard.place_order(rig.order("g1"))
    assert event.status is OrderStatus.REJECTED and any("boom" in n for n in rig.guard.notes)


def test_a_refused_save_inside_an_order_blocks_halts_and_cancels_the_buys(rig, monkeypatch):
    book_of_orders(rig)
    refuse_saves(monkeypatch)
    try:
        rig.guard.place_order(rig.order("s9", kind="market"))
    except OSError:
        pass
    assert rig.guard.blocked and rig.guard.halted and cancels(rig) == ["hand-buy", "ours"]


def test_the_cancels_are_asked_as_an_ordinary_caller(rig):
    book_of_orders(rig)
    asked = askers(rig)
    rig.guard.halt("stop")
    assert {who for _, who in asked} == {Caller.GENERAL}


def test_a_disputed_order_is_not_cancelled_whatever_the_next_row_says(rig):
    watch_cancels(rig)
    for side in (Side.BUY, Side.SELL):
        rig.sim.extra_rows = [row("d", side)]
        rig.guard.open_orders()
    rig.sim.extra_rows = [row("d", Side.BUY)]
    rig.guard.halt("stop")
    assert cancels(rig) == [] and any("d: its side cannot be told" in n for n in rig.guard.notes)


def test_a_loss_halt_met_by_a_public_read_is_saved_at_once_and_cancels_the_buys_at_its_end(rig):
    book_of_orders(rig)
    crash_price(rig)
    halt_by_loss(rig)
    rig.guard.account_state()
    assert rig.saved()["halted"].startswith("daily loss") and cancels(rig) == ["hand-buy", "ours"]
    assert rig.guard.monitor().cancel_asked == ()                  # asked less than 10 s ago: left alone


OPERATIONS = {                                    # every public operation that can meet a halt (4c review, finding 3)
    "open_orders": lambda g: g.open_orders(),
    "order_status": lambda g: g.order_status("ours"),
    "cancel_order": lambda g: g.cancel_order("nothing-of-ours"),
    "release": lambda g: g.release("nothing-of-ours", "checked at the broker"),
    "start_day": lambda g: g.start_day(force=True, reason="test"),
    "clear_block": lambda g: g.clear_block("checked"),
    "reset_halt": lambda g: g.reset_halt(),
}


def attempt(operation, guard):
    try:
        operation(guard)
    except Exception:  # noqa: BLE001  (what it raises is not the question here)
        pass


@pytest.mark.parametrize("name", ["open_orders", "order_status", "cancel_order", "release", "start_day"])
def test_a_save_refused_inside_any_public_operation_blocks_and_cancels_the_resting_buys(rig, monkeypatch, name):
    book_of_orders(rig)
    refuse_saves(monkeypatch)
    attempt(OPERATIONS[name], rig.guard)
    assert rig.guard.blocked and rig.guard.halted
    assert set(cancels(rig)) - {"nothing-of-ours"} == {"hand-buy", "ours"}


@pytest.mark.parametrize("name", ["start_day", "clear_block", "reset_halt"])
def test_a_marker_found_on_disk_by_a_public_operation_halts_and_cancels_the_resting_buys(rig, name):
    book_of_orders(rig)
    marker(rig).write_text("someone else\n", encoding="utf-8")
    attempt(OPERATIONS[name], rig.guard)
    assert rig.guard.halted and set(cancels(rig)) == {"hand-buy", "ours"}


@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_a_public_operation_met_by_a_halt_that_was_there_before_it_asks_no_cancel_of_its_own(rig, name):
    book_of_orders(rig)
    rig.guard.halt("stop")
    rig.sim.cancelled.clear()
    if name == "reset_halt":
        return                                    # it lifts the halt: nothing is met
    attempt(OPERATIONS[name], rig.guard)
    assert set(cancels(rig)) - {"nothing-of-ours"} == set()


def test_the_cancels_after_a_halt_never_replace_what_the_operation_returns_or_raises(rig, monkeypatch):
    book_of_orders(rig)
    crash_price(rig)
    halt_by_loss(rig)
    monkeypatch.setattr(rig.guard, "_cancel_buys", lambda *a, **k: 1 / 0)
    assert rig.guard.account_state().positions and any("could not be cancelled" in n for n in rig.guard.notes)
    marker(rig).write_text("someone else\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        rig.guard.start_day(force=True, reason="test")


def test_a_halted_monitor_with_a_broken_clock_looks_and_asks_anyway(rig):
    watch_cancels(rig)
    rig.hand("hand-buy", side=Side.BUY)
    rig.sim.fail["cancel_order"] = TimeoutError()
    rig.guard.halt("stop")
    del rig.sim.fail["cancel_order"]
    rig.guard._clock = broken_clock
    assert rig.guard.monitor().cancel_asked == ("hand-buy",) and len(cancels(rig)) == 2


# ---------------- 4c: kill ----------------
def by_id(report):
    return {o.client_order_id: o for o in report.orders if o.client_order_id}


def outcomes(report):
    return {cid: o.outcome for cid, o in by_id(report).items()}


def four(rig):
    """The orders of ``book_of_orders``: a buy and a sell of the guard's, a hand buy and a hand sell, all resting."""
    book_of_orders(rig)
    rig.guard.open_orders()
    rig.sim.calls.clear()


def test_kill_cancels_every_order_buys_first_and_says_what_became_of_each(rig):
    four(rig)
    report = rig.guard.kill()
    assert cancels(rig) == ["hand-buy", "ours", "hand-sell", "our-sell"] and working(rig) == []
    assert outcomes(report) == dict.fromkeys(cancels(rig), "cancelled")
    assert [o.client_order_id for o in report.reenter] == ["hand-sell", "our-sell"]
    assert report.halted == "kill switch" == rig.guard.halted and rig.saved()["halted"] == "kill switch"
    assert report.whole_list and report.saved and report.blocked is None and report.problems == ()
    assert report.next_step is None and rig.listed() == [] and rig.saved_ids() == []
    assert set(rig.sim.calls) == {"open_orders", "cancel_order", "order_status"}


def test_kill_reports_each_order_as_it_was_last_seen(rig):
    four(rig)
    order = by_id(rig.guard.kill())["our-sell"]
    assert (order.symbol, order.side, order.order_type) == ("NVDA", Side.SELL, OrderType.LIMIT)
    assert order.quantity == D(1) and order.limit_price == D("103.00") and order.stop_price is None
    assert order.cancelled_at_most == D(1) and order.filled == D(0) and order.problem is None


def test_kill_cancels_a_hand_order_good_till_cancelled(rig):
    watch_cancels(rig)
    rig.hand("handgtc1", kind="stop")
    assert outcomes(rig.guard.kill()) == {"handgtc1": "cancelled"}


def test_kill_asks_every_cancel_before_it_reads_a_status_and_reads_the_sells_first(rig):
    four(rig)
    asked, real = [], rig.sim.order_status
    rig.sim.order_status = lambda cid: asked.append(cid) or real(cid)
    rig.sim.log.clear()
    rig.guard.kill()
    assert rig.sim.log == ["open_orders"] + ["cancel_order"] * 4 + ["order_status"] * 4
    assert asked == ["hand-sell", "our-sell", "hand-buy", "ours"]


def test_the_halt_of_kill_is_on_disk_before_it_asks_the_broker_anything(rig):
    four(rig)
    seen, real = [], rig.sim._go

    def go(method):
        seen.append(rig.saved()["halted"])
        real(method)

    rig.sim._go = go
    rig.guard.kill("stop it all")
    assert set(seen) == {"stop it all"}


def test_every_request_of_kill_is_an_emergency_one(rig):
    four(rig)
    asked = askers(rig)
    rig.guard.kill()
    assert {who for _, who in asked} == {Caller.EMERGENCY} and len(asked) == 9


def test_a_halt_already_there_keeps_its_reason_and_an_unusable_reason_still_halts(rig):
    rig.guard.halt("first")
    assert rig.guard.kill("second").halted == "first"
    rig.guard.reset_halt()
    assert rig.guard.kill("  ").halted == "kill switch"


def test_kill_with_nothing_anywhere_halts_and_has_nothing_left_to_do(rig):
    report = rig.guard.kill()
    assert report.orders == () and report.whole_list and report.next_step is None and rig.guard.halted


def test_a_cancel_that_fails_stops_no_other_and_is_said(rig):
    four(rig)
    real = rig.sim.cancel_order

    def one_fails(cid):
        if cid == "hand-buy":
            raise BrokerRequestError(None, "TIMEOUT", "x")
        return real(cid)

    rig.sim.cancel_order = one_fails
    report = rig.guard.kill()
    assert working(rig) == ["hand-buy"] and outcomes(report)["hand-buy"] == "working"
    assert "cancel failed" in by_id(report)["hand-buy"].problem and by_id(report)["hand-buy"].cancelled_at_most is None
    assert report.next_step.startswith("check Webull")


def test_a_status_that_cannot_be_read_leaves_the_order_unconfirmed_and_listed(rig):
    four(rig)
    rig.sim.fail["order_status"] = TimeoutError()
    report = rig.guard.kill()
    assert set(outcomes(report).values()) == {"unconfirmed"} and report.reenter == ()
    assert all("status of" in o.problem for o in report.orders) and report.next_step
    assert len(rig.listed()) == 4


def answering(rig, status, filled=None):
    rig.sim.order_status = lambda cid: OrderEvent(cid, status, filled_quantity=filled)


@pytest.mark.parametrize(("status", "outcome"), [
    (OrderStatus.FILLED, "filled"), (OrderStatus.REJECTED, "rejected"), (OrderStatus.CANCELLED, "cancelled"),
    (OrderStatus.PENDING, "working"), (OrderStatus.ACCEPTED, "working"), (OrderStatus.PARTIALLY_FILLED, "working")])
def test_what_became_of_an_order_is_what_the_status_read_said(rig, status, outcome):
    four(rig)
    answering(rig, status)
    report = rig.guard.kill()
    assert set(outcomes(report).values()) == {outcome}
    assert (report.next_step is None) == (outcome != "working")
    assert len(rig.listed()) == (4 if outcome == "working" else 0)
    assert [o.client_order_id for o in report.reenter] == (["hand-sell", "our-sell"] if outcome == "cancelled" else [])


def test_only_a_sell_whose_status_said_cancelled_is_offered_for_re_entry(rig):
    four(rig)
    rig.sim.order_status = lambda cid: OrderEvent(
        cid, OrderStatus.CANCELLED if cid == "our-sell" else OrderStatus.ACCEPTED)
    report = rig.guard.kill()
    assert outcomes(report)["hand-sell"] == "working" and [o.client_order_id for o in report.reenter] == ["our-sell"]


def test_a_reply_about_another_order_is_no_answer(rig):
    four(rig)
    rig.sim.order_status = lambda cid: OrderEvent("someone-else", OrderStatus.CANCELLED)
    assert set(outcomes(rig.guard.kill()).values()) == {"unconfirmed"}


def test_of_a_cancelled_order_it_says_at_most_how_much_was_cancelled(rig):
    rig.guard.start_day()
    watch_cancels(rig)
    rig.guard.place_order(rig.order("ours", qty=4))
    rig.hand("hand-sell", qty=3)
    answering(rig, OrderStatus.CANCELLED, filled=D(1))
    report = rig.guard.kill()
    assert by_id(report)["ours"].cancelled_at_most == D(3)            # sent 4, 1 filled
    assert by_id(report)["hand-sell"].cancelled_at_most == D(3)       # what was working: no total is known
    assert by_id(report)["ours"].filled == D(1)


@pytest.mark.parametrize(("sent", "working_", "filled", "at_most"), [
    (4, 4, None, 4), (4, 4, 1, 3), (4, 2, 1, 2), (4, 2, None, 2), (4, 9, 1, 9), (4, None, 1, 3), (4, 4, 6, 0),
    (None, 3, 1, 3), (None, None, 1, None)])
def test_the_cancelled_quantity(sent, working_, filled, at_most):
    entry = None if sent is None else type("E", (), {"sent_quantity": D(sent)})()
    got = new_guard_module._cancelled_at_most(entry, {"quantity": None if working_ is None else D(working_)},
                                              None if filled is None else D(filled))
    assert got == (None if at_most is None else D(at_most))


def test_an_order_the_broker_knows_nothing_of_is_unconfirmed_then_expired_after_a_session(rig):
    rig.guard.start_day()
    watch_cancels(rig)
    rig.sim.fail["place_order"] = TimeoutError()
    with pytest.raises(TimeoutError):
        buying(rig, "lost", 1)
    del rig.sim.fail["place_order"]
    first = rig.guard.kill()
    assert outcomes(first) == {"lost": "unconfirmed"} and cancels(rig) == ["lost"] and rig.listed() == ["lost"]
    assert "no such order" in by_id(first)["lost"].problem
    rig.clock.now += timedelta(days=1)
    assert outcomes(rig.guard.kill()) == {"lost": "expired"} and rig.listed() == []


def test_a_list_that_fails_part_way_still_has_its_rows_cancelled_and_is_said(rig):
    watch_cancels(rig)
    rig.hand("hand-buy", side=Side.BUY)
    rig.hand("hand-buy2", side=Side.BUY)
    two_pages(rig)
    report = rig.guard.kill()
    assert cancels(rig) == ["hand-buy"] and outcomes(report) == {"hand-buy": "cancelled"}
    assert not report.whole_list and "could not be read whole" in report.problems[0] and report.next_step


def test_a_list_that_cannot_be_read_at_all_still_has_the_listed_orders_cancelled(rig):
    four(rig)
    rig.sim.fail["open_orders"] = TimeoutError()
    report = rig.guard.kill()
    assert len(cancels(rig)) == 4 and not report.whole_list and len(report.orders) == 4 and report.next_step


@pytest.mark.parametrize("cid", [None, "", "  "])
def test_an_order_with_no_usable_id_is_named_to_be_cancelled_by_hand(rig, cid):
    watch_cancels(rig)
    rig.sim.extra_rows = [row(cid, Side.SELL, qty=3)]
    report = rig.guard.kill()
    assert cancels(rig) == [] and [o.outcome for o in report.orders] == ["by hand"]
    assert (report.orders[0].side, report.orders[0].quantity, report.orders[0].client_order_id) == (Side.SELL, D(3), "")
    assert report.next_step


def test_a_second_row_under_one_id_is_named_too(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("twin", Side.SELL), row("twin", Side.SELL, qty=2)]
    report = rig.guard.kill()
    assert cancels(rig) == ["twin"] and [o.outcome for o in report.orders][1:] == ["by hand"]


@pytest.mark.parametrize("first", [Side.BUY, Side.SELL])
def test_an_id_on_two_rows_is_described_by_the_first_row_and_its_side_is_not_told(rig, first):
    watch_cancels(rig)
    rig.hand("dup", side=first, qty=2)
    rig.sim.extra_rows = [row("dup", Side.SELL if first is Side.BUY else Side.BUY, qty=5)]
    answering(rig, OrderStatus.CANCELLED)
    report = rig.guard.kill()
    named = by_id(report)["dup"]
    assert cancels(rig) == ["dup"] and (named.side, named.quantity, named.outcome) == (None, D(2), "cancelled")
    assert [o.outcome for o in report.orders] == ["cancelled", "by hand"] and report.reenter == ()
    assert report.next_step


def test_a_row_with_no_id_on_a_part_of_the_list_is_named_once(rig):
    rig.sim.extra_rows = [row(None, Side.SELL)]
    rig.guard.open_orders()                                       # listed from a whole read
    real = rig.sim.open_orders_page

    def part(page):
        if page is None:
            return [row(None, Side.SELL), row(None, Side.BUY)], "2"
        raise BrokerRequestError(None, "TIMEOUT", "page 2")

    rig.sim.open_orders_page = part
    report = rig.guard.kill()
    assert [(o.outcome, o.side) for o in report.orders] == [("by hand", Side.SELL), ("by hand", Side.BUY)]
    rig.sim.open_orders_page = real


def test_an_order_of_unreadable_side_is_cancelled_and_not_offered_for_re_entry(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("blind", None)]
    report = rig.guard.kill()
    assert cancels(rig) == ["blind"] and by_id(report)["blind"].side is None and report.reenter == ()


def test_an_order_finished_today_that_the_list_shows_again_is_still_asked_a_cancel(rig):
    watch_cancels(rig)
    rig.hand("hand-sell")
    rig.guard.kill()                                          # confirmed cancelled: it left as final
    assert rig.listed() == []
    rig.sim.extra_rows = [row("hand-sell", Side.SELL)]        # a list that lags, or knows better than the status did
    report = rig.guard.kill()
    assert rig.listed() == [] and cancels(rig) == ["hand-sell", "hand-sell"]
    assert [o.client_order_id for o in report.orders] == ["hand-sell"]


def test_an_order_whose_side_two_reads_disagree_on_is_not_offered_for_re_entry(rig):
    watch_cancels(rig)
    rig.sim.extra_rows = [row("flip", Side.SELL)]
    rig.guard.open_orders()
    rig.sim.extra_rows = [row("flip", Side.BUY)]
    answering(rig, OrderStatus.CANCELLED)
    report = rig.guard.kill()
    assert cancels(rig) == ["flip"] and by_id(report)["flip"].side is None and report.reenter == ()


def test_kill_cancels_an_exit(rig):
    watch_cancels(rig)
    rig.hand("flattenNVDA20261124")
    assert outcomes(rig.guard.kill()) == {"flattenNVDA20261124": "cancelled"}
    assert rig.guard.reconcile().ended_exits[0][0] == "flattenNVDA20261124"          # still reported by reconcile


@pytest.mark.parametrize("fails", ["disk", "refused"])
def test_a_save_that_fails_stops_nothing_of_kill(rig, monkeypatch, fails):
    four(rig)
    (fail_saves if fails == "disk" else refuse_saves)(monkeypatch)
    report = rig.guard.kill()
    assert working(rig) == [] and not report.saved and "could not be saved" in report.problems[-1]
    assert (report.blocked is None) == (fails == "disk") and report.halted


def test_kill_runs_while_blocked_and_says_so(rig):
    four(rig)
    marker(rig).write_text("written by someone else\n", encoding="utf-8")
    report = rig.guard.kill()
    assert working(rig) == [] and report.blocked == "written by someone else"


def test_kill_runs_with_a_state_that_cannot_be_read(tmp_path):
    rig = Rig(tmp_path)
    rig.path.write_text("{ not a state", encoding="utf-8")
    rig.make()
    watch_cancels(rig)
    rig.hand("hand-sell")
    report = rig.guard.kill()
    assert outcomes(report) == {"hand-sell": "cancelled"} and not report.saved and report.blocked
    assert rig.path.read_text(encoding="utf-8") == "{ not a state"


@pytest.mark.parametrize("which", ["guard", "limiter"])
def test_a_clock_that_fails_stops_no_cancel_of_kill(rig, which):
    four(rig)
    if which == "guard":
        rig.guard._clock = broken_clock
    else:
        rig.limiter._wall = broken_clock
    report = rig.guard.kill()
    assert len(cancels(rig)) == 4 and working(rig) == [] and set(outcomes(report).values()) == {"cancelled"}


def test_the_status_reads_of_kill_share_one_deadline(rig):
    four(rig)
    rig.make(status_seconds=0)
    seen, real = [], rig.limiter.asking

    def asking(caller, within=None):
        seen.append(within)
        return real(caller, within)

    rig.limiter.asking = asking
    rig.guard.kill()
    assert seen[0] is None and seen[1:5] == [None] * 4 and seen[5:] == [0.0] * 4    # not round the cancels


def slow_requests(rig, seconds):
    """Every request takes ``seconds``; returns (method, when it was asked) of each."""
    seen, real = [], rig.sim._go

    def go(method):
        seen.append((method, rig.clock.monotonic()))
        rig.clock.sleep(seconds)
        real(method)

    rig.sim._go = go
    return seen


def test_under_the_strictest_limits_every_cancel_is_out_long_before_the_statuses_are_in(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    for n in range(20):
        rig.hand(f"hand{n:02}")
    seen = slow_requests(rig, 0.25)
    started = rig.clock.monotonic()
    report = rig.guard.kill()
    last_cancel = max(at for method, at in seen if method == "cancel_order") - started
    assert sum(method == "cancel_order" for method, _ in seen) == 20 and last_cancel < 8
    assert rig.clock.monotonic() - started < 30                     # the statuses stop at their 20 s deadline
    assert any(o.outcome == "unconfirmed" for o in report.orders) and working(rig) == []


# ---------------- 4c: the stop flag ----------------
def flag(rig):
    rig.guard._stoppers += 1


def test_while_kill_runs_no_buy_is_sized_and_its_id_stays_free(rig):
    rig.guard.start_day()
    flag(rig)
    rig.sim.calls.clear()
    assert refused(buying(rig, "b1", 1), rig, "kill is running") and sum(rig.sim.calls.values()) == 0
    rig.guard._stoppers = 0
    assert sized(buying(rig, "b1", 1), rig)


def test_while_kill_runs_a_sell_still_goes_and_reads_no_status(rig):
    rig.guard.start_day()
    rig.guard.place_order(rig.order("s1"))
    rig.sim.open_orders_page = lambda page: ([], None)
    flag(rig)
    rig.sim.calls.clear()
    assert rig.guard.place_order(rig.order("s2")).status is not OrderStatus.REJECTED
    assert rig.sim.calls["order_status"] == 0 and any("kill is running" in n for n in rig.guard.notes)


def test_while_kill_runs_monitor_returns_at_once(rig):
    rig.guard.start_day()
    flag(rig)
    rig.sim.calls.clear()
    report = rig.guard.monitor()
    assert report.problems == ("kill is running",) and not report.judged and sum(rig.sim.calls.values()) == 0


def test_while_kill_runs_reconcile_reads_no_status(rig):
    rig.guard.place_order(rig.order("s1"))
    flag(rig)
    rig.sim.calls.clear()
    report = rig.guard.reconcile()
    assert rig.sim.calls["order_status"] == 0 and "kill is running" in report.problems[0]


@pytest.mark.parametrize("when", ["before", "at the status read"])
def test_while_kill_runs_nothing_is_released_not_even_with_the_override(rig, when):
    rig.sim.fail["place_order"] = TimeoutError()
    with pytest.raises(TimeoutError):
        rig.guard.place_order(rig.order("s1"))
    del rig.sim.fail["place_order"]
    if when == "before":
        flag(rig)
    else:
        real = rig.sim._go
        rig.sim._go = lambda method: (flag(rig) if method == "open_orders" else None, real(method))
    rig.sim.calls.clear()
    with pytest.raises(ReleaseRefused, match="kill is running"):
        rig.guard.release("s1", "checked", True)
    assert rig.listed() == ["s1"] and rig.sim.calls["order_status"] == 0
    assert rig.sim.calls["open_orders"] == (0 if when == "before" else 1)


@pytest.mark.parametrize("at", ["a read", "the save"])
def test_a_buy_that_kill_overtakes_is_not_sent_and_leaves_nothing(rig, at):
    rig.guard.start_day()
    if at == "a read":
        rig.sim.before_balance = lambda: flag(rig)
    else:
        real = rig.guard._save

        def save():
            if "b1" in rig.guard._state.ids:
                flag(rig)
            real()

        rig.guard._save = save
    assert refused(buying(rig, "b1", 1), rig, "kill is running")
    assert rig.listed() == [] and "b1" not in rig.guard._state.ids and rig.saved_ids() == []


def test_a_status_read_pending_before_the_account_stops_the_buy_there(rig):
    rig.guard.start_day()
    sized(buying(rig, "b1", 1), rig)
    rig.sim.open_orders_page = lambda page: ([], None)
    real = rig.sim.order_status
    rig.sim.order_status = lambda cid: (flag(rig), real(cid))[1]
    rig.sim.calls.clear()
    event = buying(rig, "b2", 1)
    assert event.status is OrderStatus.REJECTED and "kill is running" in event.message
    assert rig.sim.calls["positions"] == 0


def test_a_kill_called_from_inside_an_order_stops_that_buy(rig):
    rig.guard.start_day()
    done = []

    def quote(symbol):
        if not done:
            done.append(rig.guard.kill())
        return rig.quote(symbol)

    rig.guard._price_fn = quote
    event = buying(rig, "b1", 1)
    assert done and event.status is OrderStatus.REJECTED and rig.sim.sent == [] and rig.listed() == []


def test_the_flag_is_lowered_however_kill_ends(rig):
    rig.guard.kill()
    assert not rig.guard._interrupted()
    rig.hand("hand-sell")
    rig.sim.fail["cancel_order"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        rig.guard.kill()
    assert not rig.guard._interrupted()


def until(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "the other thread did not get there"
        time.sleep(0.005)


def in_thread(work):
    out = []
    thread = threading.Thread(target=lambda: out.append(work()), daemon=True)
    thread.start()
    return thread, out


def test_kill_waiting_for_the_lock_stops_the_buy_that_holds_it_and_monitor_does_not_wait(rig):
    rig.guard.start_day()
    rig.hand("hand-sell")
    reached, go = threading.Event(), threading.Event()
    rig.sim.before_balance = lambda: (reached.set(), go.wait(5))
    buy, bought = in_thread(lambda: buying(rig, "b1", 1))
    assert reached.wait(5)
    kill, killed = in_thread(rig.guard.kill)
    until(rig.guard._interrupted)
    watch, watched = in_thread(rig.guard.monitor)
    watch.join(5)
    assert not watch.is_alive() and watched[0].problems == ("kill is running",) and buy.is_alive()
    go.set()
    buy.join(5)
    kill.join(5)
    assert bought[0].status is OrderStatus.REJECTED and "kill is running" in bought[0].message and rig.sim.sent == []
    assert outcomes(killed[0]) == {"hand-sell": "cancelled"} and rig.guard.halted and not rig.guard._interrupted()


def test_kill_waiting_for_the_lock_stops_the_status_reads_of_the_holder(rig):
    rig.guard.place_order(rig.order("s1"))
    rig.guard.place_order(rig.order("s2"))
    reached, go, asked = threading.Event(), threading.Event(), []
    real = rig.sim.order_status

    def status(cid):
        asked.append(cid)
        if len(asked) == 1:
            reached.set()
            go.wait(5)
        return real(cid)

    rig.sim.order_status = status
    first, _ = in_thread(rig.guard.reconcile)
    assert reached.wait(5)
    kill, killed = in_thread(rig.guard.kill)
    until(rig.guard._interrupted)
    go.set()
    first.join(5)
    kill.join(5)
    assert asked[0] == "s1" and sorted(asked[1:]) == ["s1", "s2"]       # reconcile's one, then only kill's own two
    assert outcomes(killed[0]) == {"s1": "cancelled", "s2": "cancelled"}


def test_a_refusal_made_while_kill_waits_burns_no_id(rig):
    rig.guard.start_day()
    rig.sim.before_balance = lambda: flag(rig)
    assert refused(buying(rig, "b1", 101, kind="market"), rig, "kill is running")      # over the size cap too
    assert "b1" not in rig.guard._state.ids


def test_a_monitor_already_waiting_for_the_lock_when_kill_comes_does_nothing(rig):
    rig.guard.start_day()
    reached, go = threading.Event(), threading.Event()
    rig.sim.before_balance = lambda: (reached.set(), go.wait(5))
    holder, _ = in_thread(rig.guard.account_state)
    assert reached.wait(5)
    waiting, watched = in_thread(rig.guard.monitor)
    waiting.join(0.2)                                            # it is at the lock now
    assert waiting.is_alive()
    flag(rig)
    rig.sim.calls.clear()
    go.set()
    waiting.join(5)
    holder.join(5)
    assert watched[0].problems == ("kill is running",) and sum(rig.sim.calls.values()) == 0



# ---------------- 4d: flatten ----------------
def exit_of(report, symbol="NVDA"):
    return next(s for s in report.symbols if s.symbol == symbol)


def test_flatten_halts_and_sends_one_market_sell_for_every_whole_share_held(rig):
    report = rig.guard.flatten()
    nvda = exit_of(report)
    assert nvda.held == D(10) and nvda.free == D(10) and nvda.why_not is None and nvda.reserved_by == ()
    assert nvda.sent.client_order_id == "flattenNVDA20261124" and nvda.sent.quantity == D(10)
    assert nvda.sent.outcome == "sent" and rig.sim.sent == ["flattenNVDA20261124"]
    assert report.halted == "flatten" == rig.guard.halted == rig.saved()["halted"] and report.saved
    assert report.whole_list and report.problems == () and report.next_step is not None
    assert rig.listed() == ["flattenNVDA20261124"] and rig.saved_ids() == ["flattenNVDA20261124"]


def test_flatten_cancels_the_buys_and_no_sell_and_sells_only_the_shares_no_sell_holds_back(rig):
    book_of_orders(rig)
    report = rig.guard.flatten()
    nvda = exit_of(report)
    assert cancels(rig) == ["hand-buy", "ours"] and report.buy_cancels == ("hand-buy", "ours")
    assert "our-sell" in working(rig) and "hand-sell" in working(rig)
    assert nvda.free == D(8) and nvda.sent.quantity == D(8)
    assert {r.client_order_id: (r.state, r.reserves) for r in nvda.reserved_by} == {
        "our-sell": ("working", D(1)), "hand-sell": ("working", D(1))}
    assert all("cancel it" in r.next_step for r in nvda.reserved_by)


def test_flatten_reads_the_statuses_after_the_cancels_and_the_positions_after_the_statuses(rig):
    book_of_orders(rig)
    rig.sim.log.clear()
    rig.guard.flatten()
    log = rig.sim.log
    first_status = log.index("order_status")
    assert log.index("open_orders") == 0 and max(i for i, m in enumerate(log) if m == "cancel_order") < first_status
    assert log.index("positions") > max(i for i, m in enumerate(log) if m == "order_status")
    assert log.index("place_order") > log.index("positions") and log.count("positions") == 1


def test_every_request_of_a_flatten_is_an_emergency_one(rig):
    book_of_orders(rig)
    asked = askers(rig)
    rig.guard.flatten()
    assert {who for _, who in asked} == {Caller.EMERGENCY}


def test_flatten_in_a_closed_market_halts_and_cancels_the_buys_and_sends_nothing(rig):
    book_of_orders(rig)
    rig.clock.now = datetime(2026, 11, 24, 17, 0, tzinfo=NY)
    report = rig.guard.flatten()
    nvda = exit_of(report)
    assert nvda.sent is None and "outside regular session" in nvda.why_not and nvda.free == D(8)
    assert "flattenNVDA20261124" not in rig.sim.sent
    assert cancels(rig) == ["hand-buy", "ours"] and rig.guard.halted == "flatten"
    assert "flattenNVDA20261124" not in rig.listed()


def test_flatten_sizes_nothing_if_the_open_list_cannot_be_read_but_cancels_the_buys_it_got(rig):
    book_of_orders(rig)
    rig.sim.fail["open_orders"] = TimeoutError("down")
    report = rig.guard.flatten()
    assert not report.whole_list and any("could not be read whole" in p for p in report.problems)
    assert "flattenNVDA20261124" not in rig.sim.sent and report.symbols == () and report.next_step is not None
    assert cancels(rig) == ["hand-buy", "ours"] or cancels(rig) == ["ours"]       # only the buys it knew of


def test_flatten_sizes_nothing_if_the_positions_cannot_be_read(rig):
    rig.sim.fail["positions"] = TimeoutError("down")
    report = rig.guard.flatten(symbols={"NVDA"})
    assert not report.whole_list and rig.sim.sent == [] and exit_of(report).why_not.startswith("nothing sized")
    assert rig.sim.calls["positions"] == 1                                  # no retry
    assert rig.guard.halted == "flatten"


def test_a_symbol_asked_for_and_not_held_is_named_and_the_rest_carry_on(rig):
    report = rig.guard.flatten(symbols={"AAPL", "NVDA"})
    assert exit_of(report, "AAPL").why_not == "not held" and exit_of(report).sent.quantity == D(10)
    assert rig.sim.sent == ["flattenNVDA20261124"]
    assert rig.guard.flatten(symbols={"AAPL"}).next_step is None             # nothing asked for is held: nothing to do


def test_a_refused_exit_stays_listed_and_holds_the_whole_holding_until_released(rig):
    rig.sim.returns_rejected = True
    first = exit_of(rig.guard.flatten())
    assert first.sent.outcome == "refused" and rig.listed() == ["flattenNVDA20261124"]
    rig.sim.returns_rejected = False
    again = exit_of(rig.guard.flatten())
    assert again.sent is None and again.free == D(0) and [r.client_order_id for r in again.reserved_by] == [
        "flattenNVDA20261124"] and again.reserved_by[0].reserves == D(10)
    assert rig.sim.sent == ["flattenNVDA20261124"]                                # not sent again


def test_an_exit_with_no_reply_stays_listed_as_unconfirmed(rig):
    rig.sim.lose_reply.add("place_order")
    sent = exit_of(rig.guard.flatten()).sent
    assert sent.outcome == "unknown" and "TIMEOUT" in sent.message and rig.listed() == ["flattenNVDA20261124"]


def test_an_exit_the_limiter_stopped_leaves_nothing_listed_and_its_id_free(rig, monkeypatch):
    def refuse(order):
        raise RateLimited(Call.PLACE, None, 0.0, "full")

    monkeypatch.setattr(rig.broker, "place_order", refuse)
    nvda = exit_of(rig.guard.flatten())
    assert nvda.sent is None and "RateLimited" in nvda.why_not and rig.listed() == [] and rig.saved_ids() == []
    monkeypatch.undo()
    assert exit_of(rig.guard.flatten()).sent.client_order_id == "flattenNVDA20261124"


def test_the_exit_is_on_disk_before_it_is_sent(rig):
    seen = []
    rig.sim.on_place = lambda order: seen.append(rig.saved_ids())
    rig.guard.flatten()
    assert seen == [["flattenNVDA20261124"]]


def test_the_halt_of_flatten_is_on_disk_before_it_asks_the_broker_anything(rig):
    seen, real = [], rig.sim._go

    def go(method):
        seen.append(rig.saved()["halted"])
        real(method)

    rig.sim._go = go
    rig.guard.flatten(reason="get out")
    assert seen and set(seen) == {"get out"}


def test_a_save_that_fails_or_is_refused_stops_no_exit(rig, monkeypatch):
    refuse_saves(monkeypatch)
    report = rig.guard.flatten()
    assert exit_of(report).sent.outcome == "sent" and rig.guard.blocked and rig.guard.halted
    assert not report.saved and report.blocked and any("could not be saved" in p for p in report.problems)


def test_a_flatten_while_kill_is_waiting_sends_no_exit_and_still_halts(rig):
    rig.guard._stoppers = 1
    report = rig.guard.flatten()
    assert rig.sim.sent == [] and "kill is running" in exit_of(report).why_not and rig.guard.halted == "flatten"


def test_the_exit_ids_count_up_and_a_finished_exit_is_reported_once(rig):
    first = exit_of(rig.guard.flatten()).sent.client_order_id
    rig.sim.on_bars(bars())                                                       # the market sell fills
    report = rig.guard.flatten()
    assert [(f.client_order_id, f.status, f.filled) for f in report.ended] == [(first, "FILLED", D(10))]
    assert not report.ended[0].differs
    assert rig.guard.flatten().ended == () and first not in rig.listed()


def test_a_position_listed_twice_is_sold_by_its_largest_row_and_a_fraction_is_named(rig):
    from mizan.brokers.base import Position
    rig.sim.positions = lambda: (Position("NVDA", D("10.5"), D(1)), Position("NVDA", D(4), D(1)))
    nvda = exit_of(rig.guard.flatten())
    assert nvda.held == D("10.5") and nvda.sent.quantity == D(10) and nvda.fraction == D("0.5")
    assert any("2 position rows" in n for n in nvda.notes)


def test_a_row_without_a_usable_quantity_stops_that_share_only(rig):
    from mizan.brokers.base import Position
    rig.sim.positions = lambda: (Position("NVDA", D("NaN"), D(1)), Position("AAPL", D(3), D(1)))
    report = rig.guard.flatten()
    assert exit_of(report).why_not.startswith("a position row") and exit_of(report, "AAPL").sent.quantity == D(3)
    rig.sim.positions = lambda: (Position("", D(3), D(1)),)
    broken = rig.guard.flatten(symbols={"NVDA"})
    assert exit_of(broken).why_not.startswith("nothing sized") and broken.next_step is not None
    assert any("has no symbol" in p for p in broken.problems) and broken.symbols[0].sent is None


def test_an_exit_asked_again_after_a_cancelled_one_gets_a_new_id_and_a_reported_one_stays_burned(rig):
    ids = []
    for _ in range(3):
        report = rig.guard.flatten()
        ids.append(exit_of(report).sent.client_order_id)
        rig.sim.cancel_order(ids[-1])
    assert ids == ["flattenNVDA20261124", "flattenNVDA20261124x2", "flattenNVDA20261124x3"]
    assert all(cid in rig.guard._state.ids for cid in ids) and rig.sim.sent == ids


def test_the_id_of_an_exit_is_kept_with_its_fingerprint(rig):
    cid = exit_of(rig.guard.flatten()).sent.client_order_id
    assert rig.guard._state.ids[cid]["fp"] is not None
    assert rig.guard.place_order(rig.order(cid, qty=10, kind="market")).client_order_id == cid
    assert rig.sim.sent == [cid]                                                  # the same id is not sent twice


def test_a_save_that_fails_with_a_disk_error_stops_no_exit_and_is_said(rig, monkeypatch):
    fail_when_listed(monkeypatch, "flattenNVDA20261124")
    report = rig.guard.flatten()
    nvda = exit_of(report)
    assert nvda.sent.outcome == "sent" and rig.sim.sent == ["flattenNVDA20261124"]
    assert any("could not be saved" in n for n in nvda.notes) and not report.saved


def test_an_exit_the_broker_refused_by_an_error_stays_listed_and_holds_the_holding(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(400, "BAD", "refused")
    nvda = exit_of(rig.guard.flatten())
    assert nvda.sent.outcome == "refused" and rig.listed() == ["flattenNVDA20261124"]
    del rig.sim.fail["place_order"]
    again = exit_of(rig.guard.flatten())
    assert again.sent is None and again.free == D(0) and rig.sim.calls["place_order"] == 1


def test_a_sent_exit_has_its_send_marked_as_ended(rig):
    cid = exit_of(rig.guard.flatten()).sent.client_order_id
    entry = next(e for e in rig.guard.entries() if e.client_order_id == cid)
    assert entry.sent is not None


def test_a_reply_that_cannot_be_read_leaves_the_exit_unknown_and_listed(rig):
    rig.sim.place_order = lambda order: rig.sim.sent.append(order.client_order_id)       # replies with nothing
    sent = exit_of(rig.guard.flatten()).sent
    assert sent.outcome == "unknown" and "no usable reply" in sent.message and rig.listed() == [sent.client_order_id]


def test_a_negative_row_of_a_share_stops_that_share_even_beside_a_good_row(rig):
    from mizan.brokers.base import Position
    rig.sim.positions = lambda: (Position("NVDA", D(-5), D(1)), Position("NVDA", D(10), D(1)))
    nvda = exit_of(rig.guard.flatten())
    assert nvda.sent is None and "negative" in nvda.why_not and rig.sim.sent == []


def test_a_buy_still_listed_after_its_cancel_is_named(rig):
    book_of_orders(rig)
    rig.sim.fail["cancel_order"] = TimeoutError("down")
    report = rig.guard.flatten()
    assert report.buys_unconfirmed == ("hand-buy", "ours") and any("cancel of" in p for p in report.problems)


def test_a_flatten_works_while_new_orders_are_blocked(rig):
    marker(rig).write_text("someone else\n", encoding="utf-8")
    report = rig.guard.flatten()
    assert exit_of(report).sent.outcome == "sent" and report.blocked


def test_a_guard_that_writes_no_state_writes_no_file_and_still_refuses_what_could_not_be_written(tmp_path, monkeypatch):
    rig = Rig(tmp_path, write_state=False)
    assert not rig.path.exists()
    assert rig.guard.place_order(rig.order("g1")).status is not OrderStatus.REJECTED and not rig.path.exists()
    refuse_saves(monkeypatch)
    rig.guard.place_order(rig.order("g2"))
    assert rig.guard.blocked is not None and "could not be written" in rig.guard.blocked and not rig.path.exists()
    assert not marker(rig).exists()                       # a replay keeps no marker either


# ---- review of 4d to 4f (finding 3): three rules of the first guard that no test of the new one held ----


def test_a_sell_of_a_share_off_the_universe_goes_and_a_buy_of_it_does_not(tmp_path):
    rig = Rig(tmp_path, config=dataclasses.replace(CONFIG, universe=frozenset({"AAPL"})))     # NVDA is held, not listed
    buy = rig.guard.place_order(rig.order("b1", side=Side.BUY))
    assert buy.status is OrderStatus.REJECTED and "universe" in buy.message and rig.sim.sent == []
    assert sized(rig.guard.place_order(rig.order("s1")), rig) and rig.sim.sent == ["s1"]


def test_flatten_ignores_the_close_buffer_that_refuses_an_ordinary_order(rig):
    rig.clock.now = TUE.replace(hour=15, minute=59, second=57)
    assert rig.guard.place_order(rig.order("s1")).status is OrderStatus.REJECTED and rig.sim.sent == []
    report = rig.guard.flatten()
    assert exit_of(report).sent.client_order_id == "flattenNVDA20261124" and rig.sim.sent == ["flattenNVDA20261124"]


def test_every_save_is_fsynced_before_it_is_renamed_over_the_state(rig, monkeypatch):
    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (calls.append("replace"), real_replace(a, b))[1])
    rig.guard.place_order(rig.order("g1"))
    assert calls.count("replace") >= 2
    assert calls == ["fsync", "replace"] * (len(calls) // 2)                       # strictly in that order


# ---- review of 4d to 4f, findings 1 and 5 ----


def _during_the_open_list_read(rig, action):
    """Run ``action`` once, in the middle of the next open-list read, then read as usual."""
    real = rig.sim.open_orders_page
    done = []

    def page(token):
        if not done:
            done.append(1)
            action()
        return real(token)

    rig.sim.open_orders_page = page


def test_a_block_rewritten_while_clear_block_reads_the_open_list_is_not_lifted(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    _during_the_open_list_read(rig, lambda: marker(rig).write_text("a newer block\nnote\n", encoding="utf-8"))
    with pytest.raises(BlockChanged):
        rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked and marker(rig).read_text(encoding="utf-8").startswith("a newer block")
    assert rig.guard.place_order(rig.order("g1", side=Side.SELL)).status is OrderStatus.REJECTED
    rig.guard.clear_block("looked at the newer block")           # a second try, with nothing changing meanwhile
    assert rig.guard.blocked is None and not marker(rig).exists()


def test_a_block_removed_while_clear_block_reads_the_open_list_stops_the_clearing(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    _during_the_open_list_read(rig, lambda: marker(rig).unlink())
    with pytest.raises(BlockChanged):
        rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked is not None


def test_a_block_that_appears_while_a_memory_only_block_is_cleared_is_not_lifted(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    marker(rig).unlink()                                         # the block is now held in memory only
    _during_the_open_list_read(rig, lambda: marker(rig).write_text("from elsewhere\nnote\n", encoding="utf-8"))
    with pytest.raises(BlockChanged):
        rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked is not None and marker(rig).exists()


def test_flatten_trims_and_capitalises_the_symbols_it_is_asked_for(rig):
    report = rig.guard.flatten([" nvda ", "aapl"])
    assert exit_of(report).sent.client_order_id == "flattenNVDA20261124" and rig.sim.sent == ["flattenNVDA20261124"]
    assert sorted(s.symbol for s in report.symbols) == ["AAPL", "NVDA"]


def test_flatten_names_a_symbol_asked_for_that_is_not_held_so_a_misspelling_is_seen(rig):
    report = rig.guard.flatten("NVDD")
    assert rig.sim.sent == [] and any("NVDD was asked for and is not held" in p for p in report.problems)
    assert rig.guard.halted == "flatten"


@pytest.mark.parametrize("asked", [123, [123], [["NVDA"]], [], "", [" "], object(), (x for x in [None])])
def test_flatten_asked_for_what_is_no_symbol_sells_nothing_says_why_and_raises_nothing(rig, asked):
    report = rig.guard.flatten(asked)
    assert rig.sim.sent == [] and rig.guard.halted == "flatten" and report.symbols == ()
    assert any("not a symbol" in p or "no symbol was given" in p or "symbols must be" in p for p in report.problems)


def test_flatten_sells_the_good_symbols_of_a_list_that_holds_a_bad_one(rig):
    report = rig.guard.flatten(["NVDA", 5])
    assert rig.sim.sent == ["flattenNVDA20261124"] and any("not a symbol" in p for p in report.problems)


# ---- step 4g: rows of the first guard tests the map named only loosely, read and found to have no test here ----
_PUBLIC_READS = {"positions": ("positions", Call.POSITIONS), "balance": ("balance", Call.BALANCE),
                 "open_orders": ("open_orders_page", Call.ORDER_QUERY),
                 "order_status": ("order_status", Call.ORDER_QUERY)}


@pytest.mark.parametrize("read", sorted(_PUBLIC_READS))
def test_each_public_read_is_one_counted_request_made_under_the_guards_lock(tmp_path, read):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)                 # NO_LIMITS counts nothing
    rig.guard.place_order(rig.order("g1"))
    rig.clock.now += 120 * SECOND                                # every window is empty again
    method, call = _PUBLIC_READS[read]
    holds, real = [], getattr(rig.sim, method)

    def watched(*args):
        holds.append(rig.guard._lock._is_owned())
        return real(*args)

    setattr(rig.sim, method, watched)
    before = len(rig.limiter.made(call))
    getattr(rig.guard, read)(*(["g1"] if read == "order_status" else []))
    assert len(rig.limiter.made(call)) == before + 1 and holds and all(holds)


@pytest.mark.parametrize("read", ["positions", "balance"])
def test_a_public_account_read_cannot_use_the_reserve_the_limiter_keeps_for_the_emergency(tmp_path, read):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    for _ in range(6):                                           # 6 of the 10 places in the account window
        getattr(rig.guard, read)()
    with pytest.raises(RateLimited):
        getattr(rig.guard, read)()
    assert rig.sim.calls[read] == 6


def test_a_restart_in_the_halted_state_still_cancels_the_resting_buy_at_its_first_monitor(rig):
    book_of_orders(rig)
    rig.sim.fail["cancel_order"] = BrokerRequestError(None, "TIMEOUT", "no answer")
    rig.guard.halt("stop")
    assert "ours" in working(rig)                                # the halt is saved, the cancel did not go
    rig.sim.fail.clear()
    again = rig.make()                                           # a restart: nothing reconciled
    assert again.halted == "stop" and "ours" in working(rig)
    rig.clock.now += 11 * SECOND
    again.monitor()
    assert "ours" not in working(rig) and "hand-buy" not in working(rig)
    assert "our-sell" in working(rig) and "hand-sell" in working(rig)


def test_a_repeated_id_whose_status_read_the_limiter_stops_sends_nothing_and_stays_listed(rig):
    rig.sim.fail["place_order"] = BrokerRequestError(500, "DOWN", "no answer")
    with pytest.raises(BrokerRequestError):
        rig.guard.place_order(rig.order("g1"))
    rig.sim.fail.clear()
    rig.sim.fail["order_status"] = RateLimited(Call.ORDER_QUERY, "x", 1.0, "no room")
    again = rig.guard.place_order(rig.order("g1"))
    assert again.status is OrderStatus.PENDING and "not resent" in again.message and "no room" in again.message
    assert rig.sim.calls["place_order"] == 1 and rig.listed() == ["g1"] and rig.saved_ids() == ["g1"]


def test_flatten_sells_every_share_past_the_size_limit_and_with_the_price_feed_down(tmp_path):
    rig = Rig(tmp_path, config=dataclasses.replace(CONFIG, max_order_qty=D(5), max_order_notional=D(100)))
    rig.prices.clear()
    assert rig.guard.place_order(rig.order("s1", qty=6)).status is OrderStatus.REJECTED      # the ordinary size cap
    report = rig.guard.flatten()
    assert exit_of(report).sent.quantity == D(10) and rig.sim.sent == ["flattenNVDA20261124"]


# ---- review of 4g, findings 1 to 4 ----


def test_two_threads_cannot_both_sell_the_same_shares(rig):
    """The old ``the_lock_is_held_while_an_order_is_being_sent``: the guard's lock covers an order from its first read
    to its send. The first sell is held after it has been judged (ten shares free) and before it is listed, until the
    second has started; without the lock the second is judged on the same ten shares and both go."""
    started, real_send, first, results = threading.Event(), rig.guard._send, [True], {}

    def send(order):
        if first:
            first.clear()
            started.wait(5)
            time.sleep(0.3)                    # the second thread is now at the lock, or past it
        return real_send(order)

    rig.guard._send = send

    def sell(cid):
        if cid == "s2":
            started.set()
        results[cid] = rig.guard.place_order(rig.order(cid, qty=10))

    one = threading.Thread(target=sell, args=("s1",))
    two = threading.Thread(target=sell, args=("s2",))
    one.start()
    time.sleep(0.1)
    two.start()
    one.join(10)
    two.join(10)
    assert rig.sim.sent == ["s1"]
    assert sorted(e.status is OrderStatus.REJECTED for e in results.values()) == [False, True]


def test_a_market_sell_with_the_price_feed_down_still_cannot_sell_more_than_is_free(rig):
    """The old ``closing_market_sell_still_works_with_the_price_feed_down``: no price is needed, the shares still are."""
    rig.quote = lambda symbol: None
    rig.make()
    assert refused(rig.guard.place_order(rig.order("s1", kind="market", qty=11)), rig, "sellable")
    assert sized(rig.guard.place_order(rig.order("s2", kind="market", qty=10)), rig)
    event = rig.guard.place_order(rig.order("s3", kind="market", qty=1))
    assert refused_after(rig, event, "sellable 0") and rig.sim.sent == ["s2"]


@pytest.mark.parametrize("price", [D(0), D(-5)])
def test_a_price_of_zero_or_below_is_no_price(rig, price):
    rig.guard.start_day()
    rig.quote = lambda symbol: Quote(price, rig.clock.now)
    rig.make()
    assert refused(buying(rig, "b1", 100, symbol="AAPL", kind="market"), rig, "no market price")
    assert refused_after(rig, rig.guard.place_order(rig.order("s1", kind="limit")), "no market price")


def test_a_buy_stop_keeps_the_tight_band_while_a_sell_stop_may_sit_further_away(rig):
    """The old ``buy_stops_keep_the_tight_deviation``: 5% of the market for a buy stop, 15% below for a sell stop."""
    rig.guard.start_day()

    def stop(cid, side, price):
        return OrderRequest("NVDA", side, OrderType.STOP_LOSS, D(1), stop_price=D(price), client_order_id=cid)

    far_above, far_below = stop("b1", Side.BUY, 110), stop("b2", Side.BUY, 90)
    assert refused_after(rig, rig.guard.place_order(far_above), "stop price")
    assert refused_after(rig, rig.guard.place_order(far_below), "stop price")
    assert not rig.sim.sent
    assert sized(rig.guard.place_order(stop("b3", Side.BUY, 104)), rig)
    assert sized(rig.guard.place_order(stop("s1", Side.SELL, 90)), rig, sent=2)       # 10% below: inside 15%


# ---- review of 4g, findings 6 to 8 ----


def test_a_block_rewritten_between_block_note_and_clear_block_is_not_lifted(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    before = rig.guard.block_note()
    marker(rig).write_text("a newer block\nnote\n", encoding="utf-8")        # someone else, after the operator looked
    with pytest.raises(BlockChanged, match="a newer block"):
        rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked and marker(rig).exists()
    assert rig.guard.place_order(rig.order("g1", side=Side.SELL)).status is OrderStatus.REJECTED
    now = rig.guard.block_note()
    assert "a newer block" in now and "a newer block" not in before          # block_note shows the file, not the memory
    rig.guard.clear_block("looked at the newer block")
    assert rig.guard.blocked is None and not marker(rig).exists()


def test_the_second_try_after_a_changed_block_lifts_what_the_message_showed(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    rig.guard.block_note()
    marker(rig).write_text("a newer block\nnote\n", encoding="utf-8")
    with pytest.raises(BlockChanged):
        rig.guard.clear_block("checked Webull")
    marker(rig).write_text("and again\nnote\n", encoding="utf-8")            # changed once more after the message
    with pytest.raises(BlockChanged, match="and again"):
        rig.guard.clear_block("read the first newer block")
    rig.guard.clear_block("read the newer block in the message")
    assert rig.guard.blocked is None and not marker(rig).exists()
    marker(rig).write_text("again\n", encoding="utf-8")
    assert rig.make().blocked is not None                                      # a block written later: found at a restart


def test_a_block_that_was_looked_at_and_has_not_changed_is_lifted(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    assert "state not saved" in rig.guard.block_note()
    rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked is None and not marker(rig).exists()


def test_a_block_that_appears_after_block_note_when_the_block_was_memory_only_is_not_lifted(rig, monkeypatch):
    blocked_rig(rig, monkeypatch)
    marker(rig).unlink()
    rig.guard.block_note()                                                     # nothing on disk: the operator saw none
    marker(rig).write_text("from elsewhere\nnote\n", encoding="utf-8")
    with pytest.raises(BlockChanged):
        rig.guard.clear_block("checked Webull")
    assert rig.guard.blocked is not None and marker(rig).exists()


@pytest.mark.parametrize("asked", [123, [123], [["NVDA"]], [], "", [" "], "NVDA,AAPL", object(), (x for x in [None])])
def test_a_flatten_asked_for_nothing_usable_does_not_look_finished(rig, asked):
    report = rig.guard.flatten(asked)
    assert rig.sim.sent == [] and report.bad_asking
    assert report.next_step is not None and "not usable" in report.next_step


def test_a_flatten_with_one_bad_entry_still_says_that_a_sent_exit_is_not_a_sale(rig):
    report = rig.guard.flatten(["NVDA", 5])
    assert rig.sim.sent == ["flattenNVDA20261124"]
    assert "not usable" in report.next_step and "sent is not sold" in report.next_step


def test_a_flatten_asked_for_a_symbol_not_held_is_still_finished(rig):
    assert rig.guard.flatten("AAPL").next_step is None and not rig.guard.flatten("AAPL").bad_asking
    assert rig.guard.flatten().next_step is not None                           # the whole holding: an exit was sent


def test_a_halted_monitor_in_an_outage_looks_once_in_ten_seconds_and_reads_no_account(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.start_day()
    rig.clock.now += 31 * SECOND
    for method in ("positions", "balance", "open_orders", "order_status", "cancel_order"):
        rig.sim.fail[method] = BrokerRequestError(503, "DOWN", "outage")
    rig.guard.halt("x")
    rig.sim.calls.clear()
    for _ in range(25):
        rig.clock.now += 1 * SECOND
        rig.guard.monitor()
    assert rig.sim.calls["open_orders"] == 3 and rig.sim.calls["positions"] == rig.sim.calls["balance"] == 0
    rig.sim.fail.clear()
    assert rig.guard.place_order(rig.order("s1")).status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]


def test_a_judging_monitor_in_an_outage_tries_once_in_ten_seconds_and_leaves_the_reserve_for_a_sell(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.start_day()
    rig.clock.now += 31 * SECOND
    for method in ("positions", "balance"):
        rig.sim.fail[method] = BrokerRequestError(503, "DOWN", "outage")
    rig.sim.calls.clear()
    for _ in range(25):
        rig.clock.now += 1 * SECOND
        rig.guard.monitor()
    assert rig.sim.calls["positions"] == 3
    rig.sim.fail.clear()
    assert rig.guard.place_order(rig.order("s1")).status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]


def test_a_monitor_cannot_use_the_reserve_of_the_account_window(tmp_path):
    rig = Rig(tmp_path, limits=WEBULL_STRICTEST)
    rig.guard.start_day()
    for _ in range(2):
        rig.guard.account_state()                       # with start_day's two, 6 of the 10 places: 4 are kept back
    rig.clock.now += 11 * SECOND                        # the monitor is due to judge
    rig.sim.calls.clear()
    report = rig.guard.monitor()
    assert rig.sim.calls["positions"] == 0 and not report.judged
    assert rig.guard.place_order(rig.order("s1")).status is not OrderStatus.REJECTED and rig.sim.sent == ["s1"]
