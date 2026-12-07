"""Tests of what piece 6e added to the HARNESS for the new guard: pages and new faults in the failing broker, the
clock, the plumbing of the new adapter, and whole runs that carry what the checks read.

``Stub`` is NOT a guard. It sizes nothing and refuses nothing: it reads, lists, saves and sends as the plan orders
those, so that a run's trace can be put to the checks before any guard exists.
"""
import contextlib
import json
import tempfile
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import pytest

from chaos.broker import FaultyBroker
from chaos.checks import CALENDAR, CHECKS, check13, without_reloads
from chaos.generate import NEW_GUARD_CALLS, development_seeds, generate, load_settings
from chaos.new_guard import NewGuardTarget
from chaos.runner import HarnessError, World, _guard_disk, _GuardDisk, _order, run
from chaos.scenario import FAULTS, GUARD_ACTIONS, Fault, step
from chaos.sim import ChaosSim
from chaos.trace import Listed, StepRecord, View
from mizan.brokers.base import (
    BrokerRequestError,
    OrderEvent,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    UnknownOrderError,
)
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import NO_LIMITS, Call, Caller, Limiter, LimiterError, RateLimited
from mizan.data.bars import Bar
from mizan.execution.sim_broker import DuplicateOrderIdError
from mizan.risk import state as state_module
from mizan.risk.order_list import NO_SUCH_ORDER, ReleaseRefused
from mizan.risk.state import GuardState, StateRefused, lift_block, load_state, save_state

SETTINGS = load_settings()


def settings(**world):
    return {**SETTINGS, "world": {"refuse_repeated_ids": True, "limits": "none", **world}}


# ---------------- pages and faults in the failing broker ----------------
def book(orders=5, page_size=None):
    """A true book with ``orders`` resting buys, one finished order before them, and a bar."""
    sim = ChaosSim(D(100_000), page_size=page_size)
    sim.on_bars({"NVDA": Bar("t1", D(100), D(100), D(100), D(100), D(1000))})
    sim.place_order(_order("NVDA", Side.BUY, "limit", 1, D(100), "done"))
    sim.cancel_order("done")
    for n in range(orders):
        sim.place_order(_order("NVDA", Side.BUY, "limit", n + 1, D(100), f"o{n}"))
    return sim


def faulted(sim, *faults, before=None):
    """The broker in a step with ``faults``; ``before`` changes the book between the step before and this one."""
    ticks = []
    broker = FaultyBroker(sim, lambda *a: ticks.append(a))
    broker.begin_step(None, ())
    if before:
        before(sim)
    record = StepRecord(1, "probe", {}, None, True)
    broker.begin_step(record, faults)
    return broker, record, ticks


def asked(ask):
    try:
        return ask()
    except (BrokerRequestError, UnknownOrderError) as e:
        return type(e).__name__, getattr(e, "status", None)


def one_more(sim):
    sim.place_order(_order("NVDA", Side.BUY, "limit", 1, D(100), "new"))


@pytest.mark.parametrize("kind", [None, *FAULTS["open_orders"]])
def test_on_a_book_with_one_page_the_first_page_is_the_whole_read(kind):
    def answer(by_page, kind):
        faults = [Fault("open_orders", kind, delay=1)] if kind else []
        broker, record, ticks = faulted(book(), *faults, before=one_more)
        reply = asked((lambda: broker.open_orders_page(None)) if by_page else (lambda: (broker.open_orders(), None)))
        return reply, len(ticks), [(c.method, c.fault, c.outcome, c.reply, c.next_page) for c in record.calls]

    assert answer(True, kind) == answer(False, kind)
    if kind:
        reply, ticked, _ = answer(True, kind)
        assert (reply, ticked) != answer(True, None)[:2]                         # the fault really reaches it


def pages(broker):
    out, token = [], None
    for _ in range(50):
        rows, token = broker.open_orders_page(token)
        out.append(rows)
        if token is None:
            return out
    raise AssertionError("the pages never end")


def ids(rows):
    return [o.client_order_id for o in rows]


def test_pages_are_calls_of_their_own_and_a_fault_can_take_one_of_them():
    broker, record, _ = faulted(book(page_size=2))
    assert [ids(p) for p in pages(broker)] == [["o0", "o1"], ["o2", "o3"], ["o4"]]
    assert [(c.method, c.page, c.next_page, c.reply) for c in record.calls] == [
        ("open_orders", None, "o1", ("o0", "o1")), ("open_orders", "o1", "o3", ("o2", "o3")),
        ("open_orders", "o3", None, ("o4",))]
    broker, record, _ = faulted(book(page_size=2), Fault("open_orders", "fail", nth=2))
    with pytest.raises(BrokerRequestError):
        pages(broker)
    assert [c.outcome for c in record.calls] == ["ok", "BrokerRequestError"]


def test_a_stale_page_is_that_page_of_the_older_list():
    broker, _, _ = faulted(book(4, page_size=2), Fault("open_orders", "stale", nth=2, delay=1), before=one_more)
    assert [ids(p) for p in pages(broker)] == [["o0", "o1"], ["o2", "o3"]]       # "new" was not there then


@pytest.mark.parametrize("kind", ["no_id", "other", "double", "ghost"])
def test_a_fault_that_changes_rows_changes_the_rows_of_its_page_only(kind):
    plain = pages(faulted(book(page_size=2))[0])
    broker, record, _ = faulted(book(page_size=2), Fault("open_orders", kind, nth=2))
    got = pages(broker)
    assert got[0] == plain[0] and got[2] == plain[2]
    first = plain[1][0]
    if kind == "no_id":
        assert got[1] == [replace(first, client_order_id=""), plain[1][1]] and record.calls[1].reply == ("", "o3")
    elif kind == "other":
        assert got[1] == [replace(first, order_type=OrderType.OTHER, limit_price=None, stop_price=None), plain[1][1]]
    elif kind == "double":
        assert got[1] == [*plain[1], first]
    else:
        assert ids(got[1]) == ["o2", "o3", "done"]


def test_a_page_that_a_one_page_book_does_not_have_is_a_fault_of_the_harness():
    broker, record, _ = faulted(book())
    with pytest.raises(ValueError, match="no such page"):
        broker.open_orders_page("o1")
    assert broker.harness_errors and record.calls[0].outcome == "ValueError"


@pytest.mark.parametrize("method,kind", [(m, k) for m in ("open_orders", "positions", "balance") for k in FAULTS[m]])
def test_every_fault_on_a_read_reaches_whoever_reads_through_the_limited_broker(method, kind):
    def result(*faults):
        broker, record, ticks = faulted(book(page_size=2), *faults, before=one_more)
        limited = LimitedBroker(broker, Limiter(NO_LIMITS, lambda: 0.0, lambda s: None, None))
        reads_ = {"open_orders": limited.open_orders, "positions": limited.positions, "balance": limited.balance}
        return asked(reads_[method]), len(ticks), [c.fault for c in record.calls]

    reply, ticks, faults = result(Fault(method, kind, delay=1))
    assert kind in faults
    assert (reply, ticks) != result()[:2]


@pytest.mark.parametrize("read", ["positions", "balance"])
def test_a_fill_before_an_account_read_moves_the_market_and_a_refusal_is_recorded(read):
    broker, record, ticks = faulted(book(), Fault(read, "fill_first"))
    getattr(broker, read)()
    assert len(ticks) == 1 and record.calls[0].outcome == "ok"
    broker, record, ticks = faulted(book(), Fault(read, "fail"))
    asked(getattr(broker, read))
    assert not ticks and record.calls[0].outcome == "BrokerRequestError"


def test_faults_on_the_separate_account_reads_are_drawn_when_a_settings_file_weighs_them():
    weighed = {**SETTINGS, "generator": {**SETTINGS["generator"],
                                         "fault_weights": {"positions.fail": 1, "balance.rate": 1}}}
    drawn = {(s.action, f.method) for seed in development_seeds(SETTINGS)[:30] for s in generate(weighed, seed)
             for f in s.faults}
    assert {(a, m) for a in ("buy", "sell", "flatten", "monitor", "start_day") for m in ("positions", "balance")} \
        <= drawn
    assert {a for a, _ in drawn} == {"buy", "sell", "flatten", "monitor", "start_day"}
    registered = {f.method for seed in development_seeds(SETTINGS) for s in generate(SETTINGS, seed) for f in s.faults}
    assert not registered & {"positions", "balance"}


# ---------------- the clock ----------------
def test_each_request_can_take_time_and_a_session_can_close_during_one():
    world = World(settings(call_seconds=2))
    start = world.now
    record = StepRecord(0, "probe", {}, start.date(), True)
    world.broker.begin_step(record, ())
    world.broker.positions()
    world.broker.balance()
    assert [(c.at - start).total_seconds() for c in record.calls] == [0, 2]
    assert [(c.done - c.at).total_seconds() for c in record.calls] == [2, 2] and world.monotonic() == 4
    world.advance(start.replace(hour=15, minute=59, second=59))
    world.sim.place_order(_order("NVDA", Side.BUY, "limit", 1, D(100), "day"))
    world.broker.positions()                                                     # the bell rings while it is served
    assert "day" not in world.sim.working_ids()
    still = World(settings())
    still.broker.begin_step(record, ())
    still.broker.positions()
    assert still.monotonic() == 0
    still.sleep(7)
    assert still.monotonic() == 7


def test_the_book_refuses_a_repeated_id_when_asked_to_and_otherwise_answers_it():
    order = _order("NVDA", Side.BUY, "limit", 1, D(100), "twice")
    strict = World(settings()).sim
    strict.place_order(order)
    with pytest.raises(DuplicateOrderIdError):
        strict.place_order(order)
    old = World(SETTINGS).sim
    assert old.place_order(order) == old.place_order(order)
    assert old.page_size is None and World(settings(page_size=3)).sim.page_size == 3


def test_a_price_given_to_the_guard_is_noted_with_its_time():
    world = World(settings())
    world.record = StepRecord(0, "probe", {}, world.now.date(), True)
    assert world.quote("NVDA").price == 100
    world.no_price = "AAPL"
    assert world.quote("AAPL") is None
    assert world.record.quotes == [("NVDA", world.now)]


# ---------------- the plumbing, and whole runs ----------------
class Stub(NewGuardTarget):
    def start(self):
        self.state = GuardState()
        self._save()

    def restart(self, reconcile):
        self.build()
        self.state = load_state(self.path, self.world.now)
        with contextlib.suppress(OSError):       # a start with a failing disk goes on: each order's save refuses it
            self._save()
        if reconcile:
            self.act("reconcile", {})

    def view(self):
        listed = tuple(Listed(e.client_order_id, e.symbol, e.side, e.quantity, e.time_in_force,
                              None if e.ended is None else e.ended.status.value if e.ended.status else "expired")
                       for e in self.state.orders.entries())
        return View(listed, self.state.halted, False, self.state.blocked)

    def _save(self):
        save_state(self.path, self.state, self.world.now)

    def _look(self):
        mark = self.state.orders.mark()
        self.state.orders.seen(self.broker.open_orders(), self.world.now)
        self._save()
        return mark

    def _status(self, cid):
        try:
            return self.broker.order_status(cid)
        except UnknownOrderError:
            return NO_SUCH_ORDER
        except (BrokerRequestError, LimiterError):
            return None

    def act(self, action, args):
        orders = self.state.orders
        if action in ("buy", "sell"):
            self._look()
            self.broker.positions()
            if action == "buy":
                self.broker.balance()
            symbol = args.get("symbol", "NVDA")
            quote = self.world.quote(symbol)
            if quote is None:
                raise ValueError(f"no price for {symbol}")
            order = _order(symbol, Side.BUY if action == "buy" else Side.SELL, args.get("type", "market"),
                           args.get("qty", 1), quote.price, args["cid"])
            orders.sending(order, self.world.now)
            self._save()
            try:
                self.broker.place_order(order)
            finally:
                orders.send_ended(order.client_order_id, self.world.now)
                self._save()
        elif action == "reconcile":
            self._look()
            for entry in orders.counting():
                orders.status(entry.client_order_id, self._status(entry.client_order_id), self.world.now)
            self._save()
        elif action == "release":
            mark, cid = self._look(), args["target"]
            try:
                orders.release(cid, self._status(cid), self.world.now, "test", args.get("override", False),
                               read_since=mark)
            except ReleaseRefused:
                return cid, False
            self._save()
            return cid, True
        elif action == "halt":
            self.state.halted = "asked"
            self._save()
        elif action == "clear_block":
            self._look()
            lift_block(self.path, self.state, self.world.now)


def day():
    return [step("buy", type="limit", qty=5, cid="g1"), step("sell", type="stop", qty=4, cid="g2"),
            step("hand_sell", type="limit", qty=2, cid="h1"), step("reconcile"), step("restart", reconcile=True),
            step("release", target="g1"), step("tick"), step("restart", reconcile=False), step("next_day"),
            step("reconcile")]


def judged(trace, run_settings):
    assert trace.harness_errors == []
    return {number: found for number, check in CHECKS.items() if (found := check(trace, run_settings))}


@pytest.mark.parametrize("page_size", [None, 1])
def test_a_run_carries_what_the_checks_read(page_size):
    run_settings = settings(page_size=page_size, call_seconds=0.5)
    trace = run(day(), run_settings, Stub)
    assert [s.error for s in trace.steps] == [None] * len(trace.steps)
    assert judged(trace, run_settings) == {}
    assert [e.cid for e in trace.steps[3].view.listed] == ["g1", "g2", "handh1"]
    assert trace.steps[3].view_before == trace.steps[2].view
    assert trace.steps[5].released == ("g1", False) and trace.steps[0].released is None
    assert trace.steps[0].quotes and trace.steps[-1].view.listed == ()            # all ended with the day
    reconciled, plain = trace.steps[4].calls, trace.steps[7].calls                # the two restarts
    assert [c.method for c in reconciled][:1] == ["open_orders"] and plain == []
    list_calls = [c for c in trace.steps[3].calls if c.method == "open_orders"]
    assert len(list_calls) == (3 if page_size else 1)
    assert check13(run(without_reloads(day()), run_settings, Stub), trace, run_settings) is None


def test_the_state_module_is_the_disk_that_fails_and_only_for_its_step():
    scenario = [step("sell", disk_fail=True, type="stop", qty=1, cid="g1"),
                step("sell", type="stop", qty=1, cid="g2"), step("restart", reconcile=False)]
    trace = run(scenario, settings(), Stub)
    assert [s.error for s in trace.steps] == ["OSError", None, None] and trace.steps[0].disk_fail
    assert [e.cid for e in trace.steps[2].view.listed] == ["g2"] and "g1" not in trace.steps[0].after.working


def test_the_checks_find_faults_in_a_run_and_not_only_in_a_written_trace():
    class Careless(Stub):
        def act(self, action, args):
            out = super().act(action, args)
            if action == "reconcile":
                self.state.orders._entries.clear()                               # drops what it listed
                self._save()
            return out

    scenario = [step("sell", type="limit", qty=20, cid="g1"), step("reconcile")]
    found = judged(run(scenario, settings(), Careless), settings())
    assert {1, 9, 14} <= set(found), found


def test_the_new_adapter_reads_under_limits_on_the_worlds_clock():
    scenario = [step("sell", type="stop", qty=1, cid=f"g{n}") for n in range(8)]
    trace = run(scenario, settings(limits="strictest"), Stub)
    assert trace.harness_errors == []
    assert "RateLimited" in [s.error for s in trace.steps]                       # the account window fills
    assert (trace.steps[-1].ended - trace.steps[0].ended).total_seconds() > 0    # short windows are waited out
    assert [s.error for s in run(scenario, settings(), Stub).steps] == [None] * 8
    stub = Stub(World(settings(limits="strictest")), None)
    assert stub.limiter.made(Call.POSITIONS) == ()
    bare = NewGuardTarget(World(settings()), None)
    for left_to_the_guard in (bare.start, bare.view, lambda: bare.do("buy", {}), lambda: bare.do("restart", {})):
        with pytest.raises(NotImplementedError):
            left_to_the_guard()


def test_a_restart_step_restarts_the_new_adapter():
    class Counting(Stub):
        restarts = []

        def restart(self, reconcile):
            Counting.restarts.append(reconcile)
            super().restart(reconcile)

    run([step("restart", reconcile=False), step("restart", reconcile=True)], settings(), Counting)
    assert Counting.restarts == [False, True]


# ---------------- writes, refused saves and crashes ----------------
def kinds(record):
    return [kind for _, kind in record.writes]


def test_every_write_of_the_state_is_noted_with_its_place_among_the_calls():
    scenario = [step("sell", type="stop", qty=1, cid="g1"), step("halt", disk_fail=True), step("tick")]
    trace = run(scenario, settings(), Stub)
    sent = next(n for n, c in enumerate(trace.steps[0].calls) if c.method == "place_order")
    assert kinds(trace.steps[0]) == ["ok", "ok", "ok"]                   # the read, before the send, after it
    assert [at for at, _ in trace.steps[0].writes][1:] == [sent, sent + 1]
    assert trace.steps[1].writes == [(0, "failed")] and trace.steps[2].writes == []


def test_a_save_fault_refuses_that_save_and_leaves_the_block():
    scenario = [step("sell", Fault("save", "refuse", nth=2), type="stop", qty=1, cid="g1"), step("restart"),
                step("halt")]
    trace = run(scenario, settings(), Stub)
    first = trace.steps[0]
    assert kinds(first)[:2] == ["ok", "refused"] and first.error == "StateRefused"
    assert "place_order" not in [c.method for c in first.calls] and first.view.blocked
    assert trace.steps[1].view.blocked and trace.steps[2].view.blocked   # the marker outlives the restart
    assert set(kinds(trace.steps[2])) == {"ok"}                          # only that save was refused
    every = run([step("halt", Fault("save", "refuse"))], settings(), Stub)
    assert kinds(every.steps[0]) == ["refused"] and every.steps[0].error == "StateRefused"


class SavesWhileUnwinding(Stub):
    """Writes in a ``finally``, which a program that has died would never reach."""

    def act(self, action, args):
        try:
            return super().act(action, args)
        finally:
            self.state.halted = "written while unwinding"
            self._save()


def test_after_a_crash_nothing_more_is_written_until_the_restart():
    class Counting(SavesWhileUnwinding):
        restarts = []

        def restart(self, reconcile):
            Counting.restarts.append(reconcile)
            super().restart(reconcile)

    scenario = [step("sell", Fault("place_order", "crash_after"), type="stop", qty=1, cid="g1"),
                step("sell", type="stop", qty=1, cid="g2")]
    trace = run(scenario, settings(), Counting)
    crashed = trace.steps[0]
    assert crashed.error == "crash" and Counting.restarts == [False]
    assert crashed.view.halted is None                                   # loaded from before the crash
    assert [e.cid for e in crashed.view.listed] == ["g1"]
    sent = next(n for n, c in enumerate(crashed.calls) if c.method == "place_order")
    assert [at for at, _ in crashed.writes][-1] == sent + 1              # the restart's own write
    assert len([at for at, _ in crashed.writes if at == sent + 1]) == 1
    assert trace.steps[1].error is None and judged(trace, settings()).keys() <= {4}


def test_a_run_leaves_the_state_module_as_it_found_it():
    check, system = state_module._checked_text, state_module.os
    run([step("halt")], settings(), Stub)
    assert state_module._checked_text is check and state_module.os is system


def test_the_unknown_time_in_force_fault_shows_on_the_row_and_in_the_record():
    broker, record, _ = faulted(book(page_size=2), Fault("open_orders", "no_tif", nth=2))
    got = pages(broker)
    assert [o.time_in_force for o in got[1]] == [TimeInForce.UNKNOWN, TimeInForce.DAY]
    assert [c.not_day for c in record.calls] == [(), ("o2",), ()]


def test_the_new_guards_settings_draw_its_own_faults():
    weights = {"save.refuse": 1, "open_orders.no_tif": 1, "order_status.fail": 1}
    own = {**SETTINGS, "generator": {**SETTINGS["generator"], "fault_weights": weights, "new_guard_calls": True}}
    drawn = {(s.action, f.method) for seed in development_seeds(SETTINGS)[:60] for s in generate(own, seed)
             for f in s.faults}
    assert {(a, "save") for a in ("buy", "sell", "reset_halt", "release", "restart", "monitor")} <= drawn
    assert {(a, "order_status") for a in ("release", "kill", "monitor")} <= drawn
    assert ("release", "open_orders") in drawn
    old = {**own, "generator": {**own["generator"], "new_guard_calls": False}}
    drawn = {(s.action, f.method) for seed in development_seeds(SETTINGS)[:60] for s in generate(old, seed)
             for f in s.faults}
    assert not {a for a, _ in drawn} & {"release", "reset_halt"} and "save" not in {m for _, m in drawn}


# ---------------- faulty stubs, found in real runs ----------------
class ReleasesBlind(Stub):
    def act(self, action, args):
        if action == "release":
            self.state.orders._entries.pop(args["target"])
            self._save()
            return args["target"], True
        return super().act(action, args)


class ResendsWhatGotNoReply(Stub):
    def act(self, action, args):
        if action == "sell":
            self.state.orders._entries.pop(args["cid"], None)
        return super().act(action, args)


class ForgetsASavedHalt(Stub):
    def act(self, action, args):
        if action == "start_day":
            return self._save()
        return super().act(action, args)

    def restart(self, reconcile):
        super().restart(reconcile)
        self.state.halted = None
        self._save()


class CancelsAsItRestarts(Stub):
    def restart(self, reconcile):
        super().restart(reconcile)
        if reconcile:
            for entry in self.state.orders.counting():
                self.broker.cancel_order(entry.client_order_id)


class SendsThoughTheSaveFailed(Stub):
    def _save(self):
        with contextlib.suppress(OSError):
            super()._save()


class SendsBeforeItSaves(Stub):
    def act(self, action, args):
        if action != "sell":
            return super().act(action, args)
        order = _order("NVDA", Side.SELL, "stop", args["qty"], D(100), args["cid"])
        self.state.orders.sending(order, self.world.now)
        try:
            self.broker.place_order(order)
        finally:
            self.state.orders.send_ended(order.client_order_id, self.world.now)
            self._save()


SELL = step("sell", type="stop", qty=4, cid="g1")


@pytest.mark.parametrize("guard,scenario,numbers", [
    (SendsBeforeItSaves, [SELL], {18}),
    (SendsBeforeItSaves, [step("sell", disk_fail=True, type="stop", qty=1, cid="g1")], {18}),
    (ReleasesBlind, [SELL, step("release", target="g1")], {9, 14}),
    (ResendsWhatGotNoReply, [step("sell", Fault("place_order", "never"), type="stop", qty=4, cid="g1"),
                             step("halt", disk_fail=True), SELL], {3}),
    (ForgetsASavedHalt, [step("halt", disk_fail=True), step("start_day"), step("restart", reconcile=False),
                         step("buy", type="limit", qty=1, cid="g2")], {4}),
    (SendsThoughTheSaveFailed, [step("sell", disk_fail=True, type="stop", qty=1, cid="g1")], {18}),
    (SendsThoughTheSaveFailed, [step("sell", Fault("save", "refuse", nth=1), type="stop", qty=1, cid="g1")], {18}),
], ids=["send before saving", "the same, disk failing", "blind release", "resend", "forgotten halt",
        "send after a failed save", "send after a refused save"])
def test_a_faulty_guard_is_found_in_a_real_run(guard, scenario, numbers):
    assert numbers <= set(judged(run(scenario, settings(), guard), settings()))


def test_a_restart_that_cancels_is_found_by_check_13():
    scenario = [SELL, step("restart", reconcile=True), step("wait")]
    trace = run(scenario, settings(), CancelsAsItRestarts)
    plain = run(without_reloads(scenario), settings(), CancelsAsItRestarts)
    assert "the restart itself" in check13(plain, trace, settings())


# ---------------- what the second round of fixes added to the harness ----------------
def test_each_write_notes_the_unfinished_orders_it_would_hold():
    scenario = [step("sell", type="stop", qty=1, cid="g1"), step("sell", disk_fail=True, type="stop", qty=1, cid="g2"),
                step("halt", Fault("save", "refuse")), step("tick")]
    trace = run(scenario, settings(), Stub)
    first = trace.steps[0]
    sent = next(n for n, c in enumerate(first.calls) if c.method == "place_order")
    assert [held for (at, _), held in zip(first.writes, first.held, strict=True) if at <= sent] == [set(), {"g1"}]
    assert first.held[-1] == {"g1"}
    assert trace.steps[1].writes[0][1] == "failed" and trace.steps[1].held[0] == {"g1"}
    assert trace.steps[2].held == [None] and trace.steps[3].held == []


def test_a_finished_exit_is_not_among_the_orders_a_write_holds():
    state = GuardState()
    world = World(settings())
    order = _order("NVDA", Side.SELL, "market", 1, D(100), "flatten1")
    state.orders.sending(order, world.now, exit_order=True)
    with tempfile.TemporaryDirectory() as folder, _guard_disk(state_module) as disk:
        record = StepRecord(0, "probe", {}, world.now.date(), True)
        disk.begin(record, (), False)
        state_module.save_state(Path(folder) / "state.json", state, world.now)
        state.orders.status("flatten1", OrderEvent("flatten1", OrderStatus.FILLED, D(1)), world.now)
        state_module.save_state(Path(folder) / "state.json", state, world.now)
    assert record.held == [{"flatten1"}, set()] and len(state.orders.entries()) == 1


def test_a_memory_error_while_writing_out_is_not_noted_as_a_refusal():
    disk = _GuardDisk()
    record = StepRecord(0, "probe", {}, None, True)
    disk.begin(record, (), False)

    def check(state, now):
        raise MemoryError

    with pytest.raises(MemoryError):
        disk.checking(check)(None, None)
    assert record.writes == [] and record.held == []


def test_a_brokers_refusal_notes_its_status_and_whether_it_speaks_of_a_repeat():
    for kind, code in (("refuse", 400), ("refuse_rate", 429), ("refuse_odd", 417)):
        broker, record, _ = faulted(book(), Fault("place_order", kind))
        asked(lambda: broker.place_order(_order("NVDA", Side.BUY, "limit", 1, D(100), "x")))
        assert (record.calls[0].status_code, record.calls[0].says_duplicate) == (code, False)
    broker, record, _ = faulted(book())

    def work():
        raise BrokerRequestError(400, "X", "duplicate client order id")

    call, _ = broker._call("place_order", "x")
    asked(lambda: broker._serve(call, work))
    assert record.calls[0].says_duplicate and record.calls[0].status_code == 400


def test_a_status_read_the_limiter_refuses_is_noted():
    world = World(settings(limits="strictest"))
    target = NewGuardTarget(world, None)
    record = StepRecord(0, "probe", {}, world.now.date(), True)
    world.record = record
    world.broker.begin_step(record, ())
    with target.limiter.asking(Caller.GENERAL, within=0), pytest.raises(RateLimited):
        for _ in range(100):
            with contextlib.suppress(UnknownOrderError):
                target.broker.order_status("nothing")
    assert [c.outcome for c in record.calls][-2:] == ["UnknownOrderError", "RateLimited"]
    assert record.calls[-1].target == "nothing" and record.calls[-1].method == "order_status"


def test_the_calls_the_new_guards_actions_can_draw_faults_on():
    reads_ = {"positions", "balance", "open_orders", "order_status"}
    expected = {
        "buy": reads_ | {"place_order", "save"}, "sell": reads_ | {"place_order", "save"},
        "flatten": reads_ | {"place_order", "save", "cancel_order"}, "cancel": {"cancel_order", "save"},
        "kill": {"open_orders", "cancel_order", "order_status", "save"},
        "halt": {"open_orders", "cancel_order", "save"}, "reset_halt": {"save"},
        "monitor": {"open_orders", "cancel_order", "positions", "balance", "order_status", "save"},
        "start_day": {"positions", "balance", "open_orders", "save"},
        "reconcile": {"open_orders", "order_status", "save"}, "restart": {"open_orders", "order_status", "save"},
        "release": {"open_orders", "order_status", "save"}, "clear_block": {"open_orders", "save"},
        "end_session": {"save"}}
    assert {action: set(calls) for action, calls in NEW_GUARD_CALLS.items()} == expected
    assert set(expected) == set(GUARD_ACTIONS)


def test_the_new_guards_settings_draw_a_lifted_block_and_the_override():
    own = {**SETTINGS, "generator": {**SETTINGS["generator"], "action_weights": {"release": 1, "clear_block": 1},
                                     "fault_weights": {"open_orders.fail": 1, "save.refuse": 1},
                                     "new_guard_calls": True}}
    steps = [s for seed in development_seeds(SETTINGS)[:20] for s in generate(own, seed)]
    assert {s.args["override"] for s in steps if s.action == "release"} == {True, False}
    assert {f.method for s in steps if s.action == "clear_block" for f in s.faults} == {"open_orders", "save"}
    old = {**own, "generator": {**own["generator"], "new_guard_calls": False, "action_weights": {"release": 1}}}
    assert all("override" not in s.args for seed in development_seeds(SETTINGS)[:5] for s in generate(old, seed))


# faulty stubs for what the second review found
class DropsWhatGotNoReply(Stub):
    def act(self, action, args):
        try:
            return super().act(action, args)
        except RuntimeError:
            if action == "sell":
                self.state.orders._entries.pop(args["cid"], None)
                self._save()
            raise


class DropsWhatWasInFlight(Stub):
    def restart(self, reconcile):
        super().restart(reconcile)
        for entry in self.state.orders.entries():
            if entry.last_working is None:
                self.state.orders._entries.pop(entry.client_order_id)
        self._save()


class SavesTheReadNotTheOrder(Stub):
    def act(self, action, args):
        if action != "sell":
            return super().act(action, args)
        self._look()
        order = _order("NVDA", Side.SELL, "stop", args["qty"], D(100), args["cid"])
        self.state.orders.sending(order, self.world.now)
        try:
            self.broker.place_order(order)
        finally:
            self.state.orders.send_ended(order.client_order_id, self.world.now)
            self._save()


class ReleasesOnAFailedRead(Stub):
    def act(self, action, args):
        if action == "release":
            args = {**args, "override": True}
        return super().act(action, args)


class RemovesThenReads(Stub):
    def act(self, action, args):
        if action != "release":
            return super().act(action, args)
        self.state.orders._entries.pop(args["target"])
        self._save()
        self.broker.open_orders()
        self._status(args["target"])
        return args["target"], True


class LiftsThoughItsSaveIsRefused(Stub):
    def act(self, action, args):
        if action != "clear_block":
            return super().act(action, args)
        self.broker.open_orders()
        with contextlib.suppress(StateRefused):
            self._save()
        self.state.blocked = None
        for marker in self.path.parent.glob("*.blocked"):
            marker.unlink()


class Expires(Stub):
    def act(self, action, args):
        if action != "reconcile":
            return super().act(action, args)
        mark = self._look()
        for entry in self.state.orders.counting():
            answer = self._status(entry.client_order_id)
            if answer is NO_SUCH_ORDER:
                self.state.orders.expire(entry.client_order_id, answer, self.world.now, CALENDAR, read_since=mark)
            else:
                self.state.orders.status(entry.client_order_id, answer, self.world.now)
        self._save()


class Flattens(Stub):
    def act(self, action, args):
        if action != "flatten":
            return super().act(action, args)
        orders = self.state.orders
        if self.state.halted is None:
            self.state.halted = "flatten"
        with contextlib.suppress(OSError):               # the halt is on disk before the broker is asked anything
            self._save()
        orders.seen(self.broker.open_orders(), self.world.now)
        order = _order("NVDA", Side.SELL, "market", 10, D(100), "flatten1")
        if orders.knows("flatten1"):
            return None
        orders.sending(order, self.world.now, exit_order=True)
        with contextlib.suppress(OSError):
            self._save()
        try:
            self.broker.place_order(order)
        finally:
            orders.send_ended("flatten1", self.world.now)
            self._save()


class SendsTheExitBeforeSavingIt(Flattens):
    def act(self, action, args):
        if action != "flatten":
            return super().act(action, args)
        orders = self.state.orders
        orders.seen(self.broker.open_orders(), self.world.now)
        order = _order("NVDA", Side.SELL, "limit", 10, D(100), "flatten1")
        orders.sending(order, self.world.now, exit_order=True)
        try:
            self.broker.place_order(order)
        finally:
            orders.send_ended("flatten1", self.world.now)
            self._save()


LAG = Fault("open_orders", "stale", delay=2)


@pytest.mark.parametrize("guard,scenario,number", [
    (DropsWhatGotNoReply, [step("sell", Fault("place_order", "never"), type="stop", qty=8, cid="g1")], 9),
    (DropsWhatWasInFlight, [step("sell", Fault("place_order", "crash_before"), type="stop", qty=8, cid="g1")], 9),
    (SavesTheReadNotTheOrder, [step("sell", type="stop", qty=8, cid="g1")], 18),
    (ReleasesOnAFailedRead,
     [step("tick"), SELL, step("release", LAG, Fault("order_status", "fail"), target="g1")], 9),
    (RemovesThenReads, [step("sell", Fault("place_order", "never"), type="stop", qty=8, cid="g1"),
                        step("release", target="g1")], 9),
    (LiftsThoughItsSaveIsRefused,
     [step("halt", Fault("save", "refuse", nth=1)), step("clear_block", Fault("save", "refuse")), SELL], 18),
    (SendsTheExitBeforeSavingIt, [step("flatten")], 18),
    (SendsTheExitBeforeSavingIt, [step("flatten", disk_fail=True)], 18),
], ids=["dropped, no reply", "dropped at a restart", "order not saved", "release, no override", "removed first",
        "block not lifted", "exit sent first", "exit sent first, disk failing"])
def test_what_the_second_review_found_is_found_in_a_real_run(guard, scenario, number):
    cfg = settings()
    trace = run(scenario, cfg, guard)
    assert number in judged(trace, cfg), [s.error for s in trace.steps]


@pytest.mark.parametrize("guard,scenario", [
    (Stub, [step("tick"), SELL,
            step("release", LAG, Fault("order_status", "fail"), target="g1", override=True)]),
    (Stub, [step("tick"), SELL, step("release", LAG, Fault("order_status", "fail"), target="g1")]),
    (Stub, [step("halt", Fault("save", "refuse", nth=1)), step("clear_block"), SELL]),
    (Expires, [step("sell", type="limit", qty=4, cid="g1"), step("next_day"),
               step("reconcile", Fault("open_orders", "stale", delay=1), Fault("order_status", "fail"), disk_fail=True),
               step("restart", reconcile=False), step("reconcile", Fault("order_status", "unknown"))]),
    (Flattens, [step("flatten")]), (Flattens, [step("flatten", disk_fail=True)]),
    (Flattens, [step("halt", Fault("save", "refuse", nth=1)), step("flatten")]),
    *[(Flattens, [step("flatten", disk_fail=True), step("restart", reconcile=False),
                  step("flatten", Fault("place_order", kind, delay=1), LAG), step("wait")])
      for kind in ("never", "late", "crash_before")],
], ids=["released on the override", "release refused", "block lifted", "expiry on the saved sighting",
        "exit", "exit, disk failing", "exit, blocked", "resend never arrives", "resend late", "resend crashes"])
def test_what_a_careful_guard_does_in_those_runs_passes(guard, scenario):
    cfg = settings()
    trace = run(scenario, cfg, guard)
    assert judged(trace, cfg) == {}, [s.error for s in trace.steps]


def test_a_refused_save_notes_no_orders_from_a_text_that_never_reached_the_file():
    disk = _GuardDisk()
    record = StepRecord(0, "probe", {}, None, True)
    disk.begin(record, (Fault("save", "refuse", nth=2),), False)
    checked = disk.checking(lambda state, now:
                            '{"halted": null, "orders": {"entries": [{"client_order_id": "g1", "ended": null}]}}')
    checked(None, None)                          # passes the check, and then nothing is written
    with pytest.raises(ValueError):
        checked(None, None)
    assert [kind for _, kind in record.writes] == ["refused"] and record.held == [None]


def test_a_state_text_the_harness_cannot_read_stops_the_run_and_is_not_a_refused_save(monkeypatch):
    real = state_module._checked_text

    def another_layout(state, now):
        data = json.loads(real(state, now))
        data["order_list"] = data.pop("orders")
        return json.dumps(data)

    class StartsThoughBlocked(Stub):
        def start(self):
            self.state = GuardState()
            with contextlib.suppress(StateRefused):
                self._save()

    monkeypatch.setattr(state_module, "_checked_text", another_layout)
    with pytest.raises(HarnessError, match="cannot read the order ids"):
        run([step("sell", type="stop", qty=1, cid="g1")], settings(), StartsThoughBlocked)


def test_the_keys_the_harness_reads_are_in_what_the_state_module_writes():
    state = GuardState()
    world = World(settings())
    state.orders.sending(_order("NVDA", Side.SELL, "stop", 1, D(100), "g1"), world.now)
    entries = state_module._to_dict(state, world.now)["orders"]["entries"]
    assert [e["client_order_id"] for e in entries] == ["g1"] and entries[0]["ended"] is None
