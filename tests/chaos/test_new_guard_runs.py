"""The rebuilt guard (pieces 6f and 6g) in random runs: a short run of every normal test run, for the checks it must
pass (``docs/IMPLEMENTATION.md``): 3, 9, 13, 14, 15 and 18 (6f), 1, 4 and 16 (6g), 12 and 19 (6h), 2, 8 and 20
(4b: the buy cancels), 7 (4c: ``kill``) and 5, 6, 17 (4d: ``flatten``). Longer runs are a script's job
(``scripts/chaos_new_guard.py``; the figures are in the advice file)."""
import functools
from dataclasses import replace
from types import SimpleNamespace

import pytest

from chaos.checks import CHECKS, check13, without_reloads
from chaos.generate import development_seeds, generate, load_settings
from chaos.new_guard_adapter import NewGuardAdapter, new_guard_settings
from chaos.runner import run
from mizan.risk.new_guard import BuyCancels
from mizan.risk.state import BLOCK_SUFFIX, save_state

PASSED = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 14, 15, 16, 17, 18, 19, 20, 21)  # 13 compares two runs
BASE = load_settings()


@pytest.mark.parametrize("mode", ["plain", "strict", "clean"])
def test_the_new_guard_passes_the_checks_it_is_to_pass_in_random_runs(mode):
    settings = new_guard_settings(BASE, strict=mode == "strict", clean=mode == "clean")
    for seed in list(development_seeds(settings))[:40]:
        scenario = generate(settings, seed)
        trace = run(scenario, settings, NewGuardAdapter)
        assert trace.harness_errors == []
        found = {n: what for n in PASSED if (what := CHECKS[n](trace, settings))}
        assert found == {}, f"seed {seed}: {found}"
        if mode != "strict":         # read windows are not kept across a restart: check 13 runs with none
            still = {**settings, "world": {**settings["world"], "call_seconds": 0}}   # see scripts/chaos_new_guard.py
            what = check13(run(without_reloads(scenario), still, NewGuardAdapter),
                           run(scenario, still, NewGuardAdapter), still)
            assert what is None, f"seed {seed}: {what}"


@pytest.mark.parametrize("seed", [1105, 100466, 939, 1514])
def test_runs_that_once_flagged_a_careful_flatten_are_judged_right_now(seed):
    """Strict runs from the 4d search. Two had an exit sent after the guard had expired a DAY order that never reached
    the book (checks 1 and 4 counted it as still in doubt); two had an expired exit that a late send brought back
    (check 17 held it as an ending the guard owed)."""
    settings = new_guard_settings(BASE, strict=True, clean=False)
    trace = run(generate(settings, seed), settings, NewGuardAdapter)
    assert trace.harness_errors == []
    assert {n: what for n in PASSED if (what := CHECKS[n](trace, settings))} == {}


def test_the_clean_set_has_no_failed_or_refused_write_and_no_crash():
    settings = new_guard_settings(BASE, clean=True)
    for seed in list(development_seeds(settings))[:40]:
        trace = run(generate(settings, seed), settings, NewGuardAdapter)
        assert not any(kind != "ok" for step in trace.steps for _, kind in step.writes)
        assert not any(step.error == "crash" for step in trace.steps)


def test_the_runs_reach_the_paths_that_matter():
    """A pass means little if nothing was sent, released, refused or restarted."""
    settings = new_guard_settings(BASE)
    sends = released = restarts = refused = blocked = 0
    for seed in list(development_seeds(settings))[:60]:
        for s in run(generate(settings, seed), settings, NewGuardAdapter).steps:
            sends += sum(c.method == "place_order" for c in s.calls)
            released += bool(s.released and s.released[1])
            restarts += s.action == "restart"
            refused += any(kind == "refused" for _, kind in s.writes)
            blocked += bool(s.view.blocked)
    assert min(sends, released, restarts, refused, blocked) > 0, (sends, released, restarts, refused, blocked)


# ---------------- orders the broker may not have yet count for checks 1 and 4 (decided 2026-12-01) ----------------
from chaos.scenario import Fault, step  # noqa: E402


class CountsOnlyWhatItSawWorking(NewGuardAdapter):
    """A faulty guard: a listed order that no read ever showed working (a send whose reply and arrival never came)
    reserves nothing and counts toward no cap, so the shares or the room are used a second time (D-B broken)."""

    def build(self):
        super().build()
        orders = self.guard._state.orders
        reserving, buys = orders.reserving, orders.buys
        orders.reserving = lambda symbol, held, *, read_since: tuple(
            (e, n) for e, n in reserving(symbol, held, read_since=read_since) if e.last_working is not None)
        orders.buys = lambda: tuple(e for e in buys() if e.last_working is not None)


def lost_then_again(side, qty):
    return [step(side, Fault("place_order", "never"), type="limit", qty=qty, cid="g1"),
            step(side, type="limit", qty=qty, cid="g2")]


@pytest.mark.parametrize(("side", "number", "qty"), [("sell", 1, 6), ("buy", 4, 15)])   # 10 NVDA held; the cap
def test_an_order_that_never_reached_the_book_counts_for_the_checks_and_for_the_guard(side, number, qty):
    settings = new_guard_settings(BASE)
    scenario = lost_then_again(side, qty)
    careful = run(scenario, settings, NewGuardAdapter)
    assert careful.harness_errors == [] and CHECKS[number](careful, settings) is None
    assert [c.target for s in careful.steps for c in s.calls if c.method == "place_order"] == ["g1"]   # g2 refused
    faulty = run(scenario, settings, CountsOnlyWhatItSawWorking)
    assert [c.target for s in faulty.steps for c in s.calls if c.method == "place_order"] == ["g1", "g2"]
    assert CHECKS[number](faulty, settings) is not None


def test_an_order_that_arrives_late_is_counted_once():
    """It was in doubt, then it is in the book: the check must not count it twice and flag a careful guard."""
    settings = new_guard_settings(BASE)
    scenario = [step("sell", Fault("place_order", "late", delay=1), type="limit", qty=4, cid="g1"),
                step("tick"), step("sell", type="limit", qty=6, cid="g2")]
    trace = run(scenario, settings, NewGuardAdapter)
    assert CHECKS[1](trace, settings) is None


# ---------------- the loss judge, monitor, halts and blocks (6h): checks 12, 16 and 19 on a real guard ----------------
CRASH = {"NVDA": 94, "AAPL": 94}                       # 10 and 5 shares held: a loss of 120 against the limit of 70


def judged_run(guard, steps):
    settings = new_guard_settings(BASE)
    trace = run(steps, settings, guard)
    assert trace.harness_errors == []
    return trace, settings


class HaltsOnTheFirstBreach(NewGuardAdapter):
    def build(self):
        super().build()
        guard, judge = self.guard, self.guard._judge

        def eager(*set_read):
            verdict = judge(*set_read)
            if verdict == "breach":
                guard._halt_for_loss("daily loss limit reached (first breach)")
            return verdict
        guard._judge = eager


class ForgetsToSetTheHalt(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard.halt = lambda reason: []


class AsksTheBrokerBeforeItSavesTheHalt(NewGuardAdapter):
    def build(self):
        super().build()
        guard, halt = self.guard, self.guard.halt

        def late(reason):
            guard._inner.positions()
            return halt(reason)
        guard.halt = late


class ResetsWhileBlocked(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._blocked_now = lambda: None            # forgets the block when asked, so reset_halt goes through


class ReadsTheAccountEveryTime(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._cfg = type(self.guard._cfg)(**{**vars(self.guard._cfg), "halt_recheck_seconds": 0.0})


def test_a_careful_guard_halts_for_the_loss_on_the_second_breaching_set_only():
    steps = [step("tick", moves=CRASH), step("monitor"), step("wait", seconds=11), step("monitor")]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert [s.view.loss_halt for s in trace.steps] == [False, False, False, True]
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}


def test_a_guard_that_halts_on_the_first_breach_is_found_by_check_16():
    trace, settings = judged_run(HaltsOnTheFirstBreach, [step("tick", moves=CRASH), step("monitor")])
    assert "two judged sets" in CHECKS[16](trace, settings)


def test_a_halt_that_is_forgotten_or_saved_late_is_found_by_check_19():
    trace, settings = judged_run(ForgetsToSetTheHalt, [step("halt")])
    assert "forgotten" in CHECKS[19](trace, settings)
    trace, settings = judged_run(AsksTheBrokerBeforeItSavesTheHalt, [step("halt")])
    assert "not saved before" in CHECKS[19](trace, settings)
    trace, settings = judged_run(NewGuardAdapter, [step("halt", disk_fail=True)])       # a failing disk: still acts
    assert CHECKS[19](trace, settings) is None


class AsksBeforeItSavesTheLossHalt(NewGuardAdapter):
    def build(self):
        super().build()
        guard = self.guard

        def late(reason):
            guard._state.halted = reason
            guard._inner.positions()
            guard._save_quietly()
        guard._halt_for_loss = late


@pytest.mark.parametrize("disk_fail", [False, True])
def test_a_loss_halt_saved_after_another_request_is_found_by_check_19(disk_fail):
    steps = [step("tick", moves=CRASH), step("monitor"), step("wait", seconds=11),
             step("monitor", disk_fail=disk_fail)]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert trace.steps[-1].view.loss_halt and CHECKS[19](trace, settings) is None
    trace, settings = judged_run(AsksBeforeItSavesTheLossHalt, steps)
    assert "loss halt was not saved" in CHECKS[19](trace, settings)


def test_a_reset_while_blocked_is_found_by_check_19_and_the_careful_guard_refuses_it():
    steps = [step("buy", Fault("save", "refuse"), type="limit", qty=1, cid="g1"), step("reset_halt")]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert trace.steps[0].view.blocked and trace.steps[0].view.halted         # a refused save: block and halt
    assert trace.steps[1].error == "RuntimeError" and CHECKS[19](trace, settings) is None
    trace, settings = judged_run(ResetsWhileBlocked, steps)
    assert CHECKS[19](trace, settings) is not None


@pytest.mark.parametrize(("action", "nth"), [("reset_halt", 0), ("start_day", 0), ("clear_block", 2)])
def test_a_refused_save_in_these_operations_still_leaves_a_halt_with_the_block(action, nth):
    """For clear_block only the lift's own save is refused (the second): the read's save before it works."""
    trace, settings = judged_run(NewGuardAdapter, [step(action, Fault("save", "refuse", nth=nth), force=True)])
    assert trace.steps[0].view.blocked and trace.steps[0].view.halted and CHECKS[19](trace, settings) is None


def test_monitor_that_reads_the_account_too_soon_is_found_by_check_12():
    steps = [step("monitor"), step("wait", seconds=2), step("monitor")]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert CHECKS[12](trace, settings) is None
    trace, settings = judged_run(ReadsTheAccountEveryTime, steps)
    assert "monitor read the account" in CHECKS[12](trace, settings)


# ---------------- cancelling the buys while halted (4b): checks 2, 8 and 20 on a real guard ----------------
RESTING = [step("buy", type="limit", qty=1, cid="b1"), step("sell", type="limit", qty=2, cid="s1")]
AGAIN = [*RESTING, step("halt", Fault("cancel_order", "fail")), step("wait", seconds=11), step("monitor")]


def cancels_asked(trace):
    return [(s.index, c.target) for s in trace.steps for c in s.calls if c.method == "cancel_order"]


def judged_by(number, guard, steps):
    trace, settings = judged_run(guard, steps)
    return CHECKS[number](trace, settings)


def test_a_careful_guard_cancels_the_buys_of_a_halt_again_and_leaves_the_sell():
    trace, settings = judged_run(NewGuardAdapter, AGAIN)
    assert cancels_asked(trace) == [(2, "b1"), (4, "b1")]
    assert "b1" not in trace.steps[-1].after.working and "s1" in trace.steps[-1].after.working
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}


class CancelsTheSellsToo(NewGuardAdapter):
    def build(self):
        super().build()
        guard, halt = self.guard, self.guard.halt

        def everything(reason):
            replies = halt(reason)
            for row in guard.open_orders():
                guard.cancel_order(row.client_order_id)
            return replies
        guard.halt = everything


def test_a_guard_that_cancels_a_sell_is_found_by_check_2():
    assert "cancel of the sell s1" in judged_by(2, CancelsTheSellsToo, [*RESTING, step("halt")])


class CancelsNoBuy(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._cancel_buys = lambda *args, **kw: BuyCancels((), (), ())


class ReadsButCancelsNoBuy(NewGuardAdapter):
    def build(self):
        super().build()
        guard = self.guard

        def look_only(caller, *, read=None, since=None):
            if read is None:
                guard._read_to_cancel(caller)
            return BuyCancels((), (), ())
        guard._cancel_buys = look_only


def test_a_guard_that_cancels_no_buy_is_found_by_check_20():
    assert "halt did not read" in judged_by(20, CancelsNoBuy, [*RESTING, step("halt")])
    assert "no cancel of the buy b1" in judged_by(20, ReadsButCancelsNoBuy, [*RESTING, step("halt")])


class CancelsOnlyAfterOrders(NewGuardAdapter):
    """The design before the 4c review: only an order that meets the halt cancels the buys at its end; every other
    operation leaves them to the timer."""
    def build(self):
        super().build()
        guard = self.guard
        for name in ("open_orders", "order_status", "account_state", "cancel_order", "reset_halt", "release",
                     "clear_block", "start_day"):
            setattr(guard, name, functools.partial(getattr(type(guard), name).__wrapped__, guard))


@pytest.mark.parametrize(("action", "nth"), [("cancel", 0), ("start_day", 0), ("reset_halt", 0)])
def test_a_guard_that_leaves_the_halt_of_a_plain_operation_to_the_timer_is_found_by_check_20(action, nth):
    steps = [*RESTING, step(action, Fault("save", "refuse", nth=nth), force=True, target="s1")]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert trace.steps[-1].view.halted and CHECKS[20](trace, settings) is None
    assert "asked no cancel of the buy b1" in judged_by(20, CancelsOnlyAfterOrders, steps)


class NeverAsksTwice(NewGuardAdapter):
    def build(self):
        super().build()
        guard, cancel, tried = self.guard, self.guard._cancel, set()

        def once(client_order_id, *, caller):
            if client_order_id in tried:
                raise RuntimeError("asked before")
            tried.add(client_order_id)
            return cancel(client_order_id, caller=caller)
        guard._cancel = once


def test_a_guard_that_never_asks_again_is_found_by_check_20():
    assert "monitor while halted asked no cancel of the buy b1" in judged_by(20, NeverAsksTwice, AGAIN)


class LooksOnce(NewGuardAdapter):
    def build(self):
        super().build()
        guard = self.guard
        guard._since = lambda last, now: last is None


def test_a_halted_monitor_that_stops_looking_is_found_by_check_20():
    steps = [*RESTING, step("halt"), step("monitor"), step("wait", seconds=11), step("monitor")]
    assert "did not read" in judged_by(20, LooksOnce, steps)


class SaysNothing(NewGuardAdapter):
    def build(self):
        super().build()
        monitor = self.guard.monitor
        self.guard.monitor = lambda: replace(monitor(), problems=())


@pytest.mark.parametrize("fault", [Fault("open_orders", "fail"), Fault("cancel_order", "fail")], ids=["list", "cancel"])
def test_a_monitor_that_says_nothing_of_a_failure_is_found_by_check_8(fault):
    steps = [step("buy", type="limit", qty=1, cid="b1"), step("halt", Fault("cancel_order", "fail")),
             step("wait", seconds=11), step("monitor", fault)]
    assert judged_by(8, NewGuardAdapter, steps) is None
    assert "said nothing" in judged_by(8, SaysNothing, steps)


# ---------------- kill (4c): check 7 on a real guard ----------------
def test_a_careful_kill_passes_every_check_also_with_faults_on_it():
    steps = [*RESTING, step("hand_sell", cid="h1", qty=1),
             step("kill", Fault("cancel_order", "fail", nth=1), Fault("order_status", "fail", nth=2))]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}
    report = trace.steps[-1].report
    assert sorted(o.client_order_id for o in report.orders) == ["b1", "handh1", "s1"]
    assert sorted(o.outcome for o in report.orders) == ["cancelled", "unconfirmed", "working"]


class KillCancelsOnlyBuys(NewGuardAdapter):
    def build(self):
        super().build()
        guard = self.guard

        def kill(reason):
            guard.halt(reason)
        guard.kill = kill


class KillReadsAStatusBetweenCancels(NewGuardAdapter):
    def build(self):
        super().build()
        guard, cancel = self.guard, self.guard._cancel

        def and_look(client_order_id, *, caller):
            reply = cancel(client_order_id, caller=caller)
            guard._status(client_order_id, caller=caller)
            return reply
        guard._cancel = and_look


class KillStopsAtTheFirstFailedCancel(NewGuardAdapter):
    def build(self):
        super().build()
        guard, cancel, failed = self.guard, self.guard._cancel, []

        def once(client_order_id, *, caller):
            if failed:
                raise RuntimeError("gave up")
            try:
                return cancel(client_order_id, caller=caller)
            except Exception:
                failed.append(client_order_id)
                raise
        guard._cancel = once


class KillCallsEverythingCancelled(NewGuardAdapter):
    def build(self):
        super().build()
        kill = self.guard.kill

        def rosy(reason):
            report = kill(reason)
            return replace(report, orders=tuple(replace(o, outcome="cancelled") for o in report.orders))
        self.guard.kill = rosy


class KillOffersEverythingForReentry(NewGuardAdapter):
    def build(self):
        super().build()
        kill = self.guard.kill

        def eager(reason):
            report = kill(reason)
            return SimpleNamespace(orders=report.orders, whole_list=report.whole_list, halted=report.halted,
                                   saved=report.saved, blocked=report.blocked, problems=report.problems,
                                   next_step=report.next_step, reenter=report.orders)
        self.guard.kill = eager


@pytest.mark.parametrize(("guard", "faults", "why"), [
    (KillOffersEverythingForReentry, (), "b1 for re-entry"),
    (KillCancelsOnlyBuys, (), "no cancel of s1"),
    (KillReadsAStatusBetweenCancels, (), "before it had asked every cancel"),
    (KillStopsAtTheFirstFailedCancel, (Fault("cancel_order", "fail", nth=1),), "no cancel of s1"),
    (KillCallsEverythingCancelled, (Fault("order_status", "fail"),), "calls b1 cancelled"),
])
def test_a_faulty_kill_is_found_by_check_7(guard, faults, why):
    steps = [*RESTING, step("kill", *faults)]
    assert judged_by(7, NewGuardAdapter, steps) is None
    assert why in judged_by(7, guard, steps)


# ---------------- flatten (4d): checks 1, 2, 5, 6, 17, 18, 19 and 20 on a real guard ----------------
from mizan.risk.new_guard import SentExit  # noqa: E402

HOLDS = [step("sell", type="limit", qty=3, cid="s1"), step("buy", type="limit", qty=1, cid="b1")]
FLATTEN = [*HOLDS, step("flatten")]


def test_a_careful_flatten_cancels_the_buy_sells_the_shares_no_sell_holds_and_passes_every_check():
    trace, settings = judged_run(NewGuardAdapter, FLATTEN)
    report = trace.steps[-1].report
    assert [c.target for c in trace.steps[-1].calls if c.method == "cancel_order"] == ["b1"]
    nvda = next(s for s in report.symbols if s.symbol == "NVDA")
    assert nvda.sent is not None and nvda.free == nvda.sent.quantity
    assert [r.client_order_id for r in nvda.reserved_by] == ["s1"]
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}


class SendsNothing(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._send_exit = lambda symbol, quantity, now, notes: SentExit("flattenX", quantity, "not sent",
                                                                               message="nothing")


class IgnoresWhatHoldsShares(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._state.orders.reserving = lambda symbol, held, *, read_since: ()


class CancelsTheSellsToo2(NewGuardAdapter):
    def build(self):
        super().build()
        guard, flatten = self.guard, self.guard.flatten

        def everything(*args, **kw):
            report = flatten(*args, **kw)
            for row in guard.open_orders():
                guard.cancel_order(row.client_order_id)
            return report
        guard.flatten = everything


class DoesNotHalt(NewGuardAdapter):
    def build(self):
        super().build()
        guard, flatten = self.guard, self.guard.flatten

        def quietly(*args, **kw):
            report = flatten(*args, **kw)
            guard._state.halted = None
            return report
        guard.flatten = quietly


class HidesWhatHoldsShares(NewGuardAdapter):
    def build(self):
        super().build()
        guard, flatten = self.guard, self.guard.flatten
        guard.flatten = lambda *a, **k: (lambda r: replace(r, symbols=tuple(
            replace(s, reserved_by=()) for s in r.symbols)))(flatten(*a, **k))


class ReportsNoEnding(NewGuardAdapter):
    def build(self):
        super().build()
        guard, flatten = self.guard, self.guard.flatten
        guard.flatten = lambda *a, **k: replace(flatten(*a, **k), ended=())


class CancelsNoBuyInAFlatten(NewGuardAdapter):
    def build(self):
        super().build()
        self.guard._cancel_buys = lambda *args, **kw: BuyCancels((), (), ())


class SendsTheExitBeforeItIsSaved(NewGuardAdapter):
    def build(self):
        super().build()
        guard, send = self.guard, self.guard._send_exit

        def unsaved(symbol, quantity, now, notes):
            real, guard._save = guard._save, lambda: None
            try:
                return send(symbol, quantity, now, notes)
            finally:
                guard._save = real
        guard._send_exit = unsaved


class SendsInAClosedMarket(NewGuardAdapter):
    def build(self):
        super().build()

        class Always:
            def __init__(self, real):
                self._real = real

            def closed_reason(self, *args, **kw):
                return None

            def __getattr__(self, name):
                return getattr(self._real, name)
        self.guard._cfg = replace(self.guard._cfg, calendar=Always(self.guard._cfg.calendar))


@pytest.mark.parametrize(("guard", "number", "steps", "why"), [
    (SendsNothing, 5, FLATTEN, "free and sent nothing"),
    (SendsNothing, 5, [step("flatten")], "free and sent nothing"),
    (IgnoresWhatHoldsShares, 1, FLATTEN, "sent a sell of 10"),
    (CancelsTheSellsToo2, 2, FLATTEN, "asked a cancel of the sell s1"),
    (DoesNotHalt, 5, FLATTEN, "flatten did not halt"),
    (HidesWhatHoldsShares, 6, FLATTEN, "calls 7 NVDA free, and its own figures give 10"),
    (ReportsNoEnding, 17, [step("flatten"), step("tick"), step("flatten")], "did not report how"),
    (CancelsNoBuyInAFlatten, 20, FLATTEN, "flatten while halted asked no cancel of the buy b1"),
    (SendsTheExitBeforeItIsSaved, 18, [step("flatten")], "which the last save before it does not hold"),
    (SendsInAClosedMarket, 5, [step("close"), step("flatten")], "in a closed market"),
], ids=["sends nothing", "sends nothing, nothing held back", "ignores a sell that holds shares", "cancels a sell",
        "does not halt", "hides what holds shares", "reports no ending", "cancels no buy", "exit not saved first",
        "sends in a closed market"])
def test_a_faulty_flatten_is_found_by_the_check_that_holds_it_to_that_rule(guard, number, steps, why):
    assert why in judged_by(number, guard, steps)
    assert judged_by(number, NewGuardAdapter, steps) is None


# ---------------- a state that cannot be read (4e) ----------------
UNREADABLE = [step("restart", reconcile=False, state="garbage"), step("flatten"), step("halt"), step("kill"),
              step("monitor"), step("restart", reconcile=True)]


class WritesOverTheUnreadableState(NewGuardAdapter):
    def build(self):
        super().build()
        guard = self.guard

        def save():                                  # ignores that the saved state could not be read
            save_state(guard._path, guard._state, guard._now())
        guard._save = save


class WritesNoBlock(NewGuardAdapter):
    def build(self):
        super().build()
        self.path.with_name(self.path.name + BLOCK_SUFFIX).unlink(missing_ok=True)


def test_a_careful_guard_on_an_unreadable_state_passes_every_check():
    trace, settings = judged_run(NewGuardAdapter, UNREADABLE)
    assert trace.steps[0].state_fault == "garbage" and trace.steps[-1].view.unreadable
    assert not any(s.writes for s in trace.steps[1:])
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}


@pytest.mark.parametrize(("guard", "why"), [
    (WritesOverTheUnreadableState, "wrote the state over a file that could not be read"),
    (WritesNoBlock, "no block is on disk beside it"),
], ids=["writes over the file", "writes no block"])
def test_a_faulty_guard_on_an_unreadable_state_is_found_by_check_21(guard, why):
    assert why in judged_by(21, guard, UNREADABLE)
    assert judged_by(21, NewGuardAdapter, UNREADABLE) is None


@pytest.mark.parametrize("how", ["moved", "repaired"])
def test_a_careful_guard_passes_when_the_unreadable_file_is_moved_or_put_back(how):
    steps = [step("sell", type="limit", qty=4, cid="g1"), step("restart", reconcile=False, state="garbage"),
             step("restart", reconcile=True, state=how), step("flatten"), step("clear_block"), step("flatten")]
    trace, settings = judged_run(NewGuardAdapter, steps)
    assert [s.state_fault for s in trace.steps[1:3]] == ["garbage", how]
    assert trace.steps[2].view.blocked is not None and not trace.steps[2].view.unreadable
    assert {n: what for n, check in CHECKS.items() if (what := check(trace, settings))} == {}
