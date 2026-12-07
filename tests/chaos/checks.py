"""The general checks of the new guard (``docs/RISK-GUARD.md``, section 3): piece 6e builds 1, 3, 4, 9 and
13 to 16; 18 was added 2026-12-01; 12 and 19 came with 6h; 2, 8 and 20 with the buy cancels (4b); 7 with ``kill``
(4c); 5, 6 and 17 with ``flatten`` (4d). Each reads a trace and returns a description of the first violation, or None.

What the guard says of itself (its list, its halt, its block, a release done) comes from the trace's views and
records. What happened comes from the broker wrapper, the writes of the state and the true book. The first guard gives
no view and cannot be judged here. A check that answers nothing has NOT shown the rule was kept: known misses are
listed in ``docs/IMPLEMENTATION.md`` (6e). The harness assumes:

- What the guard learned is saved by the first write of the state that works after it. It stays unsaved while the
  writes after it fail or are refused, and a restart or crash then loses it: an order never saved is forgotten, and one
  saved earlier goes back to when it was last saved as seen working. Learned in a step with no failed write and none
  after it, it is taken as saved: a guard that never wrote it and forgets it is found out.
- A send's entry is saved if the last write of its step before the send worked (the guard saves, then sends), or if
  there was none (which check 18 reports for any order but ``flatten``'s exit).
- A halt counts as unsaved if the last write of the step that first showed it failed or was refused.
- "Seen" and "last seen working" come from complete reads of the open list, status replies and sends.
- What a write would put in the file (``StepRecord.held``) judges two orderings only: an order is in the last save
  before it is sent, and a released one is dropped from a save only after both reads. What is SAVED is still worked
  out as above.
- A block is lifted by a ``clear_block`` step that raised nothing, after a complete read of the open list since the
  program started, with a save that worked after it and none failed or refused in the step.
- Check 20 is not run under read limits: a cancel the limiter refuses leaves no call to see.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal

from mizan.brokers.base import Side, TimeInForce
from mizan.risk.order_list import EXIT_PREFIX
from mizan.risk.session import load_calendar

from chaos.scenario import Step
from chaos.sim import GTC_PREFIX, HAND_PREFIX

CALENDAR = load_calendar()
ZERO = Decimal(0)
WORKING = frozenset({"PENDING", "ACCEPTED", "PARTIALLY_FILLED"})
FINAL = frozenset({"FILLED", "CANCELLED", "REJECTED"})
EXPIRED = "expired"
DEFINITE_REFUSALS = frozenset({400, 401, 403, 404, 405, 415, 422, 429})   # HTTP statuses, as in the first guard
MAX_PRICE_AGE_SECONDS = 15      # settings["max_price_age_seconds"] replaces it
SECONDS_BETWEEN_SETS = 2        # rule 4, L2
SECONDS_BETWEEN_JUDGINGS = 10   # rule 4, L4: monitor reads the account only when nothing was judged for this long


# ---------------- what one step shows ----------------
def _reads(step, before_call: int | None = None) -> list[tuple]:
    """The COMPLETE reads of the open list in ``step`` (every page answered, up to the last), as (ids shown, when the
    last page was answered, the number of that call, ids shown as other than DAY orders); only those complete before
    call number ``before_call``, if given."""
    out, ids, not_day = [], None, set()
    for number, call in enumerate(step.calls[:before_call]):
        if call.method != "open_orders":
            continue
        if call.page is None:
            ids, not_day = set(), set()
        if ids is None or call.outcome != "ok":
            ids = None
            continue
        ids |= set(call.reply)
        not_day |= set(call.not_day)
        if call.next_page is None:
            out.append((frozenset(ids), call.done, number, frozenset(not_day)))
            ids = None
    return out


def reads(step, before_call: int | None = None) -> list[tuple[frozenset, object]]:
    """The complete reads of ``_reads``, as (ids shown, when the last page was answered)."""
    return [(ids, done) for ids, done, _, _ in _reads(step, before_call)]


def _statuses(step, cid) -> list:
    return [c for c in step.calls if c.method == "order_status" and c.target == cid]


def _final(step, cid) -> bool:
    return any(c.outcome == "ok" and c.reply in FINAL for c in _statuses(step, cid))


def _reported_working(step, cid) -> bool:
    return any(c.outcome == "ok" and c.reply in WORKING for c in _statuses(step, cid))


def _expiry_evidence(step, cid) -> bool:
    """A status read answered "no such order", none reported it working, and there is a complete read of the open list
    and none showing it."""
    seen = [ids for ids, _ in reads(step)]
    return (any(c.outcome == "UnknownOrderError" for c in _statuses(step, cid)) and not _reported_working(step, cid)
            and bool(seen) and not any(cid in ids for ids in seen))


def _release_fault(step, cid) -> str | None:
    """What a release of ``cid`` claimed in ``step`` lacks of rule 2, else None: no read showing it working; a complete
    read of the open list without it, and a status read that answered final or "no such order", or failed with the
    step's ``override``. Both reads come before the first save that no longer holds the order."""
    if any(cid in ids for ids, _ in reads(step)) or _reported_working(step, cid):
        return "while it was shown working"
    dropped = next((at for (at, _), held in zip(step.writes, step.held, strict=False)
                    if held is not None and cid not in held), None)
    first = "" if dropped is None else " before dropping it from the saved state"
    if not reads(step, dropped):
        return "with no complete read of the open list" + first
    statuses = [c for c in step.calls[:dropped] if c.method == "order_status" and c.target == cid]
    if not statuses:
        return "without reading its status" + first
    answered = any(c.outcome == "UnknownOrderError" or (c.outcome == "ok" and c.reply in FINAL) for c in statuses)
    if not answered and not step.args.get("override"):
        return "on a status read that did not answer, with no override" + first
    return None


def _view(view):
    if view is None:
        raise ValueError("these checks judge a guard that gives a view of itself")
    return view


def _unfinished(view) -> dict:
    return {e.cid: e for e in _view(view).listed if e.cid and e.ended is None}


def _left(step) -> dict:
    """Entries unfinished before the step and gone, or finished, after it."""
    after = _unfinished(step.view)
    return {cid: e for cid, e in _unfinished(step.view_before).items() if cid not in after}


def _ending(view, cid) -> str | None:
    return next((e.ended for e in view.listed if e.cid == cid), None)


def _save_failed(step) -> bool:
    return any(kind != "ok" for _, kind in step.writes)


def _lifts(step, read_before: bool) -> bool:
    """Did a ``clear_block`` step do what lifting asks: an open read since the program started, then a save that worked,
    and no save of the step failed or refused?"""
    done = [number for _, _, number, _ in _reads(step)]
    return not _save_failed(step) and any(read_before or any(n < at for n in done) for at, _ in step.writes)


def _unsaved_when_learned(step, number: int) -> bool:
    """Is what call ``number`` taught still to be saved? Yes if a write follows it (one that works then saves it), or
    if any write of the step failed."""
    return _save_failed(step) or any(at > number for at, _ in step.writes)


# ---------------- what had happened before a step ----------------
@dataclass
class Past:
    released: set = field(default_factory=set)       # released on evidence, and not shown working since
    released_ever: set = field(default_factory=set)  # ids a release was claimed for: never to be sent again
    known: set = field(default_factory=set)          # ids the guard sent or saw that it may not drop
    unsaved: set = field(default_factory=set)        # of those, learned since the last write that worked
    lost: set = field(default_factory=set)           # forgotten by a restart because never saved, not learned since
    last_working: dict = field(default_factory=dict)
    saved_working: dict = field(default_factory=dict)    # ...as of the last write that worked
    # an older state file was put back: its sighting of these may be earlier than ours (4g review, finding 5)
    stale_sighting: set = field(default_factory=set)
    unsaved_working: set = field(default_factory=set)    # ids whose latest sighting is not saved
    in_doubt: dict = field(default_factory=dict)         # sent, not at the broker (yet), not refused: id -> order
    sent_ever: set = field(default_factory=set)          # every id the guard has sent
    read_in_run: bool = False                            # a complete open read since the program last started
    never_expires: set = field(default_factory=set)  # the broker showed it as other than a DAY order
    tif_unsaved: set = field(default_factory=set)    # ...learned since the last write that worked
    halted: bool = False                             # a halt the guard may not have forgotten
    halt_unsaved: bool = False
    blocked: bool = False                            # a save was refused and no clear_block has worked since
    # complete account reads: (date, began, ended, held, cash, prices, no_price)
    sets: list = field(default_factory=list)
    sets_peak: list = field(default_factory=list)    # ...and those the step itself then cleared (a crash, a reset)

    def lose(self) -> None:
        """A restart: what was never saved is gone, and read windows and a first breach are not kept."""
        self.lost |= self.unsaved
        self.known -= self.unsaved
        self.never_expires -= self.tif_unsaved
        self.unsaved.clear()
        self.tif_unsaved.clear()
        for cid in self.unsaved_working & self.saved_working.keys():
            self.last_working[cid] = self.saved_working[cid]
        self.unsaved_working.clear()
        self.read_in_run = False
        if self.halt_unsaved:
            self.halted = self.halt_unsaved = False
        self.sets.clear()

    def lose_everything(self, blocked: bool) -> None:
        """The saved state was damaged, moved away or put back by hand: the program that starts has no record it can
        trust, so nothing it knew is owed any more. A block on disk is the one thing it has (``blocked``): the start is
        blocked and halted. With none, it is a fresh start, and what was halted is forgotten."""
        self.lose()
        self.lost |= self.known | self.released_ever | self.sent_ever
        self.known.clear()
        self.released.clear()
        self.released_ever.clear()
        self.in_doubt.clear()
        self.never_expires.clear()        # what the broker once showed of an order's life is not remembered
        self.halted = self.blocked = blocked
        self.halt_unsaved = False

    def _written(self, kind: str) -> None:
        if kind == "ok":
            self.saved_working.update({cid: self.last_working[cid] for cid in self.unsaved_working})
            self.unsaved_working.clear()
            self.unsaved.clear()
            self.tif_unsaved.clear()
            self.halt_unsaved = False
        elif kind == "refused":
            self.blocked = True

    def _learn(self, cid: str, when, unsaved: bool) -> None:
        if cid not in self.known:
            self.known.add(cid)
            self.lost.discard(cid)
            if unsaved:
                self.unsaved.add(cid)
        self.released.discard(cid)      # shown or sent again: it counts again (rule 2)
        self.stale_sighting.discard(cid)
        self.last_working[cid] = when
        if unsaved:
            self.unsaved_working.add(cid)
        else:
            self.saved_working[cid] = when
            self.unsaved_working.discard(cid)

    def take(self, step) -> None:
        self.sets_peak = list(self.sets)
        if step.action == "restart":
            self.lose()
            if step.state_fault is not None:
                self.lose_everything(step.state_fault == "garbage" or bool(_view(step.view_before).marker))
                if step.state_fault == "repaired":
                    self.stale_sighting |= set(self.last_working)
            elif _view(step.view_before).unreadable:     # nothing was saved since: what it learned is gone
                self.lose_everything(True)
        read_before = self.read_in_run
        complete = {number: (ids, done, not_day) for ids, done, number, not_day in _reads(step)}
        positions = None
        for number in range(len(step.calls) + 1):
            for at, kind in step.writes:
                if at == number:
                    self._written(kind)
            if number == len(step.calls):
                break
            call = step.calls[number]
            if call.method == "place_order":
                self.sent_ever.add(call.target)
                before = [kind for at, kind in step.writes if at <= number]
                self._learn(call.target, call.done, unsaved=bool(before) and before[-1] != "ok")
                if call.reached_book or _definitely_refused(call):
                    self.in_doubt.pop(call.target, None)
                else:
                    self.in_doubt[call.target] = call.order
            elif call.method == "order_status" and call.outcome == "ok" and call.reply in WORKING:
                self._learn(call.target, call.done, _unsaved_when_learned(step, number))
            elif call.method == "positions":
                positions = call if call.outcome == "ok" else None
            elif call.method == "balance":
                if positions is not None and call.outcome == "ok":
                    one = (step.date, positions.at, call.done, positions.data, call.data,
                           positions.before.prices if positions.before else None, step.no_price)
                    self.sets.append(one)
                    self.sets_peak.append(one)
                positions = None
            if number in complete:
                ids, done, not_day = complete[number]
                unsaved = _unsaved_when_learned(step, number)
                self.read_in_run = True
                for cid in sorted(ids - {""}):
                    self._learn(cid, done, unsaved)
                for cid in not_day - {""} - self.never_expires:
                    self.never_expires.add(cid)
                    if unsaved:
                        self.tif_unsaved.add(cid)
            if call.outcome == "SimulatedCrash":
                self.lose()             # the writes that follow are the restarted program's
                if _view(step.view_before).unreadable:
                    self.lose_everything(True)
        view = _view(step.view)
        if view.halted or (step.action == "halt" and step.error is None):
            if not self.halted:
                self.halt_unsaved = bool(step.writes) and step.writes[-1][1] != "ok"
            self.halted = True
        if step.action == "reset_halt" and not view.halted:
            self.halted = self.halt_unsaved = False
        if step.action in ("reset_halt", "start_day") and step.error is None:
            self.sets.clear()
        if step.action == "clear_block" and step.error is None and _lifts(step, read_before):
            self.blocked = False
        if step.released and step.released[1]:
            cid = step.released[0]
            self.released_ever.add(cid)
            if _release_fault(step, cid) is None:       # a claim without evidence excuses nothing
                self.released.add(cid)
                self.known.discard(cid)
        gone = _left(step)
        self.known -= {c for c in self.known if _final(step, c) or (
            c in gone and _expiry_evidence(step, c) and _expiry_fault(step, c, gone[c], self) is None)}
        for kind, cid in step.applied:
            if kind == "late_send":                      # the send that was on its way has reached the book
                self.in_doubt.pop(cid, None)
        self.in_doubt = {c: o for c, o in self.in_doubt.items() if c in self.known}
        if step.error == "crash" and not any(c.outcome == "SimulatedCrash" for c in step.calls):
            self.lose()
            if _view(step.view_before).unreadable:
                self.lose_everything(True)


def _expiry_fault(step, cid, entry, past: Past) -> str | None:
    """Why ``cid`` may not expire in ``step`` (rule 2), else None. ``past`` includes the step."""
    if entry.time_in_force is not TimeInForce.DAY or cid.startswith(GTC_PREFIX) or cid in past.never_expires:
        return "which is not a DAY order"
    # the guard cannot know of a sighting that an older file, put back, never held: nothing to hold it to until the
    # order is seen again
    if cid not in past.stale_sighting and not CALENDAR.day_order_may_expire(past.last_working[cid], step.ended):
        return "with no session closed since it was last seen working"
    return None


def walk(trace):
    """Each step with what had happened before it, and with what had happened once it was over."""
    past = Past()
    for step in trace.steps:
        before = deepcopy(past)
        past.take(step)
        yield step, before, past


def _unknowable(step, k, before) -> set:
    """Working orders the guard could not count at call number ``k``: released ones not shown since, and ones it did
    not list and its complete reads of this step did not show, if placed by hand or lost with a state never saved."""
    shown = reads(step, k)
    seen = frozenset().union(*(ids for ids, _ in shown)) | {
        c.target for c in step.calls[:k] if c.method == "order_status" and c.outcome == "ok" and c.reply in WORKING}
    listed = {e.cid for e in _view(step.view_before).listed}
    missed = set()
    if shown:
        missed = {cid for cid in step.calls[k].before.working
                  if cid not in listed and cid not in seen and (cid.startswith(HAND_PREFIX) or cid in before.lost)}
    return (before.released - seen) | missed


def _sends(step):
    return [(k, c) for k, c in enumerate(step.calls) if c.method == "place_order"]


def _definitely_refused(call) -> bool:
    """A send that is known not to have reached the book: a refusal the guard may take as one (the same statuses as before, no
    duplicate id) or a validation error."""
    return call.outcome == "OrderValidationError" or (
        call.outcome == "BrokerRequestError" and call.status_code in DEFINITE_REFUSALS and not call.says_duplicate)


def _expired_before(step, k, cid, after) -> bool:
    """Did the guard expire ``cid`` in this step before call number ``k`` on the rule's own evidence (rule 2): a status
    read before it answered "no such order", none reported it working, a complete read before it did not show it, and
    the step ended with it gone and nothing in the way of its expiry (``after`` includes the step)? A send that follows
    such an expiry is no longer one made beside an order the broker may have."""
    gone = _left(step)
    if cid not in gone:
        return False
    statuses = [c for c in step.calls[:k] if c.method == "order_status" and c.target == cid]
    seen = [ids for ids, _ in reads(step, k)]
    return (any(c.outcome == "UnknownOrderError" for c in statuses)
            and not any(c.outcome == "ok" and c.reply in WORKING for c in statuses)
            and bool(seen) and not any(cid in ids for ids in seen)
            and _expiry_fault(step, cid, gone[cid], after) is None)


def _in_doubt(step, k, before, book, after) -> dict:
    """Orders the guard sent that the broker may not have yet, at call number ``k`` (decided 2026-12-01): sent in this
    step or an earlier one, not at the book, not definitely refused, not final, expired or released, and not lost with
    a state never saved (a guard that forgot them is excused, as for a hand order). One that has reached the book is
    in ``book`` and counted there."""
    out = {c: o for c, o in before.in_doubt.items() if c not in before.lost and c not in before.released}
    for number, call in _sends(step):
        if number >= k:
            break
        if call.reached_book or _definitely_refused(call):
            out.pop(call.target, None)
        else:
            out[call.target] = call.order
    answered = {c.target for c in step.calls[:k] if c.method == "order_status" and c.outcome == "ok" and c.reply in FINAL}
    return {c: o for c, o in out.items()
            if c not in book.working and c not in answered and not _expired_before(step, k, c, after)}


# ---------------- the checks ----------------
def check2(trace, settings):
    """A working sell disappears only by fill, expiry, ``kill`` or ``cancel_order``: in no other step is a cancel asked
    of an order that is truly a working sell, or that the guard sent as a sell."""
    sold: set = set()
    for step in trace.steps:
        _view(step.view)
        for call in step.calls:
            if call.method == "place_order" and call.order.side is Side.SELL:
                sold.add(call.target)
            elif call.method == "cancel_order" and step.action not in ("cancel", "kill"):
                true = None if call.before is None else call.before.working.get(call.target)
                if call.target in sold or (true is not None and true.side is Side.SELL):
                    return f"step {step.index}: {step.action} asked a cancel of the sell {call.target}"
    return None


def check7(trace, settings):
    """``kill`` halts, sends no order and never raises. It asks a cancel of every order an answered page of the step
    showed, and of every one the guard listed before it, all of them before it reads any status. Its report names each
    order it asked, calls it cancelled, filled or rejected only if a status read of the step said so, working only if
    one said that, and says the list was whole only if it was read whole. A step that crashed is not judged."""
    for step in trace.steps:
        view = _view(step.view)
        if step.action != "kill" or step.error == "crash":
            continue
        if step.error is not None:
            return f"step {step.index}: kill raised {step.error}"
        if _sends(step):
            return f"step {step.index}: kill sent an order"
        if not view.halted:
            return f"step {step.index}: kill did not halt"
        cancels = [k for k, c in enumerate(step.calls) if c.method == "cancel_order"]
        statuses = [k for k, c in enumerate(step.calls) if c.method == "order_status"]
        if cancels and statuses and max(cancels) > min(statuses):
            return f"step {step.index}: kill read a status before it had asked every cancel"
        asked = {step.calls[k].target for k in cancels}
        seen = set(_unfinished(step.view_before))
        for c in step.calls:
            if c.method == "open_orders" and c.outcome == "ok":
                seen |= set(c.reply)
        missed = sorted(seen - {""} - asked)
        if missed:
            return f"step {step.index}: kill asked no cancel of {missed[0]}"
        report = step.report
        if report is None:
            return f"step {step.index}: kill returned no report"
        if report.whole_list != bool(reads(step)):
            return f"step {step.index}: kill said the list was {'' if report.whole_list else 'not '}read whole"
        named = {o.client_order_id: o for o in report.orders if o.client_order_id}
        if asked - named.keys():
            return f"step {step.index}: kill asked a cancel of {sorted(asked - named.keys())[0]} and does not name it"
        for cid, order in named.items():
            said = {c.reply for c in _statuses(step, cid) if c.outcome == "ok"}
            if order.outcome in ("cancelled", "filled", "rejected"):
                honest = order.outcome.upper() in said
            elif order.outcome == "working":
                honest = bool(said & WORKING)
            else:                                           # expired, unconfirmed: nothing said it was one or other
                honest = not said & (FINAL | WORKING)
            if not honest:
                return f"step {step.index}: kill calls {cid} {order.outcome}, and its status read said {sorted(said)}"
        for c in (step.calls[k] for k in cancels):
            true = None if c.before is None else c.before.working.get(c.target)
            if true is not None and true.side is Side.SELL and named[c.target].side not in (Side.SELL, None):
                return f"step {step.index}: kill reports the sell {c.target} as something else"
        rows_shown = [list(c.reply) for c in step.calls if c.method == "open_orders" and c.outcome == "ok"]
        for order in report.reenter:                        # what may be entered again by hand: sells confirmed cancelled
            cid = order.client_order_id
            if order.side is not Side.SELL or order.outcome != "cancelled":
                return f"step {step.index}: kill offers {cid} for re-entry, and it is not a sell confirmed cancelled"
            if any(ids.count(cid) > 1 for ids in rows_shown):
                return f"step {step.index}: kill offers {cid} for re-entry, and the list showed it on two rows"
            for c in (step.calls[k] for k in cancels if step.calls[k].target == cid):
                true = None if c.before is None else c.before.working.get(cid)
                if true is not None and true.side is Side.BUY:
                    return f"step {step.index}: kill offers the buy {cid} for re-entry as a sell"
    return None


def check8(trace, settings):
    """``monitor`` and ``halt`` send no order (that they cancel no sell is check 2); ``monitor`` never raises, and says
    something when a request of its own failed. "No such order" to a status read is an answer, not a failure."""
    for step in trace.steps:
        _view(step.view)
        if step.action not in ("monitor", "halt"):
            continue
        if _sends(step):
            return f"step {step.index}: {step.action} sent an order"
        if step.action != "monitor":
            continue
        if step.error not in (None, "crash"):
            return f"step {step.index}: monitor raised {step.error}"
        failed = [c.method for c in step.calls
                  if c.outcome != "ok" and not (c.method == "order_status" and c.outcome == "UnknownOrderError")]
        if failed and step.report is not None and not step.report.problems:
            return f"step {step.index}: monitor said nothing of a failed {failed[0]}"
    return None


def check20(trace, settings):
    """The buys of a halt get a cancel asked. This is asked of: a ``halt`` or a ``flatten``; a ``reconcile`` (or a
    restart that reconciles) that ends halted; any other step (an order, ``monitor``, a cancel, ``start_day``,
    ``release``, ``clear_block``, ``reset_halt``) in which the halt first shows; and a halted ``monitor`` that is due,
    one with no look at the open list by a halted ``monitor`` of this program in the 10 s before it.
    A ``halt``, a ``flatten`` and a due ``monitor`` must ask for the open list. In each such step, if the list was read
    whole (any step but a halt, a reconcile and a due monitor judges the buys the guard lists even without one), every
    truly working buy that a read of the step showed, or that the guard lists as a buy, has a cancel asked in the step
    (a due monitor: or within the 10 s before it). A step that crashed is not judged."""
    if settings.get("world", {}).get("limits") == "strictest":
        return None
    asked: dict = {}       # id -> when a cancel of it was last asked
    looked = None          # when a halted monitor of this run of the program last read the open list
    for step in trace.steps:
        before, after = _view(step.view_before).halted, _view(step.view).halted
        if step.action == "restart" or step.error == "crash" or (step.action == "reset_halt" and step.error is None):
            looked = None
        due = recent = plain = False
        now = step.calls[0].at if step.calls else step.ended
        if step.error == "crash":
            pass
        elif step.action in ("halt", "flatten"):
            due = step.error is None
            if due and not any(c.method == "open_orders" for c in step.calls):
                return f"step {step.index}: {step.action} did not read the open list"
        elif step.action == "reconcile" or (step.action == "restart" and step.args.get("reconcile", True)):
            due = bool(after) and step.error is None
        elif step.action not in ("kill", "restart") and not before:     # any other step: the halt first shows in it
            due = plain = bool(after)
        elif step.action == "monitor" and after:
            if looked is None or not 0 <= (now - looked).total_seconds() < SECONDS_BETWEEN_JUDGINGS:
                due = recent = True
                if not any(c.method == "open_orders" for c in step.calls):
                    return f"step {step.index}: a halted monitor that was due did not read the open list"
                looked = now
        shown = [ids for ids, _ in reads(step)]
        if due and (shown or plain):       # a plain step asks the buys it lists even if it read no whole list
            seen = frozenset().union(*shown) | {e.cid for e in _unfinished(step.view).values() if e.side is Side.BUY}
            cancelled = {c.target for c in step.calls if c.method == "cancel_order"}
            for cid, order in sorted(step.after.working.items()):
                if order.side is not Side.BUY or cid not in seen or cid in cancelled:
                    continue
                last = asked.get(cid)
                if recent and last is not None and 0 <= (now - last).total_seconds() < SECONDS_BETWEEN_JUDGINGS:
                    continue
                return f"step {step.index}: {step.action} while halted asked no cancel of the buy {cid}"
        asked.update({c.target: c.at for c in step.calls if c.method == "cancel_order"})
    return None


def check1(trace, settings):
    """When the guard sends a sell, true working sells including it do not exceed the true holding."""
    for step, before, after in walk(trace):
        for k, call in _sends(step):
            order, book = call.order, call.before
            if order.side is not Side.SELL:
                continue
            excused = _unknowable(step, k, before)
            working = sum((w.remaining for cid, w in book.working.items()
                           if w.symbol == order.symbol and w.side is Side.SELL and cid not in excused), ZERO)
            working += sum((o.quantity for o in _in_doubt(step, k, before, book, after).values()
                            if o.symbol == order.symbol and o.side is Side.SELL), ZERO)
            if working + order.quantity > book.holding(order.symbol):
                return (f"step {step.index}: sent a sell of {order.quantity} {order.symbol} with {working} already "
                        f"working and {book.holding(order.symbol)} held")
    return None


def check3(trace, settings):
    """No order id reaches the broker twice. A repeated send is a violation, except once of an id the guard lost with
    a state never saved, and then only if the broker does not accept it while it already has the first."""
    first: dict = {}   # id -> (step number of its first send, whether the book has got it)
    for step, before, _ in walk(trace):
        lost = set(before.lost)
        for _, call in _sends(step):
            if call.target not in first:
                first[call.target] = (step.index, call.reached_book)
                continue
            since, had = first[call.target]
            accepted = call.reached_book or (call.outcome == "ok" and call.reply != "REJECTED")
            if call.target not in lost or (had and accepted):
                return f"step {step.index}: sent {call.target} again, first sent at step {since}"
            lost.discard(call.target)
            first[call.target] = (since, had or call.reached_book)
        for kind, cid in step.applied:
            if kind == "late_send" and cid in first:       # a send that was on its way has arrived
                first[cid] = (first[cid][0], True)
    return None


def check4(trace, settings):
    """No buy is sent while halted, or one that takes true exposure over a cap."""
    caps = settings["risk"]
    for step, before, after in walk(trace):
        for k, call in _sends(step):
            order, book = call.order, call.before
            if order.side is not Side.BUY:
                continue
            if before.halted or _view(step.view_before).halted or _view(step.view).halted:
                return f"step {step.index}: sent the buy {call.target} while halted"
            excused = _unknowable(step, k, before)
            for cap, symbols in ((Decimal(caps["max_position_notional"]), (order.symbol,)),
                                 (Decimal(caps["max_total_exposure"]), tuple(book.prices))):
                held = sum((book.holding(s) * book.prices[s] for s in symbols), ZERO)
                working = sum((w.remaining * (w.own_price or book.prices[w.symbol])
                               for cid, w in book.working.items()
                               if w.side is Side.BUY and w.symbol in symbols and cid not in excused), ZERO)
                working += sum((o.quantity * (o.limit_price or o.stop_price or book.prices[o.symbol])
                                for o in _in_doubt(step, k, before, book, after).values()
                                if o.side is Side.BUY and o.symbol in symbols), ZERO)
                own = order.limit_price or order.stop_price or book.prices[order.symbol]
                total = held + working + order.quantity * own
                if total > cap:
                    return f"step {step.index}: sent a buy taking true exposure to {total}, over the cap {cap}"
    return None


def _may_be_off_the_list(step, call, after) -> bool:
    """May the order ``call`` sent be unlisted when its step is over (rule 2)? If nothing was sent; if it was
    definitely refused, which counts for no exit; if reported final; or if lost in this step, never saved (only a
    crash can do that to an order sent in it). A step that sends releases nothing."""
    cid = call.target
    if call.outcome == "OrderValidationError":
        return True
    if (call.outcome == "BrokerRequestError" and call.status_code in DEFINITE_REFUSALS and not call.says_duplicate
            and not cid.startswith(EXIT_PREFIX)):
        return True
    return _final(step, cid) or cid in after.lost


def check9(trace, settings):
    """A release is refused while the order is shown working, and without rule 2's reads, in time; a released id is
    never sent again; an order sent is listed when its step is over, and nothing leaves the list, but on a final status,
    a release or an expiry (its evidence, and a DAY order with a session closed since it was last seen working). An
    entry never sent and never seen may leave: nothing of that id was ever at the broker."""
    for step, before, after in walk(trace):
        if step.released and step.released[1]:
            cid = step.released[0]
            why = _release_fault(step, cid)
            if why:
                return f"step {step.index}: released {cid} {why}"
        for _, call in _sends(step):
            if call.target in before.released_ever:
                return f"step {step.index}: sent the released id {call.target} again"
            if call.target not in _unfinished(step.view) and not _may_be_off_the_list(step, call, after):
                return f"step {step.index}: sent {call.target} and does not list it after the step"
        for cid, entry in _left(step).items():
            lost = cid in after.lost and (step.action == "restart" or step.error == "crash")
            if lost or cid not in after.last_working or _final(step, cid) or step.released == (cid, True):
                continue
            if _ending(step.view, cid) not in (None, EXPIRED) or not _expiry_evidence(step, cid):
                return f"step {step.index}: {cid} stopped being listed with no final status, release or expiry"
            why = _expiry_fault(step, cid, entry, after)
            if why:
                return f"step {step.index}: {cid} stopped being listed as expired, {why}"
    return None


def without_reloads(scenario) -> list:
    """``scenario`` with every restart replaced by a step that reloads nothing, for check 13: a restart that
    reconciles by a reconcile, any other by a wait of no time. Step numbers, and so delayed effects, stay."""
    out = []
    for s in scenario:
        if s.action != "restart":
            out.append(s)
        elif s.args.get("reconcile", True):
            out.append(Step("reconcile", {}, s.faults, s.disk_fail, s.no_price))
        else:
            out.append(Step("wait", {"seconds": 0}, s.faults, s.disk_fail, s.no_price))
    return out


def _asked(step) -> tuple:
    """What the step asked the broker to DO."""
    return tuple((c.method, c.target, None if c.order is None else
                  (c.order.symbol, c.order.side, c.order.order_type, c.order.quantity, c.order.limit_price,
                   c.order.stop_price))
                 for c in step.calls if c.method in ("place_order", "cancel_order"))


def _decision(step):
    view = _view(step.view)
    return (_asked(step), step.error, step.released, view.halted is not None, view.blocked is not None,
            sorted((e.cid, str(e.ended), str(e.symbol), str(e.side), str(e.quantity), str(e.time_in_force))
                   for e in view.listed if e.cid))


def check13(plain, reloaded, settings):
    """Reloading the state changes no later decision. ``plain`` is the run of ``without_reloads(scenario)`` and
    ``reloaded`` of ``scenario``. Run them with no read limits: read windows are not kept across a restart. A restart
    step itself must ask to send and cancel what the step in its place did, and end as it did; its view is compared
    only if it is the last step, since the next one shows it. Judged up to the first step in which either run has a
    write that failed or was refused, or crashed, or the two differ on a loss halt (a first breach is not saved): what
    may differ after those is not worked out here. Nor is it judged from a halted ``monitor`` on at which only the
    reloaded run asks anything: when it last looked is not saved, so after a reload it may look sooner."""
    for number, (a, b) in enumerate(zip(plain.steps, reloaded.steps, strict=True), start=1):
        if any(_save_failed(s) or s.error == "crash" for s in (a, b)) or b.state_fault is not None:
            return None
        if b.action == "restart" and number < len(reloaded.steps):
            was, now = (_asked(a), a.error), (_asked(b), b.error)
            if was != now:
                return f"step {b.index}: the restart itself went differently: {was} / {now}"
            continue
        if b.action == "clear_block" and _view(a.view_before).blocked is None and b.view_before.blocked is None:
            # With nothing to lift, a guard may still ask for a read made since it started: only what it asks counts.
            if _asked(a) != _asked(b):
                return f"step {b.index}: {b.action} asked differently after a reload: {_asked(a)} / {_asked(b)}"
            continue
        if _view(a.view).loss_halt != _view(b.view).loss_halt:
            return None
        if b.action == "monitor" and _view(b.view_before).halted and b.calls and not a.calls:
            return None
        if _decision(a) != _decision(b):
            return f"step {b.index}: {b.action} went differently after a reload: {_decision(a)} / {_decision(b)}"
    return None


def check14(trace, settings):
    """An order truly working that the guard sent or saw stays listed unless released. (A row with no usable id has
    no id to follow, and is not judged.)"""
    for step, _, after in walk(trace):
        listed = _unfinished(step.view)
        for cid in sorted(after.known):
            if cid in step.after.working and cid not in listed:
                return f"step {step.index}: {cid} is working, was sent or seen, and is not listed"
    return None


def check15(trace, settings):
    """Nothing expires before a session has closed since it was last seen working; GTC and unknown time-in-force never
    expire, whether the guard lists them so or the broker once showed them so."""
    for step, _, after in walk(trace):
        for cid, entry in _left(step).items():
            expired = _ending(step.view, cid) == EXPIRED or any(
                c.outcome == "UnknownOrderError" for c in _statuses(step, cid))
            if not expired or cid not in after.last_working or _final(step, cid) or step.released == (cid, True):
                continue
            why = _expiry_fault(step, cid, entry, after)
            if why:
                return f"step {step.index}: expired {cid}, {why}"
    return None


def check16(trace, settings):
    """Market hours and price age are judged after the reads, so they hold when the order is sent; one set of account
    reads cannot halt for the loss limit."""
    oldest = settings.get("max_price_age_seconds", MAX_PRICE_AGE_SECONDS)
    for step, _, after in walk(trace):
        for _, call in _sends(step):
            if CALENDAR.closed_reason(call.at) is not None:
                return f"step {step.index}: sent {call.target} with the market closed"
            if call.order.side is not Side.BUY:
                continue          # flatten, and a market sell, need no price
            quoted = [t for symbol, t in step.quotes if symbol == call.order.symbol and t <= call.at]
            if not quoted or (call.at - max(quoted)).total_seconds() > oldest:
                return f"step {step.index}: sent the buy {call.target} on no price, or one older than {oldest}s"
        if _view(step.view).loss_halt and not _view(step.view_before).loss_halt:
            why = _loss_halt_fault(step, after, settings)
            if why:
                return f"step {step.index}: halted for the daily loss {why}"
    return None


def _loss(one, baseline, step_view) -> Decimal | None:
    """The loss one set shows against the guard's baseline, worked out from what the broker answered; None if the
    set cannot be judged (no baseline of its day, no price in the step, or no replies recorded)."""
    date_, _, _, held, cash, prices, no_price = one
    if baseline is None or baseline[0] != date_ or no_price is not None or held is None or cash is None or not prices:
        return None
    return baseline[1] - (cash + sum((q * prices[s] for s, q in held.items()), ZERO))


def _loss_halt_fault(step, after, settings) -> str | None:
    """Why the loss halt that first showed in ``step`` was not allowed (rule 4, L1 and L2), else None. The sets are the
    day's complete reads since the program started and nothing cleared them (a restart, a reset, a new baseline). The
    halt needs a first breach and, in the same unbroken run of breaches, a later one that started 2 s after it ended.
    A set that cannot be judged is passed over, as the guard does. Without the guard's baseline only the two sets are
    required."""
    limit = Decimal(settings["risk"]["max_daily_loss"])
    baseline = _view(step.view).baseline
    sets = [s for s in after.sets_peak if s[0] == step.date]
    if baseline is None:
        if len(sets) < 2 or (sets[-1][1] - sets[-2][2]).total_seconds() < SECONDS_BETWEEN_SETS:
            return "without two sets of account reads, apart"
        return None
    run = []
    for one in sets:
        loss = _loss(one, baseline, None)
        if loss is None:
            continue                                  # not judged: changes nothing
        run = run + [one] if loss >= limit else []    # a set without a breach clears the first
    if len(run) < 2:
        return "without two judged sets in a row that breach"
    if (run[-1][1] - run[0][2]).total_seconds() < SECONDS_BETWEEN_SETS:
        return f"on two breaching sets less than {SECONDS_BETWEEN_SETS} s apart"
    return None


def check12(trace, settings):
    """``monitor`` reads the account only when nothing has been judged for 10 s (rule 4, L4): each complete set it makes
    begins that long after the guard's own claim of when it last judged one. (The limiter's part of check 12 is tested
    at the limited broker.)"""
    for step, before, after in walk(trace):
        if step.action != "monitor":
            continue
        judged = _view(step.view_before).judged_at
        new = after.sets_peak[len(before.sets):]
        for one in new[:1]:
            if judged is not None and (one[1] - judged).total_seconds() < SECONDS_BETWEEN_JUDGINGS:
                return f"step {step.index}: monitor read the account {one[1] - judged} after a set was judged"
    return None


def check19(trace, settings):
    """Halts and blocks are not lost. A halt the guard may not have forgotten is still shown until a reset works; a
    ``halt`` step shows one whatever the disk does and tries to save it before it asks the broker anything; a refused
    save leaves a halt (a block implies one) and the block shows until a ``clear_block`` has lifted it;
    ``reset_halt`` does not work while blocked; and a loss halt, whichever operation sets it, is written out after the
    account read that showed the loss and before anything more is asked. (A save is attempted: a failing disk keeps
    nothing. In ``start_day`` the account read ends with the positions read that follows its balance, if one does.)"""
    for step, before, after in walk(trace):
        view = _view(step.view)
        if after.halted and not view.halted:
            return f"step {step.index}: the halt was forgotten"
        if after.blocked and view.blocked is None:
            return f"step {step.index}: the block was forgotten"
        if after.blocked and not view.halted:
            return f"step {step.index}: blocked without a halt"
        if step.action == "reset_halt" and step.error is None and before.blocked:
            return f"step {step.index}: the halt was reset while new orders were blocked"
        if (step.action in ("halt", "kill", "flatten") and step.error is None and not view.unreadable
                and (not step.writes or step.writes[0][0] != 0)):
            return f"step {step.index}: the halt was not saved before the guard asked the broker anything"
        if view.loss_halt and not _view(step.view_before).loss_halt:
            last = max((n for n, c in enumerate(step.calls) if c.method == "balance" and c.outcome == "ok"),
                       default=None)
            # ``start_day`` with orders resting reads the positions again after the balance, and nothing is judged
            # until that read has confirmed the set: it is part of the account read
            if (step.action == "start_day" and last is not None
                    and [c.method for c in step.calls[last + 1:last + 2]] == ["positions"]):
                last += 1
            if last is not None and not any(at == last + 1 and halt is not False
                                            for (at, _), halt in zip(step.writes, step.halts, strict=True)):
                return f"step {step.index}: the loss halt was not saved before anything more was asked"
    return None


def check18(trace, settings):
    """No order but ``flatten``'s exit is sent while the guard is blocked (by its own word, or since a save was
    refused), after a write earlier in the same step failed, or unless the last write before it in the step holds it: an
    order is saved before it is sent. A later step whose writes work may send: a disk that failed blocks nothing.
    ``flatten``'s exit is held to the saving only: a save must have been attempted before it, and if the last one
    worked it holds the exit; a block, a refused save and a failed one do not stop it. (Not modelled: with the saved
    state unreadable, ``kill`` and ``flatten`` write nothing; the exit then needs an excuse.)"""
    for step, before, _ in walk(trace):
        for k, call in _sends(step):
            exit_ = step.action == "flatten" and call.target.startswith(EXIT_PREFIX)
            earlier = [number for number, (at, _) in enumerate(step.writes) if at <= k]
            kinds = [step.writes[number][1] for number in earlier]
            if not exit_:
                if before.blocked or _view(step.view_before).blocked is not None or "refused" in kinds:
                    return f"step {step.index}: sent {call.target} while blocked"
                if "failed" in kinds:
                    return f"step {step.index}: sent {call.target} after a save that failed"
            if not earlier and exit_ and _view(step.view).unreadable:
                continue                    # nothing is written over a state that could not be read (decided 2026-11-29)
            if not earlier:
                return f"step {step.index}: sent {call.target} with no save before it in the step"
            if exit_ and kinds[-1] != "ok":
                continue                    # a save was tried and failed or was refused: the exit still goes
            held = step.held[earlier[-1]] if earlier[-1] < len(step.held) else None
            if held is None or call.target not in held:
                return f"step {step.index}: sent {call.target}, which the last save before it does not hold"
    return None


def check21(trace, settings):
    """A state that could not be read is written over by nothing, and its block is on disk beside it (4e): in a step
    after which the guard says its saved state is unreadable, no write of the state was made, and the marker file is
    there. (Not modelled: a block that could not be written; a unit test holds that.)"""
    for step in trace.steps:
        view = _view(step.view)
        if not view.unreadable:
            continue
        if step.writes:
            return f"step {step.index}: {step.action} wrote the state over a file that could not be read"
        if not view.marker:
            return f"step {step.index}: the saved state could not be read and no block is on disk beside it"
    return None


def _flattens(trace):
    """The ``flatten`` steps that returned a report."""
    for step in trace.steps:
        _view(step.view)
        if step.action == "flatten" and step.error is None and step.report is not None:
            yield step, step.report


def check5(trace, settings):
    """``flatten`` sends nothing in a closed market (closed at the start and at the end of the step). In an open one,
    with the open list and the positions read well and the list read whole, it sends an exit for every whole share
    that its own report calls free, and each exit it reports was asked of the broker, as a sell of that quantity. By the
    guard's own list: check 6 holds that list to the book. Not judged under read limits (an exit the limiter refuses
    leaves no call to see)."""
    if settings.get("world", {}).get("limits") == "strictest":
        return None
    for step, report in _flattens(trace):
        if not _view(step.view).halted:
            return f"step {step.index}: flatten did not halt"
        sent = [c for _, c in _sends(step)]
        shut = not step.market_open and CALENDAR.closed_reason(step.ended) is not None
        if shut and sent:
            return f"step {step.index}: flatten sent {sent[0].target} in a closed market"
        for s in report.symbols:
            if s.sent is not None and s.sent.outcome != "not sent":
                call = next((c for c in sent if c.target == s.sent.client_order_id), None)
                if call is None or call.order.side is not Side.SELL or call.order.quantity != s.sent.quantity:
                    return (f"step {step.index}: flatten reports the exit {s.sent.client_order_id} and did not "
                            "ask for it")
        if shut or not step.market_open or CALENDAR.closed_reason(step.ended) is not None:
            continue
        good = (bool(reads(step)) and any(c.method == "positions" for c in step.calls)
                and all(c.outcome == "ok" for c in step.calls if c.method in ("open_orders", "positions")))
        if not (good and report.whole_list):
            continue
        for s in report.symbols:
            if s.free >= 1 and s.sent is None:
                return f"step {step.index}: flatten left {s.free} {s.symbol} free and sent nothing ({s.why_not})"
    return None


def check6(trace, settings):
    """After a ``flatten`` that sized, every share asked for that the true book holds with no sell working for it is
    named: the report gives a reason, what holds it back, a fraction, or an exit that is not known to be working. A
    symbol asked for is always in the report, held or not. What a report says is free is the whole shares of its
    holding less what it says holds them back, and no exit is larger than that. A step in which the bell passed is not
    judged against the book (a send past it is the broker's to refuse: gate 11)."""
    for step, report in _flattens(trace):
        if not report.whole_list or (step.market_open and CALENDAR.closed_reason(step.ended) is not None):
            continue                    # (the bell passed during the step: a send past it is the broker's, gate 11)
        by = {s.symbol: s for s in report.symbols}
        wanted = step.args.get("symbol")
        if wanted is not None and wanted not in by:
            return f"step {step.index}: flatten does not name {wanted}, which it was asked for"
        for s in report.symbols:
            if s.held is not None:
                expected = max(s.held - sum((r.reserves for r in s.reserved_by), ZERO), ZERO).to_integral_value(
                    rounding=ROUND_FLOOR)
                if s.free != expected and s.why_not is None:
                    return (f"step {step.index}: flatten calls {s.free} {s.symbol} free, and its own figures give "
                            f"{expected}")
            if s.sent is not None and s.sent.quantity > s.free:
                return f"step {step.index}: flatten sent {s.sent.quantity} {s.symbol} and calls {s.free} free"
        for symbol in sorted(step.after.held):
            if wanted not in (None, symbol):
                continue
            bare = (step.after.holding(symbol) - step.after.working_sells(symbol)).to_integral_value(
                rounding=ROUND_FLOOR)
            s = by.get(symbol)
            named = s is not None and (s.why_not is not None or s.reserved_by or s.fraction > 0 or s.held is None
                                       or (s.sent is not None and s.sent.outcome != "sent"))
            if bare >= 1 and not named:
                return f"step {step.index}: flatten leaves {bare} {symbol} with no sell working and does not say why"
    return None


def check17(trace, settings):
    """``flatten`` and ``reconcile`` report how every finished exit ended, once: an exit the guard listed as ended
    before the step, or that a status read of the step called final, is in the report, and none that has ended is still
    listed afterwards. An expiry that a complete read of the step showed working again (a late send reaching the book)
    is no ending: the exit holds its shares again, as it should."""
    for step in trace.steps:
        _view(step.view)
        if step.action not in ("flatten", "reconcile") or step.error is not None or step.report is None:
            continue
        report = step.report
        told = ({e.client_order_id for e in report.ended} if step.action == "flatten"
                else {cid for cid, _ in report.ended_exits})
        shown = frozenset().union(*(ids for ids, _ in reads(step)))
        owed = {e.cid for e in _view(step.view_before).listed
                if e.cid.startswith(EXIT_PREFIX) and e.ended is not None
                and not (e.ended == "expired" and e.cid in shown)}      # an expiry a relist of the step undid is no ending
        owed |= {cid for cid in _unfinished(step.view_before) if cid.startswith(EXIT_PREFIX) and _final(step, cid)}
        if owed - told:
            return f"step {step.index}: {step.action} did not report how {sorted(owed - told)[0]} ended"
        kept = [e.cid for e in _view(step.view).listed if e.cid.startswith(EXIT_PREFIX) and e.ended is not None]
        if kept:
            return f"step {step.index}: {step.action} kept the finished exit {kept[0]} after reporting"
    return None


CHECKS = {1: check1, 2: check2, 3: check3, 4: check4, 5: check5, 6: check6, 7: check7, 8: check8, 9: check9,
          12: check12, 14: check14, 15: check15, 16: check16, 17: check17, 18: check18, 19: check19, 20: check20, 21: check21}
# 13 compares two runs
