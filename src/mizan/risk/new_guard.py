"""The risk guard: the second design, which replaced the first (``docs/RISK-GUARD.md``; ``docs/IMPLEMENTATION.md``, pieces
6f to 6h).

HERE: start-up and loading, the block, a halt that a refused save implies, rule 3 and the send path of an ordinary
order, rule 4 (an order is sized only from fresh reads, in the plan's order: the open list; the status of listed orders
the list does not show; the positions; the balance, for a buy), the checks that follow the reads (hours, price age,
size, price sanity, buying power, the exposure caps, the shares left), ``reconcile``, ``release``, ``clear_block``,
``start_day``, ``halt``/``reset_halt``, ``cancel_order`` and the public reads. It sits on ONE ``GuardState`` for its
whole life and on a ``LimitedBroker`` (so every request is limited and counted), and it holds one lock over every
operation, so an open-list read and the recording of its reply are never split by a send.

The daily-loss limit (6h, plan rule 4, L1 to L5): every complete set of account reads, positions then balance, whoever
made it (a buy's sizing, a sell's, ``account_state`` or ``monitor``), judges the loss. A breach refuses the buy that
read it. Two judged sets in a row that breach, the second starting at least 2 s after the first ended, set the halt; a
set without a breach, a new day or a new baseline clears the first, and a set that cannot be judged (no baseline of
today, a price missing or old) changes nothing. The first breach is not saved. Nobody starts a set unless both places
are free (L3); ``monitor`` reads the account only when nothing has been judged for 10 s (L4), and tries at most once in
10 s; a sell reads the balance
too in the first case, if it fits, and goes ahead if that read fails (L5). A buy goes out only if its own set was judged
"ok". The price function is asked once per symbol in an operation, and the loss and the sizing use that one answer.

Position rows (design choices): a share listed in more than one row stops every buy, the loss judge and the
baseline (2026-12-05; whether it is one holding told twice is not known), while the public reads return every row; a
sell may use only the LARGEST single row, never more than the sum (2026-12-04). A row with no symbol is a failed
read. A row of unusable quantity stops sells of that share, every buy and every whole-account read
(``account_state``, ``monitor``, ``start_day``), not sells of other shares, which then go out unjudged. A negative
quantity stops buys.

``start_day``: a fill between its two account reads would make the baseline wrong for the whole day, so while any
order is working or unconfirmed it reads the positions again after the balance and takes the baseline only if the
shares held are the same (2026-12-05).

Resting buys while halted (4b): ``halt``, ``reconcile``, ``monitor`` and the end of an order or of a ``monitor`` look
in which the halt first appeared ask a cancel of every buy the open list shows or the guard lists, hand ones included.
Never of a sell (D-A), nor of an order whose side cannot be read or was told two ways; one with no usable id is named,
to be cancelled by hand. The constructor cancels nothing: a program that starts halted calls ``reconcile``, and A
RUNNING PROGRAM MUST CALL ``monitor`` ON A TIMER, or a cancel that failed is never asked again.

``kill`` (4c) halts, asks a cancel of EVERY order the open list shows or the guard lists, sells and hand orders
included (buys first), and only then reads each one's status, once. It returns what became of each; it raises for
nothing that is an ``Exception``. While it waits for the lock or runs, the other operations give way (the stop flag):
a buy not yet sent is refused, status reads stop (the order counts), ``release`` is refused and ``monitor`` returns at
once. It stops nothing outside this program, and a request that hangs still holds the lock.

``flatten`` (4d): halts and saves first, cancels the buys, then sells what no sell holds back, one market DAY sell
for each share held. When the saved state cannot be read (4e) the guard writes the block marker beside it and
``kill`` and ``flatten`` still run from Webull, writing nothing over the file.
NOT SAFE FOR REAL ORDERS YET: nothing outside this program can call ``kill`` or ``flatten`` (no stop file).
The replay uses this module (``use_guard``, the default since 4f), with ``write_state=False``.

What it promises:

- Every ordinary order is listed and SAVED before it is sent. If the save fails, or any earlier save in the same
  operation failed, nothing is sent. A refused save (the state could not be written out and loaded back) blocks new
  orders at once and at every later start, and sets a halt if there is none. ``clear_block`` is the way out.
- No recorded id is ever sent again (rule 3). A repeated call asks the broker for the status, or says the outcome is
  unknown; it never resends. A released id answers PENDING, unread.
- A state file that cannot be read is NEVER written over. The guard then starts blocked and halted in memory only.
  The folder of the state file is made at setup, never by the guard: a missing folder is not a fresh start.
- A save that fails never stops a risk-reducing action; it is noted and the action goes on. Nor does a clock that
  fails, in whatever way.
- A halt is saved as soon as it is set, before anything more is asked of the broker.
- Nothing stops the cancelling of buys part way: a read, a cancel, a save or a clock that fails is said and the rest
  goes on. It never replaces the result or the error of the order it follows.
- Of an open list that fails part way, the orders read are listed if new, and nothing already listed changes; nothing
  is judged or sized from it.
- It never decides that an order it sent did not arrive (D-B): such an order stays listed until the broker, the
  operator (``release``) or expiry says otherwise.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

from mizan.brokers.base import (
    AccountState,
    Balance,
    Broker,
    BrokerRequestError,
    OpenOrder,
    OrderEvent,
    OrderRequest,
    OrderStatus,
    OrderType,
    OrderValidationError,
    Position,
    ReadOnlyBrokerError,
    Side,
    UnknownOrderError,
)
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import Call, Caller, LimiterError, RateLimited
from mizan.risk.config import DEFINITE_REFUSALS, Quote, RiskConfig
from mizan.risk.order_list import (
    EXIT_PREFIX,
    FINAL,
    MOST_SHARES,
    NO_SUCH_ORDER,
    Ending,
    Entry,
    ReadMark,
    ReleaseRefused,
    StatusAnswer,
    answers,
)
from mizan.risk.session import NY
from mizan.risk.state import (
    SAVED_CALLS,
    BlockChanged,
    GuardState,
    StateRefused,
    block_reason,
    block_snapshot,
    check_state,
    lift_block,
    load_state,
    save_state,
    write_block,
)

ZERO = Decimal(0)
DEFAULT_STATUS_SECONDS = 20.0  # one deadline for the status reads of one operation (rule 4)
SECONDS_BETWEEN_SETS = 2.0     # rule 4, L2: the second breaching set starts this long after the first ended
MOST_MONEY = Decimal(10) ** 15  # a cash figure beyond this, either way, is a fault of the read
KILLING = "kill is running"
NOT_HELD = "not held"
FLATTEN_NEXT_STEP = (
    "sent is not sold: run flatten again, or reconcile, to read how each exit ended. A sell that holds shares back is "
    "cancelled by you (cancel_order or kill) and flatten run again. An unconfirmed order: check Webull, then release "
    "it. A buy still listed: run again, a late fill is not sold")
ASKING_NEXT_STEP = ("what was asked for was not usable (see problems) and nothing was sold for it: run flatten again with "
                    "plain symbols, or flatten() for every share held")
KILL_NEXT_STEP = ("check Webull. Calling kill() again cancels every sell working at that moment, including one placed "
                  "since; cancel_order(id) cancels one; halt() cancels only buys")


class NothingSized(Exception):
    """A read that rule 4 needs failed or was refused: the order is not judged, nothing is sent, no id is burned."""


class NotWritten(OSError):
    """The saved state could not be read at start, so nothing is ever written over it."""


class UnusableRead(ValueError):
    """An account read answered with figures that cannot be counted with: it is taken for a failed read."""


class SharesMoved(RuntimeError):
    """The two positions reads around a balance differ: something filled in between, so the three do not go together."""


def _text(value: object) -> bool:
    """Is it text that can be saved? Not blank, and no half of a surrogate pair (JSON would read it back changed)."""
    if not (isinstance(value, str) and value.strip()):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _figure(value: object, most: Decimal) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and abs(value) <= most


def _checked_positions(positions, selling: str | None = None) -> tuple[tuple[Position, ...], tuple[str, ...]]:
    """The usable rows, and the symbols of the rows left out. A row with no symbol could be any share: the read has
    failed. So it has for a row of unusable quantity, unless it is a sell of ANOTHER share (``selling``) that asks."""
    good, left_out = [], []
    for p in positions:
        if not (isinstance(p.symbol, str) and p.symbol):
            raise UnusableRead(f"unusable position row: {p!r}"[:200])
        if _figure(p.quantity, MOST_SHARES):
            good.append(p)
        elif selling is None or p.symbol == selling:
            raise UnusableRead(f"unusable position row: {p!r}"[:200])
        else:
            left_out.append(p.symbol)
    return tuple(good), tuple(left_out)


def _checked_balance(balance: Balance) -> Balance:
    if not (_figure(balance.cash, MOST_MONEY) and _figure(balance.buying_power, MOST_MONEY)):
        raise UnusableRead(f"unusable balance: {balance!r}"[:200])
    return balance


def _twice(positions: tuple[Position, ...]) -> tuple[str, ...]:
    """The symbols that have more than one row. Whether that is one holding told twice or two is not known, so such a
    set buys nothing, judges no loss and gives no baseline (decided 2026-12-05; gate 11)."""
    seen, twice = set(), set()
    for p in positions:
        (twice if p.symbol in seen else seen).add(p.symbol)
    return tuple(sorted(twice))


def _shares(positions: tuple[Position, ...]) -> list[tuple[str, Decimal]]:
    """The rows that hold something, in an order that two reads can be compared in."""
    return sorted((p.symbol, p.quantity) for p in positions if p.quantity != 0)


def _sellable_rows(positions: tuple[Position, ...], symbol: str) -> Decimal:
    """What a sell may be measured against: the largest single row of the share, never more than the sum of its rows.
    Two rows may be one holding reported twice."""
    rows = [p.quantity for p in positions if p.symbol == symbol]
    return max(min(max(rows, default=ZERO), sum(rows, ZERO)), ZERO)


@dataclass(frozen=True)
class ReconcileReport:
    unconfirmed: tuple[str, ...]                    # still listed, shown by no read: "check Webull, then release it"
    ended_exits: tuple[tuple[str, Ending], ...]     # how finished exits ended, reported once
    problems: tuple[str, ...]                       # reads that failed (those orders still count) and cancels
    saved: bool
    cancel_asked: tuple[str, ...] = ()              # while halted: the buys a cancel was asked for


@dataclass(frozen=True)
class MonitorReport:
    """What ``monitor`` did. It never raises for a broker error: it says what it could not do."""

    judged: bool                  # a complete set of account reads was judged now
    verdict: str | None           # "ok", "breach", or None (nothing judged)
    halted: str | None            # the halt, if there is one
    problems: tuple[str, ...]     # why it did not look, read, judge or cancel
    cancel_asked: tuple[str, ...] = ()   # while halted: the buys a cancel was asked for in this look
    still_listed: tuple[str, ...] = ()   # while halted: the buys still counted after it: asked, not confirmed


@dataclass(frozen=True)
class BuyCancels:
    """What one round of cancelling the buys did."""

    asked: tuple[str, ...]
    replies: tuple[OrderEvent, ...]     # of the cancels the broker answered: an answer is not a confirmation
    problems: tuple[str, ...]


@dataclass(frozen=True)
class KilledOrder:
    """One order ``kill`` dealt with, as it was last seen BEFORE the cancel, and what became of it."""

    client_order_id: str              # "": no usable id (or a second row under one): cancel it by hand
    symbol: str | None
    side: Side | None
    order_type: OrderType
    quantity: Decimal | None          # still working as last seen (as sent, if never seen)
    limit_price: Decimal | None
    stop_price: Decimal | None
    # "cancelled", "filled", "rejected" (what the status read said); "working" (it said so); "expired";
    # "unconfirmed" (no status was read, or the broker knows no such order); "by hand" (no usable id)
    outcome: str
    cancelled_at_most: Decimal | None = None   # of a cancelled one: not more than this was cancelled
    filled: Decimal | None = None              # as the status read stated it
    problem: str | None = None                 # why the cancel or the status read failed


@dataclass(frozen=True)
class KillReport:
    orders: tuple[KilledOrder, ...]
    whole_list: bool                  # False: an order the broker did not show here may still be working
    halted: str
    saved: bool                       # the state, the halt with it, is on disk
    blocked: str | None               # why new orders are blocked, if they are
    problems: tuple[str, ...]

    @property
    def reenter(self) -> tuple[KilledOrder, ...]:
        """The sells CONFIRMED cancelled: what may be entered again by hand. Of any other, it is not known."""
        return tuple(o for o in self.orders if o.side is Side.SELL and o.outcome == "cancelled")

    @property
    def next_step(self) -> str | None:
        """What to do if something is not known to be finished. None: everything it saw is."""
        done = ("cancelled", "filled", "rejected", "expired")
        if self.whole_list and all(o.outcome in done for o in self.orders):
            return None
        return KILL_NEXT_STEP


@dataclass(frozen=True)
class Reserver:
    """A sell that holds back shares of a symbol, as ``flatten`` found it."""

    client_order_id: str              # "": no usable id (cancel it by hand)
    order_type: OrderType
    quantity: Decimal | None          # still working as last seen; None: cannot be read
    limit_price: Decimal | None
    stop_price: Decimal | None
    reserves: Decimal                 # the shares it holds back
    state: str                        # "working" (this operation's open list shows it) or "unconfirmed"
    next_step: str


@dataclass(frozen=True)
class SentExit:
    """One exit ``flatten`` sent. A reply is not a sale: ``reconcile`` or the next ``flatten`` reads how it ended."""

    client_order_id: str
    quantity: Decimal
    outcome: str                      # "sent" (the broker accepted it), "refused" (it said no) or "unknown" (no usable
    #                                   reply: it may be working), or "not sent" (it never left: nothing is listed)
    status: str | None = None         # the broker's status for it, as the reply gave it
    message: str | None = None


@dataclass(frozen=True)
class FlattenSymbol:
    symbol: str
    held: Decimal | None              # what the position rows say (their largest row if listed twice); None: unreadable
    free: Decimal                     # whole shares no sell of the list reserves
    sent: SentExit | None
    why_not: str | None               # why no exit was sent (None: one was)
    reserved_by: tuple[Reserver, ...]
    fraction: Decimal                 # the remainder under one share: never sold
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FinishedExit:
    """How an exit of an earlier call ended. It can be an EARLIER exit's ending when the id was reused after lost
    state: always read it beside the holding."""

    client_order_id: str
    symbol: str | None
    status: str | None                # None: it expired and no read said how it ended
    filled: Decimal | None
    sent_quantity: Decimal | None
    refused_by_broker: bool
    differs: bool                     # the stated fill is not the quantity sent


@dataclass(frozen=True)
class FlattenReport:
    symbols: tuple[FlattenSymbol, ...]
    ended: tuple[FinishedExit, ...]
    buy_cancels: tuple[str, ...]      # the buys a cancel was asked for
    buys_unconfirmed: tuple[str, ...]  # buys still listed after it: "run again: a late fill is not sold"
    whole_list: bool                  # False: nothing was sized
    halted: str
    saved: bool
    blocked: str | None
    problems: tuple[str, ...]
    bad_asking: tuple[str, ...] = ()  # what was wrong with ``symbols`` (no symbol, an entry that is none, no list)

    @property
    def next_step(self) -> str | None:
        """What to do now. None only when nothing was left to do: the list was read whole, no buy is unconfirmed, no
        symbol asked for was held, and what was asked for was usable (4g review, finding 7: an asking that was no
        symbol and no list of them is not "finished"). A sent exit is not a sale."""
        done = self.whole_list and not self.buys_unconfirmed and all(s.why_not == NOT_HELD for s in self.symbols)
        if not self.bad_asking:
            return None if done else FLATTEN_NEXT_STEP
        return ASKING_NEXT_STEP if done else f"{ASKING_NEXT_STEP}. {FLATTEN_NEXT_STEP}"


_SYMBOL_ASKED = re.compile(r"[A-Z][A-Z.\-]*")      # capitals, a dot or dash allowed ("BRK.B"); "NVDA,AAPL" is none


def _asked(symbols: object) -> tuple[set[str] | None, list[str]]:
    """The symbols ``flatten`` was asked for, and what is wrong with the asking. None: every share held. Each one is
    trimmed and put in capitals (a symbol is plain capitals); anything else is named and not sold, and an asking that is
    no symbol and no list of them asks for nothing. This never raises: a halt that was saved is not undone by a typo."""
    if symbols is None:
        return None, []
    problems: list[str] = []
    try:
        items = [symbols] if isinstance(symbols, str) else list(symbols)  # type: ignore[call-overload]
    except Exception:  # noqa: BLE001  (not iterable, or an iterable that fails)
        return set(), [f"symbols must be a symbol or a list of symbols, not a {type(symbols).__name__}: no share was "
                       "asked for, so none is sold"]
    wanted = set()
    for item in items:
        if isinstance(item, str) and _SYMBOL_ASKED.fullmatch(item.strip().upper()):
            wanted.add(item.strip().upper())
        else:
            problems.append(f"{item!r:.40} is not a symbol: it is not sold")
    if not wanted:
        problems.append("no symbol was given: none is sold (leave symbols out to sell every share held)")
    return wanted, problems


def _word(value: object) -> str | None:
    """``value`` if it is text that is not blank (an id or a symbol a row gave), else None."""
    return value if isinstance(value, str) and value.strip() else None


def _seen_as(row: OpenOrder | None, entry: Entry | None) -> dict:
    """The fields ``kill`` reports of an order: what this read's row gives, else what the list holds."""
    out = {}
    for name, usable in (("symbol", lambda v: _word(v) is not None),
                         ("side", lambda v: isinstance(v, Side)),
                         ("order_type", lambda v: isinstance(v, OrderType) and v is not OrderType.OTHER),
                         ("quantity", lambda v: _figure(v, MOST_SHARES) and v > 0),
                         ("limit_price", lambda v: _figure(v, MOST_SHARES) and v > 0),
                         ("stop_price", lambda v: _figure(v, MOST_SHARES) and v > 0)):
        value = getattr(row, name, None)
        out[name] = value if usable(value) else getattr(entry, name, None)
    if out["order_type"] is None:
        out["order_type"] = OrderType.OTHER
    if entry is not None and entry.side_disputed:
        out["side"] = None
    return out


def _cancelled_at_most(entry: Entry | None, seen: dict, filled: Decimal | None) -> Decimal | None:
    """Not more than this was cancelled. Of Mizan's own order: what was sent less the stated fill, and no more than
    was last seen working (a larger figure seen means it was raised at the broker: that figure). Of any other: what was
    last seen working, since no total is known."""
    working, sent = seen["quantity"], None if entry is None else entry.sent_quantity
    if sent is None or (working is not None and working > sent):
        return working
    left = max(sent - (filled or ZERO), ZERO)
    return left if working is None else min(left, working)


def _not_sent(e: Exception) -> bool:
    """Does this failure PROVE the order never reached the book? Timeouts, 5xx, 408, 409 and anything that mentions a
    duplicate id do not."""
    if isinstance(e, (LimiterError, ReadOnlyBrokerError, OrderValidationError)):
        return True
    return (isinstance(e, BrokerRequestError) and e.status in DEFINITE_REFUSALS
            and "DUPLICATE" not in f"{e.code} {e.message}".upper())


def _fingerprint(o: OrderRequest) -> str:
    text = json.dumps([o.symbol, o.side.value, o.order_type.value, str(o.quantity), str(o.limit_price),
                       str(o.stop_price), str(o.est_price), o.client_order_id])
    return hashlib.sha256(text.encode()).hexdigest()


def _cancels_buys_if_it_halts(method):
    """A public operation that can set the halt (a loss met by a read, a refused save, a marker found on disk): if there
    was no halt when it began and there is one when it ends, the resting buys are cancelled at its end, whatever it
    returns or raises (4c review, finding 3). Not for ``halt``, ``kill``, ``monitor`` or ``reconcile``: each of those
    cancels the buys itself."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            before = self._state.halted
            try:
                return method(self, *args, **kwargs)
            finally:
                self._after_a_halt(before)       # never raises: it cannot replace what the operation returned or raised
    return wrapper


class NewGuard(Broker):
    SIZES_ORDERS = True             # rule 4 and the loss judge are built; the exits (``flatten``): step 4

    def __init__(self, inner: LimitedBroker, config: RiskConfig, clock, price_fn, state_path,
                 *, status_seconds: float = DEFAULT_STATUS_SECONDS, write_state: bool = True) -> None:
        """``write_state=False`` is for the replay only: each save is CHECKED (written out and loaded back) and not
        written, so a replay is not slowed by the disk. Nothing else changes."""
        if not isinstance(inner, LimitedBroker):
            raise TypeError("the guard needs a LimitedBroker, so that every request is limited and counted")
        self._inner, self._cfg, self._clock, self._price_fn = inner, config, clock, price_fn
        self._limiter, self._status_seconds = inner.limiter, status_seconds
        self._path = Path(state_path)
        self._write_state = write_state
        self._lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._stoppers = 0                  # calls of ``kill`` waiting for the lock or running: the stop flag
        self._unreadable: str | None = None
        self._save_failed = False           # a save has failed in the operation now running
        self._refusals = 0                  # saves refused so far: a block is not lifted by an operation that saw one
        self._first_breach: tuple | None = None    # (date, when the set ended): never saved (L2)
        self._last_judged: datetime | None = None  # when a set last ended that could be judged (L4, L5)
        self._monitor_tried: datetime | None = None  # when monitor last set out to read the account: never saved
        self._noted: tuple | None = None    # the blocks beside the state as ``block_note`` last showed them: never saved
        self._halted_looked: datetime | None = None  # when monitor last looked for buys while halted: never saved
        self._halted_problems: tuple[str, ...] = ()  # ...and what that look could not do
        self.notes: list[str] = []          # what the operator should be told; never the monitor's risk_log
        self.refusals: list[tuple[str, tuple[str, ...]]] = []
        self._state = self._start()

    # ---------------- start-up ----------------
    def _start(self) -> GuardState:
        now = self._now()
        try:
            state = load_state(self._path, now) or GuardState()      # a missing folder raises
        except Exception as e:  # noqa: BLE001  (whatever is wrong with the file, it is NOT a fresh start)
            self._unreadable = f"{type(e).__name__}: {e}"[:500]
            state = GuardState(blocked=f"the saved state cannot be read ({self._unreadable}); nothing will be "
                                       "written over it, so this program holds no record of earlier orders")
            self.notes.append(state.blocked)
            write_block(self._path, state)    # the file is not touched; the marker keeps the halt for the next start
        for call in SAVED_CALLS:
            try:
                self._limiter.restore(call, state.requests.get(call, ()))
            except ValueError as e:
                self.notes.append(f"earlier {call.value} times not restored ({e})")
        self._state = state
        if state.blocked is not None:
            self._halt_for_block()
        self._save_quietly()        # the load stamps a send still in flight; a refused halt was set above
        return state

    # ---------------- what it says of itself ----------------
    @property
    def halted(self) -> str | None:
        return self._state.halted

    @property
    def blocked(self) -> str | None:
        return self._state.blocked

    @property
    def baseline(self) -> tuple | None:
        return self._state.baseline

    @property
    def last_judged(self) -> datetime | None:
        return self._last_judged

    def entries(self) -> tuple[Entry, ...]:
        with self._lock:
            return self._state.orders.entries()

    def block_note(self) -> str | None:
        """Why new orders are blocked, with what the operator must know about the marker. What it shows of the blocks
        beside the state is what ``clear_block`` then lifts: one written or changed since is not lifted
        (``BlockChanged``) until it has been looked at again (4g review, finding 6)."""
        return self._block_note(remember=True)

    def _block_note(self, *, remember: bool = False) -> str | None:
        with self._lock:
            st = self._state
            looked = None
            if remember:
                try:
                    looked = block_snapshot(self._path)
                except OSError:
                    pass                      # a folder that cannot be listed: nothing is kept, clear_block will say
                self._noted = looked
            if st.blocked is None:
                return None
            more = (f"; the block is NOT on disk and will not survive a restart ({st.marker_error})"
                    if st.marker_error else "")
            if self._unreadable is not None and not st.marker_error:
                more = "; the block, and with it the halt, is on disk beside the file, which was not touched"
            for name, text in looked or ():
                first = (text.strip().splitlines() or [""])[0]
                if first != st.blocked:       # the file says something else than the guard's memory does
                    more += f"; {name} says: {first[:200]}"
            return st.blocked + more

    # ---------------- saving ----------------
    def _now(self) -> datetime:
        """The time, or ``ValueError``, however the clock fails: everything that goes on past a bad clock catches
        that."""
        try:
            now = self._clock()
            usable = isinstance(now, datetime) and now.utcoffset() is not None
        except MemoryError:
            raise
        except Exception as e:
            raise ValueError(f"the clock failed ({type(e).__name__}: {e})") from e
        if not usable:
            raise ValueError(f"the clock gave {now!r}: a time with a UTC offset is needed")
        return now

    def _save(self) -> None:
        """Write the state, or raise: ``StateRefused`` (it could not be written out and loaded back; the block is set),
        another ``OSError`` (the disk, or ``NotWritten``), ``ValueError`` (a bad clock) or ``MemoryError``."""
        if self._unreadable is not None:
            if self._state.marker_error is not None:      # the block is not on disk yet: try again
                write_block(self._path, self._state)
            raise NotWritten(f"the saved state could not be read ({self._unreadable}): nothing is written over it")
        st = self._state
        now = self._now()
        try:
            for call in SAVED_CALLS:           # the limiter reads a clock of its own here
                st.requests[call] = self._limiter.made(call)
        except MemoryError:
            raise
        except Exception as e:
            raise ValueError(f"the clock failed ({type(e).__name__}: {e})") from e
        try:
            if self._write_state:
                save_state(self._path, st, now)
            else:
                check_state(st, now)
        except StateRefused:
            self._refusals += 1
            raise

    def _save_quietly(self) -> bool:
        """For everything that must go on whatever the disk does. A refused save sets the halt that goes with a
        block."""
        try:
            self._save()
            return True
        except (OSError, ValueError, MemoryError) as e:
            self._save_failed = True
            if isinstance(e, StateRefused):
                self._halt_for_block()
            return False

    def _halt_for_block(self) -> None:
        """Block implies halt, so nothing new is bought; saved at once. Buys that rest are cancelled at the end of the
        public operation that met the halt (``_cancels_buys_if_it_halts``), or by ``monitor``."""
        st = self._state
        if st.halted is None and st.blocked is not None:
            st.halted = f"blocked: {st.blocked}"[:500]
            try:
                self._save()
            except (OSError, ValueError, MemoryError):
                pass  # a refusal sets nothing new here; the marker is what the next start finds

    def _blocked_now(self) -> str | None:
        """Is the guard blocked? The marker beside the state is looked at again, and a block found there is only ever
        added: another process may have written it."""
        st = self._state
        try:
            found = block_reason(self._path)
        except OSError as e:
            found = f"the block cannot be checked ({e!r})"
        if found is not None and st.blocked is None:
            st.blocked = found
            self._halt_for_block()
        return st.blocked

    # ---------------- the stop flag ----------------
    @contextmanager
    def _interrupting(self) -> Iterator[None]:
        """Raise the stop flag, before the lock is asked for, so that whoever holds the lock gives way."""
        with self._stop_lock:
            self._stoppers += 1
        try:
            yield
        finally:
            with self._stop_lock:
                self._stoppers -= 1

    def _interrupted(self) -> bool:
        return self._stoppers > 0

    # ---------------- reads ----------------
    # Whoever helps an operation asks as that operation's caller, so none of these has a default: an inner ``asking``
    # replaces the outer one, and a helper that chose for itself would take ``kill`` out of ``EMERGENCY``.
    def _read_list(self, caller: Caller) -> tuple[list[OpenOrder], Exception | None]:
        """Ask the broker for the open list, record what came, save. Returns the rows, and why they are not the whole
        list (None: they are). A whole list is a read; of one that failed part way only the ids not known yet are
        listed (decided 2026-12-05). The lock is held from before the request until the reply is recorded: no send
        comes between them."""
        with self._lock:
            with self._limiter.asking(caller):
                rows, error = self._inner.open_orders_partial()
            if error is not None and not rows:
                return rows, error            # nothing came: nothing to record
            try:
                now = self._now()
            except ValueError as e:           # nothing can be recorded; the rows still serve to cancel by
                return rows, error or e
            if error is None:
                self._state.orders.seen(rows, now)
            else:
                self._state.orders.glimpsed(rows, now)
            for row in rows:                  # an id recorded as refused that the broker lists was not refused
                cid = row.client_order_id
                rec = self._state.ids.get(cid) if isinstance(cid, str) else None
                if rec is not None and rec["reject"] is not None:
                    self.notes.append(f"{cid}: recorded as refused ({rec['reject']}), yet the broker lists it"[:600])
                    rec["reject"] = None
            self._save_quietly()
            return rows, error

    def _read_open(self, caller: Caller) -> list[OpenOrder]:
        """The whole open list, or why there is none: nothing is judged or sized from a part of it."""
        rows, error = self._read_list(caller)
        if error is not None:
            raise error
        return rows

    def _cancel(self, client_order_id: str, *, caller: Caller) -> OrderEvent:
        """One cancel request, recorded as asked and saved whatever comes of it. It removes nothing. A broker's error
        goes to the caller. The lock is held."""
        try:
            self._state.orders.cancel_asked(client_order_id, self._now())
        except Exception as e:  # noqa: BLE001  (a cancel reduces risk: a bad clock must not stop it)
            self.notes.append(f"{client_order_id}: the clock failed ({e}); the cancel is sent all the same")
        try:
            with self._limiter.asking(caller):
                return self._inner.cancel_order(client_order_id)
        finally:
            self._save_quietly()

    def _read_to_cancel(self, caller: Caller) -> tuple[list[OpenOrder], Exception | None]:
        """``_read_list``, which never raises here."""
        try:
            return self._read_list(caller)
        except Exception as e:  # noqa: BLE001  (a reply that cannot be recorded: the listed buys are still cancelled)
            return [], e

    def _cancel_buys(self, caller: Caller, *, read: tuple | None = None, since: datetime | None = None) -> BuyCancels:
        """Ask a cancel of every buy the open list shows or the guard lists, and of nothing else (D-A: never a sell,
        never an order whose side cannot be read). Nothing waits and nothing stops it. ``read`` is an open read this
        operation has just made, as (rows, error); else one is made. ``since`` (``monitor``'s time) leaves alone an
        order whose cancel was asked less than 10 s before it. The lock is held."""
        rows, error = self._read_to_cancel(caller) if read is None else read
        problems: list[str] = []
        if error is not None:
            problems.append(f"the open list could not be read whole ({type(error).__name__}: {error}): a buy it did "
                            "not show may rest"[:300])
        orders = self._state.orders
        buys, never, unsure = set(), set(), set()
        for entry in orders.counting():
            cid = entry.client_order_id
            if entry.side is Side.BUY:
                buys.add(cid)
            elif entry.side is Side.SELL:
                never.add(cid)
            else:
                unsure.add(cid)
                if entry.side_disputed:
                    never.add(cid)
        for row in rows:
            cid = row.client_order_id
            cid = cid if isinstance(cid, str) and cid.strip() else ""
            if row.side is Side.BUY:
                buys.add(cid)
            elif row.side is Side.SELL:
                never.add(cid)
        if "" in buys:
            problems.append("a buy with no usable id is listed: cancel it by hand")
        for cid in sorted((unsure - buys) | (buys & never - {""})):
            problems.append(f"{cid or '(no id)'}: its side cannot be told, so it is not cancelled: check Webull")
        asked: list[str] = []
        replies: list[OrderEvent] = []
        for cid in sorted(buys - never - {""}):
            if cid.startswith(EXIT_PREFIX):
                continue                                   # an exit is a sell, whatever a read calls it
            entry = orders.get(cid)
            if since is not None and entry is not None and not self._since(entry.cancel_asked, since):
                continue
            asked.append(cid)
            try:
                replies.append(self._cancel(cid, caller=caller))
            except Exception as e:  # noqa: BLE001  (one cancel that fails stops no other)
                problems.append(f"cancel of {cid} failed ({type(e).__name__}: {e})"[:300])
        return BuyCancels(tuple(asked), tuple(replies), tuple(problems))

    def _note_cancels(self, who: str, cancels: BuyCancels) -> None:
        """For the operations whose reply cannot carry them."""
        self.notes += [f"{who}: {problem}"[:600] for problem in cancels.problems]

    def _status(self, client_order_id: str, *, caller: Caller, until: datetime | None = None,
                problems: list[str] | None = None) -> StatusAnswer:
        """What the broker says of one order, for the list: an event, ``NO_SUCH_ORDER`` (its definite answer, never
        proof that the order is finished), or None when it could not be read. A failure means "counts", never "stop".
        With the stop flag up only ``kill``'s own reads (``EMERGENCY``) are made."""
        if caller is not Caller.EMERGENCY and self._interrupted():
            if problems is not None:
                problems.append(f"status of {client_order_id}: not read, {KILLING}")
            return None
        try:
            within = None if until is None else max((until - self._now()).total_seconds(), 0.0)
            with self._limiter.asking(caller, within=within):
                return self._inner.order_status(client_order_id)
        except UnknownOrderError:
            return NO_SUCH_ORDER
        except Exception as e:  # noqa: BLE001  (a read of any kind that fails is "not read")
            if problems is not None:
                problems.append(f"status of {client_order_id}: {type(e).__name__}: {e}"[:300])
            return None

    @_cancels_buys_if_it_halts
    def open_orders(self) -> list[OpenOrder]:
        with self._lock:
            return self._read_open(Caller.GENERAL)

    @_cancels_buys_if_it_halts
    def order_status(self, client_order_id: str) -> OrderEvent:
        with self._lock:
            rec = self._state.ids.get(client_order_id)
            if rec is not None and rec["reject"] is not None:       # (dropped if the open list ever shows the id)
                return OrderEvent(client_order_id, OrderStatus.REJECTED, message=rec["reject"])
            if rec is not None and rec["note"] is not None:
                return self._released(client_order_id, rec)
            with self._limiter.asking(Caller.GENERAL):
                event = self._inner.order_status(client_order_id)
            self._state.orders.status(client_order_id, event, self._now())
            self._save_quietly()
            return event

    def positions(self) -> tuple[Position, ...]:
        with self._lock, self._limiter.asking(Caller.GENERAL):
            return self._inner.positions()

    def balance(self) -> Balance:
        with self._lock, self._limiter.asking(Caller.GENERAL):
            return self._inner.balance()

    @_cancels_buys_if_it_halts
    def account_state(self) -> AccountState:
        """Positions, then the balance: two requests, started only if both fit in the account window (L3), with the
        lock held across the check and both reads. Not the wrapper's own ``account_state``, which asks nothing."""
        with self._lock:
            return self._read_set(Caller.GENERAL)[0]

    def _read_set(self, caller: Caller, *, again: bool = False) -> tuple[AccountState, str | None, dict, datetime]:
        """One complete set: positions, then the balance, started only if both fit (L3), judged for the loss (L1, L2).
        Returns the state, the verdict ("ok", "breach", or None if it could not be judged), the prices it was judged
        with and the time they were judged at. ``again`` (``start_day`` with orders resting): the positions once more
        after the balance, all three started only if they fit; if the shares held differ the set is judged by nothing
        and ``SharesMoved`` is raised."""
        calls = [Call.POSITIONS, Call.BALANCE] + [Call.POSITIONS] * again
        with self._limiter.asking(caller):
            if not self._limiter.fits(calls):
                raise RateLimited(Call.POSITIONS, None, 0.0, "the account window has no room for these reads")
            began = self._now()
            positions = _checked_positions(self._inner.positions())[0]
            balance = _checked_balance(self._inner.balance())
            if again and _shares(_checked_positions(self._inner.positions())[0]) != _shares(positions):
                raise SharesMoved("the shares held changed between the two positions reads")
        ended = self._now()
        quotes = self._quotes({p.symbol for p in positions})
        priced = self._now()
        verdict = self._judge(positions, balance, began, ended, quotes, priced)
        state = AccountState(cash=balance.cash, buying_power=balance.buying_power, positions=positions)
        return state, verdict, quotes, priced

    # ---------------- the daily-loss limit (rule 4, L1 to L5) ----------------
    def _judge(self, positions: tuple[Position, ...], balance: Balance, began: datetime, ended: datetime,
               quotes: dict, now: datetime) -> str | None:
        """Judge one complete set (L1), read from ``began`` to ``ended``, at the prices ``quotes`` as of ``now``. A
        breach is the first, or the second in a row that sets the halt (L2). Nothing is judged, and nothing changes, if
        there is no baseline of today, a share is listed twice, or a price is missing or old."""
        st, cfg = self._state, self._cfg
        today = ended.astimezone(NY).date()
        if st.baseline is None or st.baseline[0] != today or _twice(positions):
            return None
        marks, issues = self._marks(quotes, {p.symbol for p in positions}, now)
        if issues:
            return None
        loss = st.baseline[1] - (balance.cash + sum((p.quantity * marks[p.symbol] for p in positions), ZERO))
        self._last_judged = ended
        if loss < cfg.max_daily_loss:
            self._first_breach = None
            return "ok"
        first = self._first_breach
        if first is None or first[0] != today or first[1] > began:     # (after this set began: the clock stepped back)
            self._first_breach = (today, ended)
        elif (began - first[1]).total_seconds() >= SECONDS_BETWEEN_SETS:
            self._halt_for_loss(f"daily loss limit reached ({loss} >= {cfg.max_daily_loss})")
        return "breach"

    def _halt_for_loss(self, reason: str) -> None:
        if self._state.halted is None:
            self._state.halted = reason
        self._save_quietly()

    def _since(self, last: datetime | None, now: datetime) -> bool:
        """Is ``last`` at least ``halt_recheck_seconds`` (10 s) ago, or never, or after ``now`` (the clock stepped
        back)?"""
        return last is None or not 0 <= (now - last).total_seconds() < self._cfg.halt_recheck_seconds

    def _judging_due(self, now: datetime) -> bool:
        """Has nothing been judged for 10 s? (L4, L5)"""
        return self._since(self._last_judged, now)

    def monitor(self) -> MonitorReport:
        """While halted: cancel the buys. Otherwise judge the daily-loss limit, and if that look sets the halt, cancel
        the buys at its end. It never raises for a broker error: it says what it could not do. As the general caller.
        With the stop flag up it returns at once, without waiting for the lock."""
        if self._interrupted():
            return MonitorReport(False, None, self.halted, (KILLING,))
        with self._lock:
            if self._interrupted():           # raised while this waited for the lock
                return MonitorReport(False, None, self.halted, (KILLING,))
            if self._state.halted is not None:
                return self._monitor_halted()
            report = self._monitor_loss()
            if self._state.halted is None:
                return report
            cancels = self._cancel_buys(Caller.GENERAL)      # the halt appeared in this look
            return replace(report, halted=self._state.halted, cancel_asked=cancels.asked,
                           problems=report.problems + cancels.problems)

    def _monitor_loss(self) -> MonitorReport:
        """Reads the account only when nothing has been judged for 10 s (L4), and tries at most once in 10 s even while
        the loss cannot be judged."""
        st, problems = self._state, []
        try:
            now = self._now()
            if st.baseline is None or st.baseline[0] != now.astimezone(NY).date():
                return MonitorReport(False, None, None, ("no baseline of today: the loss cannot be judged",))
            if not self._judging_due(now):
                return MonitorReport(False, None, None, ())
            if not self._since(self._monitor_tried, now):   # the last try judged nothing: say so, do not read
                return MonitorReport(False, None, None,
                                     ("the loss was not judged at the last try: no new one within 10 s",))
            self._monitor_tried = now
            account, verdict, quotes, priced = self._read_set(Caller.GENERAL)
            if verdict is None:
                twice = _twice(account.positions)
                issues = [] if twice else self._marks(quotes, {p.symbol for p in account.positions}, priced)[1]
                problems.append((f"{', '.join(twice)} listed twice in positions" if twice
                                 else "; ".join(issues) or "a price is missing or old")
                                + ": the loss could not be judged")
            return MonitorReport(verdict is not None, verdict, st.halted, tuple(problems))
        except Exception as e:  # noqa: BLE001  (a broker error, the limiter, a bad clock: say so, never raise)
            problems.append(f"the account could not be read or judged ({type(e).__name__}: {e})"[:300])
            return MonitorReport(False, None, st.halted, tuple(problems))

    def _monitor_halted(self) -> MonitorReport:
        """At most once in 10 s: read the open list, ask a cancel of each buy not asked in the last 10 s, and read the
        status of the listed buys the list does not show, so that finished ones leave. No sell status, no judging. A
        look that is not due answers with what the last one could not do."""
        st = self._state
        try:
            now = self._now()
        except ValueError:
            now = None                      # a clock that fails stops no cancel: look, and space nothing
        if now is not None and not self._since(self._halted_looked, now):
            return MonitorReport(False, None, st.halted, self._halted_problems)
        self._halted_looked = now
        mark = st.orders.mark()
        rows, error = self._read_to_cancel(Caller.GENERAL)
        cancels = self._cancel_buys(Caller.GENERAL, read=(rows, error), since=now)
        problems = list(cancels.problems)
        shown = {r.client_order_id for r in rows}
        try:
            until = self._now() + timedelta(seconds=self._status_seconds)
        except ValueError:
            until = None
        for entry in st.orders.counting():
            cid = entry.client_order_id
            if entry.side is not Side.BUY or not cid or cid in shown:
                continue
            answer = self._status(cid, caller=Caller.GENERAL, until=until, problems=problems)
            try:
                if answer is NO_SUCH_ORDER:
                    st.orders.expire(cid, answer, self._now(), self._cfg.calendar, read_since=mark)
                elif answer is not None:
                    st.orders.status(cid, answer, self._now())
            except ValueError as e:
                problems.append(f"{cid}: its status could not be recorded ({e})"[:300])
        self._save_quietly()
        self._halted_problems = tuple(problems)
        left = tuple(sorted(e.client_order_id for e in st.orders.counting()
                            if e.side is Side.BUY and e.client_order_id))
        return MonitorReport(False, None, st.halted, tuple(problems), cancels.asked, left)

    def preview_order(self, order: OrderRequest) -> dict:
        with self._lock, self._limiter.asking(Caller.GENERAL):
            return self._inner.preview_order(order)

    # ---------------- an ordinary order (rule 3) ----------------
    @_cancels_buys_if_it_halts
    def place_order(self, order: OrderRequest) -> OrderEvent:
        """Rule 3 and rule 4. If the halt first appears during it, the resting buys are cancelled at its end, whatever
        it returns or raises."""
        return self._place(order)

    def _after_a_halt(self, before: str | None) -> None:
        """Cancel the buys if there was no halt ``before`` and there is one now. Never raises."""
        if before is not None or self._state.halted is None:
            return
        try:
            self._note_cancels("after the halt", self._cancel_buys(Caller.GENERAL))
        except Exception as e:  # noqa: BLE001  (it must not replace what the order returned or raised)
            self.notes.append(f"the buys could not be cancelled after the halt ({type(e).__name__}: {e})"[:600])

    def _place(self, order: OrderRequest) -> OrderEvent:
        with self._lock:
            order.validate()
            if not _text(order.client_order_id):    # before anything is stored: a bad id in the state blocks for good
                raise OrderValidationError(f"client_order_id must be text that is not blank: {order.client_order_id!r}")
            self._save_failed = False
            st, cid = self._state, order.client_order_id
            rec = st.ids.get(cid)
            if rec is not None:
                return self._repeated(order, rec)
            if st.orders.knows(cid):
                return self._deny(order, [f"order id {cid!r} is already listed or finished today: nothing sent"])
            blocked = self._blocked_now()
            if blocked is not None:
                return self._deny(order, [f"new orders are blocked: {blocked}"])
            why = self._rule_reasons(order)
            if why:
                self._burn(order, "; ".join(why))
                return self._deny(order, why)
            if order.side is Side.BUY and self._interrupted():
                return self._deny(order, [f"{KILLING}: no buy is sent"])
            mark = st.orders.mark()           # before the first read of this operation (rule 2)
            try:
                why = self._size(order, mark)
            except NothingSized as e:
                return self._deny(order, [str(e)])
            blocked = self._blocked_now()     # a read's own save may have been refused
            if blocked is not None:
                return self._deny(order, [f"new orders are blocked: {blocked}"])
            if order.side is Side.BUY and self._interrupted():     # before any reason burns the id
                return self._deny(order, [f"{KILLING}: no buy is sent"])
            if why:
                self._burn(order, "; ".join(why))
                return self._deny(order, why)
            if self._save_failed:
                raise NotWritten("a save failed earlier in this operation: no ordinary order is sent after one")
            return self._send(order)

    def _rule_reasons(self, order: OrderRequest) -> list[str]:
        """Rules that need no read. Those that need one are in ``_size``."""
        why = []
        if order.side is Side.BUY:
            if self._state.halted is not None:
                why.append(f"halted: {self._state.halted}")
            if order.symbol not in self._cfg.universe:
                why.append(f"{order.symbol} not on the Shariah universe snapshot (D2)")
        return why

    # ---------------- rule 4: sized only from fresh reads ----------------
    def _size(self, order: OrderRequest, mark: ReadMark) -> list[str]:
        """The reads, in the plan's order, then the judging. Returns the reasons the order may not go (none: it may).
        Raises ``NothingSized`` if the open list, the positions or a buy's balance cannot be read. A status that cannot
        be read, or is not read within the operation's deadline, means "counts" and is noted, never "stop"."""
        orders, cfg = self._state.orders, self._cfg
        buy = order.side is Side.BUY
        caller = Caller.GENERAL if buy else Caller.SELL
        until = self._now() + timedelta(seconds=self._status_seconds)
        try:
            rows = self._read_open(caller)
        except Exception as e:  # noqa: BLE001
            raise NothingSized(f"the open orders could not be read ({type(e).__name__}): nothing sized") from e
        shown = {r.client_order_id for r in rows}
        problems: list[str] = []
        for entry in orders.counting():
            cid = entry.client_order_id
            if not cid or cid in shown or not self._counts_against(entry, order):
                continue
            answer = self._status(cid, caller=caller, until=until, problems=problems)
            if answer is NO_SUCH_ORDER:
                orders.expire(cid, answer, self._now(), cfg.calendar, read_since=mark)
            elif answer is not None:
                orders.status(cid, answer, self._now())
        if problems:
            self.notes.append(f"{order.client_order_id}: counted although unread: {'; '.join(problems)}"[:600])
        if buy and self._interrupted():           # kill is waiting for the lock: read no more
            raise NothingSized(f"{KILLING}: no buy is sent")
        began = self._now()
        try:
            with self._limiter.asking(caller):
                if buy and not self._limiter.fits([Call.POSITIONS, Call.BALANCE]):
                    raise NothingSized("the account window has no room for both reads: nothing sized")
                positions, left_out = _checked_positions(self._inner.positions(), None if buy else order.symbol)
                if buy and any(p.quantity < 0 for p in positions):    # a cash account holds no short
                    raise NothingSized("a position row has a negative quantity: nothing sized")
                twice = _twice(positions)
                if buy and twice:                 # no buy of any share
                    raise NothingSized(f"{', '.join(twice)} listed twice in positions: nothing sized"[:300])
                balance = _checked_balance(self._inner.balance()) if buy else None
                if left_out:                      # (a sell only) an incomplete set of rows judges no loss
                    self.notes.append(f"{order.client_order_id}: unusable position row for {', '.join(left_out)}: the "
                                      "loss was not judged"[:300])
                elif twice:                       # (a sell only) nor does one that lists a share twice
                    self.notes.append(f"{order.client_order_id}: {', '.join(twice)} listed twice in positions: "
                                      "the loss was not judged"[:300])
                elif not buy and self._judging_due(began) and self._limiter.fits([Call.BALANCE]):
                    try:                          # L5: nothing judged for 10 s, so a sell reads the balance too
                        balance = _checked_balance(self._inner.balance())
                    except Exception as e:  # noqa: BLE001  (a failed balance read never stops a sell)
                        self.notes.append(f"{order.client_order_id}: balance not read ({type(e).__name__}): the loss "
                                          "was not judged")
        except NothingSized:
            raise
        except Exception as e:  # noqa: BLE001
            raise NothingSized(f"the account could not be read ({type(e).__name__}): nothing sized") from e
        ended = self._now()
        held = {p.symbol: p.quantity for p in positions}        # a buy never gets here with a share listed twice
        have = _sellable_rows(positions, order.symbol)          # for a sell; the buy caps count ``held``
        symbols = {order.symbol}
        if buy:
            symbols |= set(held) | {s for e in orders.buys() for s in e.symbols}
        # ONE answer of the price function per symbol, for the loss and for the sizing alike
        quotes = self._quotes(symbols if balance is None else symbols | set(held))
        # hours and price age are judged AFTER the reads and the prices: at the time of deciding
        now = self._now()
        verdict = None
        if balance is not None:
            try:
                verdict = self._judge(positions, balance, began, ended, quotes, now)
            except Exception as e:  # noqa: BLE001
                if buy:
                    raise NothingSized(f"the loss could not be judged ({type(e).__name__}): nothing sized") from e
                self.notes.append(f"{order.client_order_id}: the loss was not judged ({type(e).__name__}: {e})"[:300])
        why: list[str] = []
        closed = cfg.calendar.closed_reason(now, cfg.close_buffer_seconds)
        if closed:
            why.append(closed)
        marks, issues = self._marks(quotes, symbols, now)
        if issues:
            if not buy and order.order_type is OrderType.MARKET:
                return why + self._sell_reasons(order, have, mark)   # a closing market sell needs no price
            return why + issues                                      # price-dependent rules cannot be judged: closed
        price = marks[order.symbol]
        if buy:
            if verdict == "breach":
                why.append(f"daily loss limit {cfg.max_daily_loss} is breached by the account just read")
            why += self._buy_reasons(order, held, balance, marks, now)
        else:
            why += self._sell_reasons(order, have, mark)
        worst = self._worst_px(order.side, order.order_type, order.limit_price, order.stop_price, price)
        if order.quantity > cfg.max_order_qty:
            why.append(f"quantity {order.quantity} > max_order_qty {cfg.max_order_qty}")
        if order.quantity * worst > cfg.max_order_notional:
            why.append(f"notional {order.quantity * worst} > max_order_notional {cfg.max_order_notional}")
        why += self._price_reasons(order, price)
        if buy and not why and verdict != "ok":         # never a buy whose own account read was not judged
            raise NothingSized("the daily loss was not judged for this buy: nothing sized")
        return why

    @staticmethod
    def _counts_against(entry: Entry, order: OrderRequest) -> bool:
        """Does a listed order that the open list does not show need its status read before ``order`` is sized? A buy
        needs every listed buy; a sell every listed sell that counts against its symbol (an order of unreadable side
        counts as both)."""
        if order.side is Side.BUY:
            return entry.side is not Side.SELL
        return entry.side is not Side.BUY and (entry.symbol is None or order.symbol in entry.symbols)

    def _worst_px(self, side: Side, kind: OrderType, limit: Decimal | None, stop: Decimal | None,
                  mark: Decimal) -> Decimal:
        """The price an order is counted at. Its TYPE says which price field is its own: a field the type does not use
        must not lift the market collar or stand in for a stop price. An order of unknown type (only ever one found at
        the broker) takes the higher of what it shows."""
        if kind in (OrderType.LIMIT, OrderType.STOP_LOSS_LIMIT):
            own = limit
        elif kind is OrderType.STOP_LOSS:
            own = stop
        elif kind is OrderType.MARKET:
            own = None
        else:
            own = max((p for p in (limit, stop) if p is not None), default=None)
        if side is Side.BUY:
            return max(mark, own) if own is not None else mark * (1 + self._cfg.market_buy_collar)
        return own if own is not None else mark

    def _sell_reasons(self, order: OrderRequest, have: Decimal, mark: ReadMark) -> list[str]:
        """Free shares: held, less every sell that reserves shares of the symbol (rule 2, unreadable orders too)."""
        taken = sum((n for _, n in self._state.orders.reserving(order.symbol, have, read_since=mark)), ZERO)
        if order.quantity > have - taken:
            return [f"sell {order.quantity} > sellable {have - taken} (held {have}, reserved by listed sells {taken}; "
                    "no shorting)"]
        return []

    def _buy_reasons(self, order: OrderRequest, held: dict, balance: Balance, marks: dict[str, Decimal],
                     now: datetime) -> list[str]:
        st, cfg, why = self._state, self._cfg, []
        if st.baseline is None:
            why.append("start_day() not called: no daily-loss baseline")
        elif st.baseline[0] != now.astimezone(NY).date():
            why.append(f"daily-loss baseline is from {st.baseline[0]}: call start_day() for today")
        why += [f"listed order {e.client_order_id or '(no id)'} blocks buys: {reason}"
                for e, reason in st.orders.buy_blockers()]
        mark = marks[order.symbol]
        notional = order.quantity * self._worst_px(order.side, order.order_type, order.limit_price,
                                                   order.stop_price, mark)
        power = min(balance.cash, balance.buying_power)       # never trust a buying power that may include margin
        if notional > power:
            why.append(f"notional {notional} > buying power {power}")
        # listed buys count whether the broker shows them or not; those that cannot be priced already block buys
        queued = [(e.symbol, e.quantity * self._worst_px(Side.BUY, e.order_type, e.limit_price, e.stop_price,
                                                         marks[e.symbol]))
                  for e in st.orders.buys() if e.symbol is not None and e.quantity is not None]
        here = sum((value for symbol, value in queued if symbol == order.symbol), ZERO)
        if held.get(order.symbol, ZERO) * mark + here + notional > cfg.max_position_notional:
            why.append(f"position in {order.symbol} (incl. open orders) would exceed max_position_notional "
                       f"{cfg.max_position_notional}")
        filled = sum((q * marks[s] for s, q in held.items()), ZERO)
        if filled + sum((value for _, value in queued), ZERO) + notional > cfg.max_total_exposure:
            why.append(f"total exposure (incl. open orders) would exceed max_total_exposure {cfg.max_total_exposure}")
        return why

    def _price_reasons(self, o: OrderRequest, mark: Decimal) -> list[str]:
        """Fat-finger rules, as in the first guard: a limit price within ``max_price_deviation`` of the market (of the
        stop for a stop-limit); a protective sell stop up to ``max_stop_distance`` below it; any buy stop within the
        deviation."""
        cfg, why = self._cfg, []
        if o.limit_price is not None:
            ref = o.stop_price if o.order_type is OrderType.STOP_LOSS_LIMIT and o.stop_price is not None else mark
            if abs(o.limit_price - ref) / ref > cfg.max_price_deviation:
                why.append(f"limit price {o.limit_price} deviates more than {cfg.max_price_deviation} from {ref}")
        if o.stop_price is not None:
            if o.side is Side.SELL:
                if (mark - o.stop_price) / mark > cfg.max_stop_distance:
                    why.append(f"sell stop {o.stop_price} is more than {cfg.max_stop_distance} below market {mark}")
                elif (o.stop_price - mark) / mark > cfg.max_price_deviation:
                    why.append(f"sell stop {o.stop_price} deviates more than {cfg.max_price_deviation} above market "
                               f"{mark}")
            elif abs(o.stop_price - mark) / mark > cfg.max_price_deviation:
                why.append(f"stop price {o.stop_price} deviates more than {cfg.max_price_deviation} from market {mark}")
        return why

    def _burn(self, order: OrderRequest, reject: str) -> None:
        """Remember a refused order's id with its reason: asked again, it answers the same. Best effort."""
        self._state.ids[order.client_order_id] = {"fp": _fingerprint(order), "reject": reject, "note": None}
        self._save_quietly()

    def _deny(self, order: OrderRequest, reasons: list[str]) -> OrderEvent:
        self.refusals.append((order.client_order_id, tuple(reasons)))
        return OrderEvent(order.client_order_id, OrderStatus.REJECTED, message="; ".join(reasons))

    def _pending(self, order: OrderRequest, why: str) -> OrderEvent:
        """Nothing was sent now, but an EARLIER send of this id may be live: PENDING, never REJECTED."""
        self.refusals.append((order.client_order_id, (why,)))
        return OrderEvent(order.client_order_id, OrderStatus.PENDING, message=f"not resent; {why}")

    def _released(self, cid: str, rec: dict) -> OrderEvent:
        return OrderEvent(cid, OrderStatus.PENDING,
                          message=f"released by operator ({rec['note']}); its status is not read and it is not resent")

    def _repeated(self, order: OrderRequest, rec: dict) -> OrderEvent:
        """An id the guard has used: never sent again. It says what the broker says, or that the outcome is unknown."""
        cid = order.client_order_id
        if rec["fp"] != _fingerprint(order):
            return self._deny(order, ["client_order_id reused with a different request (this says nothing about the "
                                      "earlier order)"])
        if rec["reject"] is not None:
            return OrderEvent(cid, OrderStatus.REJECTED, message=rec["reject"])
        if rec["note"] is not None:
            return self._released(cid, rec)
        problems: list[str] = []
        answer = self._status(cid, caller=Caller.GENERAL,
                              until=self._now() + timedelta(seconds=self._status_seconds), problems=problems)
        if isinstance(answer, OrderEvent) and answer.client_order_id == cid:
            self._state.orders.status(cid, answer, self._now())
            self._save_quietly()
            return answer
        if answer is NO_SUCH_ORDER:
            return self._pending(order, "the broker has no record of an order that was sent; verify at the broker, "
                                        "then release it and use a new id")
        return self._pending(order, f"earlier send outcome unknown and its status could not be read "
                                    f"({'; '.join(problems) or 'no answer'})")

    def _send(self, order: OrderRequest) -> OrderEvent:
        st, orders, cid = self._state, self._state.orders, order.client_order_id
        now = self._now()                # a clock that cannot be used stops the order, with its own error
        st.ids[cid] = {"fp": _fingerprint(order), "reject": None, "note": None}
        try:
            orders.sending(order, now)
        except ValueError as e:  # not a kind of order the list can hold: nothing was listed or sent
            st.ids.pop(cid, None)
            return self._deny(order, [f"cannot be listed: {e}"])
        try:
            self._save()                 # the order is on disk BEFORE it is sent, or it is not sent
        except StateRefused:
            self._unlist(cid)
            self._halt_for_block()
            raise
        except (OSError, ValueError, MemoryError):
            self._unlist(cid)
            raise
        if order.side is Side.BUY and (self._interrupted() or st.halted is not None):
            self._unlist(cid)            # the last look before it goes: kill came while it was sized or saved
            self._save_quietly()
            return self._deny(order, [f"{KILLING}: no buy is sent" if self._interrupted() else f"halted: {st.halted}"])
        reply = None
        try:
            with self._limiter.asking(Caller.SELL if order.side is Side.SELL else Caller.GENERAL):
                reply = self._inner.place_order(order)
        except Exception as e:  # noqa: BLE001
            if not _not_sent(e):
                raise                    # outcome unknown: it stays listed, counted, until something says otherwise
            message = f"not sent ({type(e).__name__}: {e})"
            if orders.send_refused(cid, nothing_was_sent=True):
                if isinstance(e, LimiterError):
                    st.ids.pop(cid, None)  # no verdict on the order: its id is free
                else:
                    st.ids[cid]["reject"] = message
            reply = self._deny(order, [message])
        finally:
            try:
                ended = self._now()
            except Exception as e:  # noqa: BLE001  (the order is out: a bad clock must not look like a failed send)
                ended = now
                self.notes.append(f"{cid}: the clock failed after the send ({e}); ended at the time it was listed")
            orders.send_ended(cid, ended)
            self._save_quietly()         # the order is out: a failed write must not look like a failed send
        return reply

    def _unlist(self, cid: str) -> None:
        """Put memory back as it was before an order that was never sent: nothing of it stays."""
        self._state.orders.send_refused(cid, nothing_was_sent=True)
        self._state.ids.pop(cid, None)

    # ---------------- cancel, halt ----------------
    @_cancels_buys_if_it_halts
    def cancel_order(self, client_order_id: str) -> OrderEvent:
        """Send the cancel and return the broker's reply. It removes nothing from the list (D-A: only this and ``kill``
        cancel a sell)."""
        with self._lock:
            return self._cancel(client_order_id, caller=Caller.GENERAL)

    def halt(self, reason: str) -> list[OrderEvent]:
        """No new buys until ``reset_halt``, and a cancel asked of every resting buy. Saved first, whatever the disk
        does. Returns the broker's replies to the cancels: a reply is not a confirmation (``monitor`` follows them up).
        What could not be done is in ``notes``."""
        with self._lock:
            if self._state.halted is None:      # a halt always acts, whatever it is given as a reason
                self._state.halted = reason.strip() if _text(reason) else "halt (no usable reason given)"
            self._save_quietly()
            cancels = self._cancel_buys(Caller.GENERAL)
            self._note_cancels("halt", cancels)
            return list(cancels.replies)

    # ---------------- kill (4c) ----------------
    def kill(self, reason: str = "kill switch") -> KillReport:
        """Halt, then ask a cancel of every order the open list shows or the guard lists, sells, exits and hand orders
        included, buys first; then read each one's status once, sells first. It sends no order and raises for nothing
        that is an ``Exception``: what it could not do is in the report. A reply to a cancel is not a confirmation, so
        what became of an order is what its status read said. Every request is an ``EMERGENCY`` one. The halt stays,
        and ``monitor`` goes on cancelling buys."""
        with self._interrupting(), self._lock:
            return self._kill(reason)

    def _kill(self, reason: str) -> KillReport:
        st = self._state
        if st.halted is None:
            st.halted = reason.strip() if _text(reason) else "kill switch"
        self._save_quietly()                  # before anything is asked of the broker
        mark = st.orders.mark()
        rows, error = self._read_to_cancel(Caller.EMERGENCY)
        problems: list[str] = []
        if error is not None:
            problems.append(f"the open list could not be read whole ({type(error).__name__}: {error}): an order it did "
                            "not show may still be working"[:300])
        shown: dict[str, OpenOrder] = {}
        twice: set[str] = set()                   # an id on two rows: the list keeps the first, so kill takes it too
        for r in rows:
            if _word(r.client_order_id):
                if r.client_order_id in shown:
                    twice.add(r.client_order_id)
                else:
                    shown[r.client_order_id] = r
        listed = {e.client_order_id: e for e in st.orders.counting() if e.client_order_id}
        entries = {cid: listed.get(cid) or st.orders.get(cid) for cid in shown.keys() | listed.keys()}
        seen = {cid: _seen_as(shown.get(cid), entry) for cid, entry in entries.items()}
        for cid in twice:
            seen[cid]["side"] = None              # which of the two rows a cancel reached is not known

        first_buys = {Side.BUY: 0, None: 1, Side.SELL: 2}          # a buy that rests adds risk: it goes first
        targets = sorted(seen, key=lambda cid: (first_buys[seen[cid]["side"]], cid))
        failed: dict[str, str] = {}
        for cid in targets:                   # every cancel is asked before the first status is read
            try:
                self._cancel(cid, caller=Caller.EMERGENCY)
            except Exception as e:  # noqa: BLE001  (one cancel that fails stops no other)
                failed[cid] = f"cancel failed ({type(e).__name__}: {e})"[:300]

        try:
            until = self._now() + timedelta(seconds=self._status_seconds)
        except ValueError:
            until = None
        done: dict[str, KilledOrder] = {}
        for cid in sorted(targets, key=lambda cid: (-first_buys[seen[cid]["side"]], cid)):      # sells first
            done[cid] = self._confirm(cid, entries[cid], seen[cid], mark, until, failed.get(cid))

        by_hand = self._without_id(rows, error)
        self._blocked_now()                   # a marker another process wrote is reported too
        saved = self._save_quietly()
        if not saved:
            problems.append("the state could not be saved: the halt and the cancels asked may not survive a restart")
        return KillReport(tuple(done[cid] for cid in targets) + by_hand, error is None, st.halted, saved,
                          self._block_note(), tuple(problems))

    def _confirm(self, cid: str, entry: Entry | None, seen: dict, mark: ReadMark, until: datetime | None,
                 failed: str | None) -> KilledOrder:
        """One status read after the cancel, recorded in the list, and what it says became of the order."""
        problems = [] if failed is None else [failed]
        answer = self._status(cid, caller=Caller.EMERGENCY, until=until, problems=problems)
        outcome, filled = "unconfirmed", None
        if answers(cid, answer):
            status = answer.status
            outcome = status.value.lower() if status in FINAL else "working"
            if _figure(answer.filled_quantity, MOST_SHARES) and answer.filled_quantity >= 0:
                filled = answer.filled_quantity
        try:
            if answer is NO_SUCH_ORDER:
                if self._state.orders.expire(cid, answer, self._now(), self._cfg.calendar, read_since=mark):
                    outcome = "expired"
                problems.append("the broker knows no such order")
            elif answer is not None:
                self._state.orders.status(cid, answer, self._now())
        except ValueError as e:
            problems.append(f"its status could not be recorded ({e})")
        at_most = _cancelled_at_most(entry, seen, filled) if outcome == "cancelled" else None
        return KilledOrder(cid, outcome=outcome, cancelled_at_most=at_most, filled=filled,
                           problem="; ".join(problems)[:600] or None, **seen)

    def _without_id(self, rows: list[OpenOrder], error: Exception | None) -> tuple[KilledOrder, ...]:
        """The orders that have no usable id of their own: from the list, and from a read that did not come whole (the
        list took nothing of those)."""
        def as_order(seen: dict) -> KilledOrder:
            return KilledOrder("", outcome="by hand", problem="no usable id of its own (none, or a second row under "
                               "one): check Webull and cancel it by hand", **seen)

        out = [as_order(_seen_as(None, e)) for e in self._state.orders.counting() if not e.client_order_id]
        if error is not None:
            for row in rows:
                if not _word(row.client_order_id) and (found := as_order(_seen_as(row, None))) not in out:
                    out.append(found)
        return tuple(out)

    # ---------------- flatten (4d) ----------------
    def flatten(self, symbols=None, reason: str = "flatten") -> FlattenReport:
        """The emergency exit, one pass (plan rule 5). It halts (saved first), asks a cancel of every resting buy, reads
        the status of the listed orders the open list does not show (sells first) and of the listed buys, reads the
        positions, and sends one market sell per symbol for the whole shares that no sell of the list holds back. It
        cancels no sell (D-C), waits for no order and remembers no request: run it again, or ``reconcile``, to read how
        the exits ended. It needs no ``reconcile``, judges no price, size or order rate, and in a closed market sends
        nothing. It raises for nothing that is an ``Exception``: what it could not do is in the report. Every request is
        an ``EMERGENCY`` one, there is no retry, and a read that fails means nothing is sized ("call again").
        ``symbols``: None for every share held, or a symbol or list of them (each trimmed and put in capitals; one
        that is no symbol is named in ``problems`` and not sold, and one asked for and not held is named too, since a
        misspelling sells nothing). If ``kill`` is waiting, no further exit is sent."""
        with self._lock:
            return self._flatten(symbols, reason)

    def _flatten(self, symbols, reason: str) -> FlattenReport:
        st = self._state
        orders, caller = st.orders, Caller.EMERGENCY
        self._save_failed = False
        if st.halted is None:
            st.halted = reason.strip() if _text(reason) else "flatten (no usable reason given)"
        self._save_quietly()                  # before anything is asked of the broker
        wanted, asked_problems = _asked(symbols)
        mark = orders.mark()
        rows, error = self._read_to_cancel(caller)
        cancels = self._cancel_buys(caller, read=(rows, error))
        problems = asked_problems + list(cancels.problems)
        if error is not None:
            problems.append(f"the open list could not be read whole ({type(error).__name__}): nothing is sized; "
                            "call again"[:300])
        shown = {r.client_order_id for r in rows}
        sized = error is None
        if sized:
            self._flatten_statuses(shown, wanted, mark, problems)
        positions = None
        if sized:
            try:
                with self._limiter.asking(caller):
                    positions = self._inner.positions()
            except Exception as e:  # noqa: BLE001  (no retry: one failure means nothing is sized)
                problems.append(f"the positions could not be read ({type(e).__name__}: {e}): nothing is sized; "
                                "call again"[:300])
        unconfirmed_buys = tuple(sorted(e.client_order_id or "(no id)" for e in orders.counting()
                                        if e.side is Side.BUY))
        symbols_done: list[FlattenSymbol] = []
        if positions is not None:
            symbols_done = self._flatten_symbols(positions, wanted, shown, mark, problems)
        elif wanted is not None:
            symbols_done = [FlattenSymbol(s, None, ZERO, None, "nothing sized: a read failed", (), ZERO)
                            for s in sorted(w for w in wanted if isinstance(w, str))]
        ended = []
        for e in orders.ended_exits():
            filled = e.ended.filled
            status = None if e.ended.status is None else e.ended.status.value
            ended.append(FinishedExit(e.client_order_id, e.symbol, status, filled, e.sent_quantity,
                                      e.send_refused_by_broker,
                                      filled is not None and e.sent_quantity is not None and filled != e.sent_quantity))
        for done in ended:
            orders.reported(done.client_order_id)
        self._blocked_now()                   # a marker another process wrote is reported too
        saved = self._save_quietly()
        if not saved:
            problems.append("the state could not be saved: the halt and the exits may not survive a restart")
        return FlattenReport(tuple(symbols_done), tuple(ended), cancels.asked, unconfirmed_buys,
                             sized and positions is not None, st.halted, saved, self._block_note(), tuple(problems),
                             tuple(asked_problems))

    def _flatten_statuses(self, shown: set, wanted, mark: ReadMark, problems: list[str]) -> None:
        """After the cancels: the status of each listed sell the open list does not show that may hold back a symbol
        asked for, then of each listed buy (the shares one filled before it went must be in the positions read next).
        No status read is stopped by ``kill``; one that fails means "counts"."""
        orders, cfg = self._state.orders, self._cfg
        until = None
        try:
            until = self._now() + timedelta(seconds=self._status_seconds)
        except ValueError:
            pass
        sells, buys = [], []
        for e in orders.counting():
            if not e.client_order_id:
                continue
            if e.side is Side.BUY:
                buys.append(e)
            elif e.client_order_id not in shown and (wanted is None or e.symbol is None or e.symbol in wanted):
                sells.append(e)
        for e in sorted(sells, key=lambda e: e.client_order_id) + sorted(buys, key=lambda e: e.client_order_id):
            cid = e.client_order_id
            answer = self._status(cid, caller=Caller.EMERGENCY, until=until, problems=problems)
            try:
                if answer is NO_SUCH_ORDER:
                    orders.expire(cid, answer, self._now(), cfg.calendar, read_since=mark)
                elif answer is not None:
                    orders.status(cid, answer, self._now())
            except ValueError as e2:
                problems.append(f"{cid}: its status could not be recorded ({e2})"[:300])

    def _flatten_symbols(self, positions, wanted, shown: set, mark: ReadMark,
                         problems: list[str]) -> list[FlattenSymbol]:
        rows: dict[str, list[Decimal]] = {}
        unreadable: set[str] = set()
        try:
            for p in positions:
                if not (isinstance(p.symbol, str) and p.symbol):
                    raise UnusableRead(f"a position row has no symbol: {p!r}"[:200])
                if _figure(p.quantity, MOST_SHARES):
                    rows.setdefault(p.symbol, []).append(p.quantity)
                else:
                    unreadable.add(p.symbol)
        except Exception as e:  # noqa: BLE001  (a row that could be any share: nothing is sized)
            problems.append(f"the positions cannot be used ({e}): nothing is sized; call again"[:300])
            return [FlattenSymbol(s, None, ZERO, None, "nothing sized: the positions cannot be used", (), ZERO)
                    for s in sorted(w for w in (wanted or ()) if isinstance(w, str))]
        if wanted is None:
            targets = sorted({s for s, q in rows.items() if any(n != 0 for n in q)} | unreadable)
        else:
            targets = sorted(w for w in wanted if isinstance(w, str))
        out = []
        for symbol in targets:
            try:
                out.append(self._flatten_one(symbol, rows.get(symbol, []), symbol in unreadable, shown, mark))
            except Exception as e:  # noqa: BLE001  (one symbol's failure never stops the next)
                out.append(FlattenSymbol(symbol, None, ZERO, None, f"failed: {type(e).__name__}: {e}"[:300], (), ZERO))
        if wanted is not None:
            problems.extend(f"{s.symbol} was asked for and is not held: check the spelling (or it is already sold)"
                            for s in out if s.why_not == NOT_HELD)
        return out

    def _flatten_one(self, symbol: str, quantities: list[Decimal], unreadable: bool, shown: set,
                     mark: ReadMark) -> FlattenSymbol:
        orders, cfg = self._state.orders, self._cfg
        notes: list[str] = []
        if unreadable:
            return FlattenSymbol(symbol, None, ZERO, None, "a position row of this share has no usable quantity: "
                                 "nothing sized for it", (), ZERO)
        if not quantities or all(q == 0 for q in quantities):
            return FlattenSymbol(symbol, ZERO, ZERO, None, NOT_HELD, (), ZERO)
        if any(q < 0 for q in quantities):
            return FlattenSymbol(symbol, None, ZERO, None, "a position row of this share is negative: nothing sized "
                                 "for it", (), ZERO)
        if len(quantities) > 1:
            notes.append(f"listed in {len(quantities)} position rows: the largest row is used")
        have = _sellable_rows(tuple(Position(symbol, q, ZERO) for q in quantities), symbol)
        try:
            holding = orders.reserving(symbol, have, read_since=mark)
        except ValueError as e:
            return FlattenSymbol(symbol, have, ZERO, None, f"cannot be matched to the list: {e}"[:300], (), ZERO,
                                 tuple(notes))
        taken = sum((n for _, n in holding), ZERO)
        reserved_by = tuple(Reserver(e.client_order_id, e.order_type, e.quantity, e.limit_price, e.stop_price, n,
                                     "working" if e.client_order_id in shown else "unconfirmed",
                                     "no usable id: cancel it by hand at Webull, then run flatten again"
                                     if not e.client_order_id else
                                     "cancel it (cancel_order or kill), then run flatten again"
                                     if e.client_order_id in shown else
                                     "cancel asked? check Webull, then release it, then run flatten again")
                            for e, n in holding)
        free = max(have - taken, ZERO)
        whole = free.to_integral_value(rounding=ROUND_FLOOR)
        fraction = free - whole                              # under one share: never sold
        if whole < 1:
            why = "every whole share is held back by a sell of the list" if reserved_by else "less than one whole share"
            return FlattenSymbol(symbol, have, ZERO, None, why, reserved_by, fraction, tuple(notes))
        try:
            now = self._now()
            closed = cfg.calendar.closed_reason(now, 0)       # no close buffer: an exit stays possible to the bell
        except Exception as e:  # noqa: BLE001
            return FlattenSymbol(symbol, have, whole, None, f"the market hours could not be judged ({e}): nothing "
                                 "sent"[:300], reserved_by, fraction, tuple(notes))
        if closed:
            return FlattenSymbol(symbol, have, whole, None, closed, reserved_by, fraction, tuple(notes))
        if self._interrupted():
            return FlattenSymbol(symbol, have, whole, None, f"{KILLING}: no further exit is sent", reserved_by,
                                 fraction, tuple(notes))
        sent = self._send_exit(symbol, whole, now, notes)
        return FlattenSymbol(symbol, have, whole, None if sent.outcome == "not sent" else sent,
                             sent.message if sent.outcome == "not sent" else None, reserved_by, fraction, tuple(notes))

    def _send_exit(self, symbol: str, quantity: Decimal, now: datetime, notes: list[str]) -> SentExit:
        """Save the exit, then send it. Nothing but a plain failure to send removes it: a refusal from the broker, or no
        reply, leaves it listed, counted as held back (D-B)."""
        st, orders = self._state, self._state.orders
        base = f"{EXIT_PREFIX}{symbol}{now.astimezone(NY).strftime('%Y%m%d')}"
        cid, n = base, 1
        while cid in st.ids or orders.knows(cid):
            n += 1
            cid = f"{base}x{n}"
        order = OrderRequest(symbol, Side.SELL, OrderType.MARKET, quantity, client_order_id=cid)
        st.ids[cid] = {"fp": _fingerprint(order), "reject": None, "note": None}
        try:
            orders.sending(order, now, exit_order=True)
        except ValueError as e:
            st.ids.pop(cid, None)
            return SentExit(cid, quantity, "not sent", message=f"cannot be listed: {e}"[:300])
        try:
            self._save()
        except StateRefused as e:             # a refused save sets the block; a risk-reducing exit goes all the same
            self._halt_for_block()
            notes.append(f"{cid}: the state was refused ({e}); sent all the same"[:300])
        except (OSError, ValueError, MemoryError) as e:
            notes.append(f"{cid}: the state could not be saved ({type(e).__name__}: {e}); sent all the same"[:300])
        outcome, status, message = "unknown", None, None
        try:
            with self._limiter.asking(Caller.EMERGENCY):
                reply = self._inner.place_order(order)
        except Exception as e:  # noqa: BLE001
            message = f"{type(e).__name__}: {e}"[:300]
            if isinstance(e, (LimiterError, ReadOnlyBrokerError, OrderValidationError)):
                outcome = "not sent"          # it never left: nothing is listed
                if orders.send_refused(cid, nothing_was_sent=True):
                    st.ids.pop(cid, None)
            elif isinstance(e, BrokerRequestError) and e.status in DEFINITE_REFUSALS:
                outcome = "refused"           # kept all the same: no refusal counts for an exit (gate 11)
                orders.send_refused(cid, nothing_was_sent=False)
        else:
            if isinstance(reply, OrderEvent) and isinstance(reply.status, OrderStatus):
                status, message = reply.status.value, reply.message
                if reply.status is OrderStatus.REJECTED:
                    outcome = "refused"
                    orders.send_refused(cid, nothing_was_sent=False)
                else:
                    outcome = "sent"
            else:
                message = "no usable reply: it may be working"
        finally:
            try:
                ended = self._now()
            except Exception as e:  # noqa: BLE001  (the order is out: a bad clock must not look like a failed send)
                ended = now
                notes.append(f"{cid}: the clock failed after the send ({e}); ended at the time it was listed"[:300])
            orders.send_ended(cid, ended)
            self._save_quietly()
        return SentExit(cid, quantity, outcome, status, message)

    @_cancels_buys_if_it_halts
    def reset_halt(self) -> None:
        with self._lock:
            if self._blocked_now() is not None:
                raise RuntimeError(f"reset_halt is refused while new orders are blocked ({self._state.blocked}): "
                                   "clear_block first")
            previous = self._state.halted
            self._state.halted = None
            try:
                self._save()
            except BaseException as e:   # a halt that cannot be cleared on disk stays in force
                self._state.halted = previous
                if isinstance(e, StateRefused):
                    self._halt_for_block()   # found by check 19: a refusal here left a block with no halt
                raise
            self._first_breach = None
            self._halted_looked, self._halted_problems = None, ()    # the next halt is looked at when first met

    # ---------------- reconcile, release, clear_block ----------------
    def reconcile(self) -> ReconcileReport:
        """Read the open list, then the status of every listed order, within one deadline; settle what they say; report
        what is still unconfirmed and how finished exits ended. While halted it then asks a cancel of the buys, also
        when the list could not be read."""
        with self._lock:
            st = self._state
            self._save_failed = False
            mark = st.orders.mark()
            rows, error = self._read_list(Caller.GENERAL)
            if error is not None:                    # nothing is judged; the error goes to the caller
                if st.halted is not None:
                    self._note_cancels("reconcile", self._cancel_buys(Caller.GENERAL, read=(rows, error)))
                raise error
            shown = {r.client_order_id for r in rows}
            until = self._now() + timedelta(seconds=self._status_seconds)
            problems: list[str] = []
            unconfirmed: list[str] = []
            for entry in st.orders.counting():
                cid = entry.client_order_id
                if not cid:
                    continue                      # no usable id: it can be neither asked about nor cancelled
                answer = self._status(cid, caller=Caller.GENERAL, until=until, problems=problems)
                if answer is NO_SUCH_ORDER:
                    expired = st.orders.expire(cid, answer, self._now(), self._cfg.calendar, read_since=mark)
                    if not expired and cid not in shown:
                        unconfirmed.append(cid)
                elif answer is None:
                    if cid not in shown:
                        unconfirmed.append(cid)
                else:
                    st.orders.status(cid, answer, self._now())
            ended = tuple((e.client_order_id, e.ended) for e in st.orders.ended_exits())
            for cid, _ in ended:
                st.orders.reported(cid)
            saved = self._save_quietly()
            asked: tuple[str, ...] = ()
            if st.halted is not None:
                cancels = self._cancel_buys(Caller.GENERAL, read=(rows, None))
                asked, problems = cancels.asked, problems + list(cancels.problems)
            return ReconcileReport(tuple(unconfirmed), ended, tuple(problems), saved, asked)

    @_cancels_buys_if_it_halts
    def release(self, client_order_id: str, reason: str, override: bool = False) -> Entry:
        """The operator removes an order they have checked at the broker. It needs an open-list read of this operation
        that does not show it, and a status that is final or "no such order"; ``override`` only when the status read
        failed. A released id is never sent again. Raises ``ReleaseRefused`` and removes nothing; a status that says
        the order is working is recorded as it would be anywhere else."""
        with self._lock:
            st = self._state
            self._save_failed = False
            if not _text(reason):
                raise ReleaseRefused("a release needs a reason")
            if self._interrupted():
                raise ReleaseRefused(f"{KILLING}: nothing was released")
            mark = st.orders.mark()
            try:
                self._read_open(Caller.GENERAL)
            except Exception as e:  # noqa: BLE001
                raise ReleaseRefused(f"the open list could not be read ({type(e).__name__}): nothing was released") \
                    from e
            problems: list[str] = []
            answer = self._status(client_order_id, caller=Caller.GENERAL,
                                  until=self._now() + timedelta(seconds=self._status_seconds), problems=problems)
            if self._interrupted():           # a status not read for that is no failed read to override
                raise ReleaseRefused(f"{KILLING}: nothing was released")
            if isinstance(answer, OrderEvent) and answer.status not in FINAL:   # refused below, but seen working
                st.orders.status(client_order_id, answer, self._now())
                self._save_quietly()
            entry = st.orders.release(client_order_id, answer, self._now(), reason, override, read_since=mark)
            rec = st.ids.get(client_order_id)
            st.ids[client_order_id] = ({**rec, "note": reason} if rec is not None
                                       else {"fp": None, "reject": None, "note": reason})
            self.notes.append(f"released {client_order_id}: {reason}" + (f" (override: {'; '.join(problems)})"
                                                                         if override and problems else ""))
            self._save_quietly()
            return entry

    @_cancels_buys_if_it_halts
    def clear_block(self, reason: str) -> str:
        """Lift the block, after a successful open-list read now, the operator's reason, a saved state, and only then
        the removal of the marker. The halt stays. Returns what the operator should check: the baseline and its date."""
        with self._lock:
            st = self._state
            if not (isinstance(reason, str) and reason.strip()):
                raise ValueError("clear_block needs a reason")
            if self._unreadable is not None:
                raise NotWritten(f"the saved state cannot be read ({self._unreadable}): fix or move that file and "
                                 "restart; nothing was cleared")
            refused = self._refusals
            self._blocked_now()                  # a block found only on disk sets its halt before it is lifted
            # what the operator saw (``block_note``), else what is there now; only this is lifted, and only if unchanged
            noted, self._noted = self._noted, None
            seen = noted if noted is not None else block_snapshot(self._path)
            self._read_open(Caller.GENERAL)      # raises if the broker cannot be read: the block stays
            if self._refusals != refused:
                raise StateRefused("a save was refused again while the block was being cleared: the block stays")
            now = self._now()
            for call in SAVED_CALLS:
                st.requests[call] = self._limiter.made(call)
            try:
                lift_block(self._path, st, now, seen)      # saves first; if either step fails the block stays
            except BlockChanged as e:
                self._noted = e.now                  # its message says what the block is now: a second try lifts that
                raise
            except StateRefused:
                self._halt_for_block()               # a block implies a halt, also when it comes from here
                raise
            base = ("no baseline" if st.baseline is None
                    else f"baseline {st.baseline[1]} of {st.baseline[0]}")
            line = f"block cleared ({reason}); the halt stays ({st.halted}); {base}: check it before start_day"
            self.notes.append(line)
            return line

    # ---------------- the day ----------------
    @_cancels_buys_if_it_halts
    def start_day(self, force: bool = False, reason: str | None = None, accept_loss: bool = False) -> Decimal:
        """Record the start-of-day equity (the daily-loss baseline) for today's New York date. Refused while blocked.

        With any order working or unconfirmed, hand orders included, the account is read positions, balance, positions,
        and the baseline is taken from that balance only if the shares held are the same in both positions reads (the
        user, 2026-12-05). A buy and a sale that net out between the reads would still skew it (accepted)."""
        with self._lock:
            if not (reason is None or _text(reason)):
                raise ValueError(f"a reason must be text: {reason!r}")
            st = self._state
            blocked = self._blocked_now()
            if blocked is not None:
                raise RuntimeError(f"start_day is refused while new orders are blocked ({blocked}): clear_block first")
            today = self._now().astimezone(NY).date()
            same_day = bool(st.baseline and st.baseline[0] == today)
            if same_day and not force:
                raise RuntimeError(f"start_day() already ran for {today}; pass force=True and a reason to reset")
            if force:
                if not reason:
                    raise ValueError("force=True requires a reason (it is logged)")
                if st.halted is not None and st.halted.startswith("daily loss"):
                    raise RuntimeError("cannot force a new baseline while halted by the daily-loss limit; "
                                       "reset_halt() first, deliberately")
            refused = self._refusals
            resting = self._settle_orders()      # before the account reads: with nothing resting, nothing can fill
            if self._refusals != refused:        # a read's own save was refused: the block is set
                raise StateRefused("a save was refused while the day was being started: no baseline is taken")
            try:
                account, _, quotes, priced = self._read_set(Caller.GENERAL, again=bool(resting))
                twice = _twice(account.positions)
                if twice:
                    raise ValueError(f"cannot set baseline: {', '.join(twice)} listed twice in positions")
                marks, issues = self._marks(quotes, {p.symbol for p in account.positions}, priced)
                if issues:
                    raise ValueError("cannot set baseline: " + "; ".join(issues))
            except Exception as e:
                if resting:                      # say it loudly: this can go on for as long as the orders rest
                    left = ("today's earlier baseline stays" if same_day
                            else "until start_day succeeds nothing is bought and the day's loss is not watched")
                    self.notes.append(f"NO BASELINE TAKEN with orders working or unconfirmed ({resting}); {left}: "
                                      f"{type(e).__name__}: {e}"[:600])
                raise
            equity = account.cash + sum((p.quantity * marks[p.symbol] for p in account.positions), ZERO)
            if same_day and st.baseline[1] - equity >= self._cfg.max_daily_loss and not accept_loss:
                raise RuntimeError(f"today's loss ({st.baseline[1] - equity}) already reaches the daily limit: "
                                   "pass accept_loss=True to rebase deliberately")
            before = (st.baseline, list(st.baseline_history))
            st.baseline_history.append({"date": today.isoformat(), "equity": str(equity), "forced": bool(force),
                                        "reason": reason, "accepted_loss": bool(accept_loss)})
            st.baseline = (today, equity)
            try:
                self._save()
            except BaseException as e:  # a baseline that was not saved is not taken
                st.baseline, st.baseline_history = before[0], before[1]
                if isinstance(e, StateRefused):
                    self._halt_for_block()
                raise
            self._first_breach = None   # a new baseline clears a first breach (L2)
            if resting:
                self.notes.append(f"baseline {equity} taken with orders working or unconfirmed ({resting}): a buy and "
                                  "a sale between the reads would skew it"[:600])
            return equity

    def _settle_orders(self) -> str:
        """Read the open list, ask for the status of every listed order and settle what they say. Returns the names of
        the orders still working or unconfirmed ("" if there is none); a status read that fails leaves its order among
        them. Unlike ``reconcile`` it reports no finished exit, so none is lost to the operator."""
        orders = self._state.orders
        mark = orders.mark()
        self._read_open(Caller.GENERAL)
        until = self._now() + timedelta(seconds=self._status_seconds)
        problems: list[str] = []
        for entry in orders.counting():
            cid = entry.client_order_id
            if not cid:
                continue
            answer = self._status(cid, caller=Caller.GENERAL, until=until, problems=problems)
            if answer is NO_SUCH_ORDER:
                orders.expire(cid, answer, self._now(), self._cfg.calendar, read_since=mark)
            elif answer is not None:
                orders.status(cid, answer, self._now())
        self._save_quietly()
        if problems:
            self.notes.append(f"start_day: counted although unread: {'; '.join(problems)}"[:600])
        return ", ".join(e.client_order_id or "(no id)" for e in orders.counting())

    def _quotes(self, symbols: set[str]) -> dict:
        """Ask the price function once for each symbol. What it answers is copied at once, as (price, time); a failure
        is kept as the exception."""
        quotes: dict = {}
        for symbol in sorted(symbols):
            try:
                quote: Quote | None = self._price_fn(symbol)
                quotes[symbol] = (None, None) if quote is None else (quote.price, quote.as_of)
            except Exception as e:  # noqa: BLE001  (a price feed that fails is a missing price, never a stop)
                quotes[symbol] = e
        return quotes

    def _marks(self, quotes: dict, symbols: set[str], now: datetime) -> tuple[dict[str, Decimal], list[str]]:
        """The usable prices among ``quotes`` as of ``now``, and why each other one of ``symbols`` is not usable."""
        marks, issues = {}, []
        for symbol in sorted(symbols):
            answer = quotes[symbol]
            if isinstance(answer, Exception):
                issues.append(f"no market price for {symbol} ({type(answer).__name__})")
                continue
            price, as_of = answer
            try:
                if not _figure(price, MOST_SHARES) or price <= 0:
                    issues.append(f"no market price for {symbol}")
                    continue
                age = (now - as_of).total_seconds()
            except Exception as e:  # noqa: BLE001  (a price time that cannot be compared with is a missing price)
                issues.append(f"no market price for {symbol} ({type(e).__name__})")
                continue
            if age > self._cfg.max_quote_age_seconds:
                issues.append(f"stale price for {symbol} ({age:.0f}s old > {self._cfg.max_quote_age_seconds:.0f}s)")
            elif age < -5:
                issues.append(f"price timestamp for {symbol} is in the future")
            else:
                marks[symbol] = price
        return marks, issues
