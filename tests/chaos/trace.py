"""What happened in one run: every broker call the guard made, with the truth around it.

The fields with ``repr=False`` are for the checks of the new guard (``checks.py``): the first guard fills none of the
views, and they leave a trace's text as it was.
"""
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

from mizan.brokers.base import OrderRequest, OrderType, Side, TimeInForce

ZERO = Decimal(0)


@dataclass(frozen=True)
class WorkingOrder:
    symbol: str
    side: Side
    remaining: Decimal
    order_type: OrderType
    own_price: Decimal | None  # limit or stop price


@dataclass(frozen=True)
class Snapshot:
    """The TRUE book at one moment (never what the guard was told)."""

    held: dict
    working: dict   # id -> WorkingOrder
    prices: dict

    def holding(self, symbol: str) -> Decimal:
        return self.held.get(symbol, ZERO)

    def working_sells(self, symbol: str) -> Decimal:
        return sum((w.remaining for w in self.working.values()
                    if w.symbol == symbol and w.side is Side.SELL), ZERO)


@dataclass(frozen=True)
class Listed:
    """One order as the guard under test lists it."""

    cid: str                               # "": a row without a usable id
    symbol: str | None = None
    side: Side | None = None
    quantity: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    ended: str | None = None               # a finished exit: its final status, or "expired"; None: unfinished


@dataclass(frozen=True)
class View:
    """What the guard under test says of itself between two actions. It is the guard's own claim: the checks set it
    against what the broker wrapper saw."""

    listed: tuple = ()                     # of ``Listed``
    halted: str | None = None
    loss_halt: bool = False                # halted for the daily-loss limit
    blocked: str | None = None             # new orders are blocked because a state could not be saved
    baseline: tuple | None = None          # (date, equity) the daily-loss limit is judged against
    judged_at: datetime | None = None      # when a set of account reads was last judged (rule 4, L4)
    unreadable: bool = False               # the saved state could not be read at start: nothing is written over it
    marker: bool = False                   # the block is on disk beside the state file


@dataclass
class Call:
    method: str
    target: str | None = None           # order id, where the call has one
    outcome: str = "ok"                 # "ok" or the name of the exception the guard received
    reply: object = None                # status value, or the ids an open-order list returned
    fault: str | None = None            # the injected fault, if any
    before: Snapshot | None = None      # the truth just before the call (place and cancel only)
    order: OrderRequest | None = None   # place only
    reached_book: bool = False          # place only: the order is (now) known to the true book
    at: datetime | None = field(default=None, repr=False)     # when the request was made
    done: datetime | None = field(default=None, repr=False)   # when its reply left
    page: str | None = field(default=None, repr=False)        # open_orders only: the page asked for (None: the first)
    next_page: str | None = field(default=None, repr=False)   # ...and the token it gave (None: there is no more)
    not_day: tuple = field(default=(), repr=False)            # ...and the ids it showed as other than DAY orders
    status_code: int | None = field(default=None, repr=False)   # of a broker's refusal: its HTTP status
    says_duplicate: bool = field(default=False, repr=False)     # ...and whether it speaks of a repeated id
    data: object = field(default=None, repr=False)              # positions: {symbol: quantity}; balance: the cash


@dataclass
class StepRecord:
    index: int
    action: str
    args: dict
    date: date                          # New York date at the start of the step
    market_open: bool
    calls: list = field(default_factory=list)
    applied: list = field(default_factory=list)  # delayed effects applied: ("cancel" | "late_send", id)
    error: str | None = None            # exception the guard's method raised, or "crash"
    after: Snapshot | None = None
    ended: datetime | None = field(default=None, repr=False)  # the clock when the step was over
    disk_fail: bool = field(default=False, repr=False)        # the state file could not be written in this step
    view_before: View | None = field(default=None, repr=False)
    view: View | None = field(default=None, repr=False)       # after the step
    released: tuple | None = field(default=None, repr=False)  # a release asked for: (order id, whether it was done)
    report: object = field(default=None, repr=False)          # what ``monitor`` or ``kill`` returned (new guard)
    quotes: list = field(default_factory=list, repr=False)    # (symbol, time) of every price the guard was given
    no_price: str | None = field(default=None, repr=False)    # the symbol the world gave no price for in this step
    # Every write of the state: (how many calls had been made, "ok" | "failed" by the disk | "refused").
    writes: list = field(default_factory=list, repr=False)
    # For each of ``writes``, the ids of the unfinished orders it would put in the file; None where none was made out
    # (refused, or the first guard).
    held: list = field(default_factory=list, repr=False)
    # For each of ``writes``, whether it would put a halt in the file; None as for ``held``.
    halts: list = field(default_factory=list, repr=False)
    # A restart on a state file that the step made unreadable ("garbage"), moved away ("moved") or put back
    # ("repaired"); None if the restart found the file as it was.
    state_fault: str | None = field(default=None, repr=False)


@dataclass
class Trace:
    steps: list = field(default_factory=list)
    harness_errors: list = field(default_factory=list)  # a bug in the HARNESS: any entry invalidates the run

    def summary(self) -> tuple:
        """Comparable form, to show that a scenario replays identically."""
        return tuple((s.index, s.action, s.error,
                      tuple((c.method, c.target, c.outcome, str(c.reply), c.fault) for c in s.calls),
                      tuple(s.applied), sorted((k, str(v)) for k, v in s.after.held.items()),
                      sorted((k, str(w.remaining)) for k, w in s.after.working.items()))
                     for s in self.steps)
