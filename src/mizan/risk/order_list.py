"""The guard's one list of orders not yet proven finished (``docs/RISK-GUARD.md``, rule 2). Only
``new_guard.py`` uses it, which only the replay uses, when asked; the first guard keeps its own tracking.

Pure: it calls no broker, reads no clock and writes no file. The guard passes in each reply and the time it
arrived, and saves the list. Doubt always keeps an order listed and counted.

- An order JOINS when it is sent, or when a successful read of the open list shows it. A read that fails part way
  adds the ids it gave that are not known yet, and nothing else (``glimpsed``).
- It LEAVES only when a status read reports it final, when its send is definitely refused, when it is released,
  or when a DAY order expires. A cancel or place reply removes nothing.
- Release, expiry and how much an exit reserves rest on the latest read of the open list, which the list keeps itself
  (it is not saved). That read must be recorded after the operation asking took ``mark()``, after the order's send and,
  once that send is marked ended, after its end. The list numbers these events itself: the clock has no say. It cannot
  tell when a read was ASKED for: the caller asks after its mark and records the reply, once, before it sends anything.
- A finished exit (a sell from ``flatten``, known by its id) stays, counting nothing, until it has been reported.
  Once it holds a final status, no later read changes that.
- An order the open list shows without a usable id cannot be matched, asked about or cancelled. It is counted
  from the LATEST read only, and not saved.
- A field that cannot be read is None. Reads that disagree on an order's side leave it unknown.
- Symbols are matched letter for letter, so only plain capital letters are matched, as in an order Mizan sends. An
  order keeps every such symbol it was sent with or a read gave, and any other text ("NVDA ", "nvda", "NVDA.US",
  "BRK.B") marks it for good. It belongs to one share only with exactly one symbol and no mark; otherwise it may
  belong to any: a sell of it counts against every symbol, and it blocks buys.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import NewType

from mizan.brokers.base import OpenOrder, OrderEvent, OrderRequest, OrderStatus, OrderType, Side, TimeInForce
from mizan.risk.session import NY, MarketCalendar

ZERO = Decimal(0)
EXIT_PREFIX = "flatten"
MOST_SHARES = Decimal(10) ** 12  # a quantity or price above this is a fault: it counts as unreadable
FINAL = frozenset({OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED})


class Answer(Enum):
    NO_SUCH_ORDER = "no such order"  # the broker's definite answer; never proof that an order is finished


NO_SUCH_ORDER = Answer.NO_SUCH_ORDER
StatusAnswer = OrderEvent | Answer | None  # None: not read, or the read failed
ReadMark = NewType("ReadMark", int)  # a place among a list's reads and sends, from ``OrderList.mark``


class ReleaseRefused(ValueError):
    """The order may not be released, and stays listed."""


@dataclass(frozen=True)
class Ending:
    status: OrderStatus | None      # None: it expired and no read said how it ended
    filled: Decimal | None = None   # as stated; None: not stated, or unusable


@dataclass(frozen=True, kw_only=True)
class Entry:
    client_order_id: str              # "": the open list gave none that can be used
    symbols: frozenset[str]           # every plain symbol it was sent with or a read gave; none is ever dropped
    side: Side | None                 # None: cannot be read, and counts as both
    order_type: OrderType
    quantity: Decimal | None          # still working as last seen (as sent, if never seen); None: cannot be read
    time_in_force: TimeInForce        # once anything but DAY, it stays so
    limit_price: Decimal | None
    stop_price: Decimal | None
    joined: datetime
    foreign: bool = False                 # a read gave symbol text that cannot be matched: for good
    side_disputed: bool = False           # two reads disagreed on the side, so it stays unknown
    sent_quantity: Decimal | None = None  # as Mizan sent it, never changed; None: an order only seen
    sent: datetime | None = None          # when the send returned or was given up
    last_working: datetime | None = None  # when a read last showed it working
    cancel_asked: datetime | None = None
    send_refused_by_broker: bool = False  # an exit whose send the broker refused: an ending may be an earlier order's
    ended: Ending | None = None           # a finished exit not yet reported: it counts nothing

    @property
    def is_exit(self) -> bool:
        return self.client_order_id.startswith(EXIT_PREFIX)

    @property
    def symbol(self) -> str | None:
        """The one share it belongs to; None: it may belong to any."""
        if self.foreign or len(self.symbols) != 1:
            return None
        return next(iter(self.symbols))

    @property
    def ended_for_good(self) -> bool:
        """It holds a final status, not only an expiry."""
        return self.ended is not None and self.ended.status is not None


def answers(client_order_id: str, reply: object) -> bool:
    """Is ``reply`` an order event about the order asked for, with a real status? Anything else is no answer."""
    return (isinstance(reply, OrderEvent) and reply.client_order_id == client_order_id
            and isinstance(reply.status, OrderStatus))


def _aware(when: datetime) -> None:
    if when.utcoffset() is None:
        raise ValueError("the order list needs times that carry a UTC offset")


def _number(value: object) -> Decimal | None:
    """A quantity or price that can be counted with, else None."""
    if isinstance(value, Decimal) and value.is_finite() and ZERO < value <= MOST_SHARES:
        return value
    return None


def _stated_fill(value: object) -> Decimal | None:
    """A fill figure that can be counted with, zero included, else None."""
    if isinstance(value, Decimal) and value.is_finite() and ZERO <= value <= MOST_SHARES:
        return value
    return None


def _usable_id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _plain_symbol(value: object) -> bool:
    """A symbol that can be matched: plain capital letters, A to Z."""
    return isinstance(value, str) and value.isascii() and value.isalpha() and value.isupper()


def _listed(o: OpenOrder, now: datetime) -> Entry:
    """One row of the open list, with every field that cannot be used made unknown."""
    plain = _plain_symbol(o.symbol)
    return Entry(
        client_order_id=o.client_order_id if _usable_id(o.client_order_id) else "",
        symbols=frozenset({o.symbol}) if plain else frozenset(),
        foreign=not (plain or o.symbol is None or o.symbol == ""),
        side=o.side if isinstance(o.side, Side) else None,
        order_type=o.order_type if isinstance(o.order_type, OrderType) else OrderType.OTHER,
        quantity=_number(o.quantity),
        time_in_force=o.time_in_force if isinstance(o.time_in_force, TimeInForce) else TimeInForce.UNKNOWN,
        limit_price=_number(o.limit_price), stop_price=_number(o.stop_price), joined=now, last_working=now)


def _later(a: datetime | None, b: datetime) -> datetime:
    return b if a is None or b > a else a


def _seen_again(old: Entry, new: Entry) -> Entry:
    """``old`` updated by a later row of the open list."""
    disputed = old.side_disputed or (old.side is not None and new.side is not None and old.side != new.side)
    side = new.side if old.side is None else old.side  # an unreadable field does not erase a known one
    return replace(old, symbols=old.symbols | new.symbols, foreign=old.foreign or new.foreign,
                   side=None if disputed else side, side_disputed=disputed, order_type=new.order_type,
                   quantity=new.quantity, limit_price=new.limit_price, stop_price=new.stop_price, ended=None,
                   time_in_force=new.time_in_force if old.time_in_force is TimeInForce.DAY else old.time_in_force,
                   last_working=_later(old.last_working, new.last_working))


class OrderList:
    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}
        self._finals: dict[str, date] = {}       # ids that left as final -> the New York date they did
        self._nameless: tuple[Entry, ...] = ()   # rows of the latest read with no usable (or a repeated) id
        self._read: tuple[int, frozenset[str]] | None = None  # the latest read: its step, and the ids it showed
        self._step = 0                           # reads and sends are numbered, so their order needs no clock
        self._send_steps: dict[str, int] = {}    # id -> the step of its send, then of that send ending

    # ---------------- reading the list ----------------
    def get(self, client_order_id: str) -> Entry | None:
        return self._entries.get(client_order_id)

    def entries(self) -> tuple[Entry, ...]:
        """Everything listed, finished exits and rows without an id included."""
        return (*self._entries.values(), *self._nameless)

    def knows(self, client_order_id: str) -> bool:
        """Listed, or left as final today: an id that must not be used for a new send."""
        return client_order_id in self._entries or client_order_id in self._finals

    def counting(self) -> tuple[Entry, ...]:
        """Every order that counts toward caps or reserves shares: all but finished exits."""
        return tuple(e for e in self.entries() if e.ended is None)

    def reserving(self, symbol: str, held: Decimal, *,
                  read_since: ReadMark) -> tuple[tuple[Entry, Decimal], ...]:
        """The sells that reserve shares of ``symbol``, with how many each does. An exit counts as shown only if the
        list's latest open read, made since ``read_since`` (the mark of this operation), can speak for it and shows
        it. A sell of unreadable quantity reserves the whole holding, and so does an exit not shown, for the symbols
        it was sent or seen as. A sell that may belong to any share is counted too: for a symbol it never gave, by its
        quantity (an exit not shown that never gave any symbol: the whole holding). A ``symbol`` that cannot be
        matched raises: finding nothing under it would not show that nothing sells it."""
        if not _plain_symbol(symbol):
            raise ValueError(f"no order can be matched to the symbol {symbol!r}")
        self._check_mark(read_since)
        whole = max(held, ZERO)
        out = []
        for e in self.counting():
            named = symbol in e.symbols
            if e.side is Side.BUY or (e.symbol is not None and not named):
                continue
            unshown_exit = e.is_exit and e.client_order_id not in (self._shown_for(e, read_since) or ())
            everything = e.quantity is None or (unshown_exit and (named or not e.symbols))
            out.append((e, whole if everything else e.quantity))
        return tuple(out)

    def buys(self) -> tuple[Entry, ...]:
        """Everything that counts toward the exposure caps: buys, and orders whose side cannot be read."""
        return tuple(e for e in self.counting() if e.side is not Side.SELL)

    def buy_blockers(self) -> tuple[tuple[Entry, str], ...]:
        """Listed orders that stop every buy: any that may belong to any share, and a buy whose exposure cannot be
        worked out."""
        out = []
        for e in self.counting():
            needs_limit = e.order_type in (OrderType.LIMIT, OrderType.STOP_LOSS_LIMIT)
            if e.symbol is None:
                why = "no one symbol can be read for it"
            elif e.side is Side.SELL:
                continue
            elif e.quantity is None:
                why = "its quantity cannot be read"
            elif needs_limit and e.limit_price is None:
                why = "its limit price cannot be read"
            elif e.order_type is OrderType.STOP_LOSS and e.stop_price is None:
                why = "its stop price cannot be read"
            elif e.order_type is OrderType.OTHER and e.limit_price is None and e.stop_price is None:
                why = "it is of an unknown type and shows no price"
            else:
                continue
            out.append((e, why))
        return tuple(out)

    def unattributed(self) -> tuple[Entry, ...]:
        """Orders that may belong to any share: ``reserving`` counts their sells and they block buys. To be named."""
        return tuple(e for e in self.counting() if e.symbol is None)

    def ended_exits(self) -> tuple[Entry, ...]:
        return tuple(e for e in self._entries.values() if e.ended is not None)

    def mark(self) -> ReadMark:
        """Take this when an operation begins, before it reads anything, and pass it as ``read_since``: only a read
        recorded after it speaks for that operation. A mark belongs to this list, not to one loaded later."""
        return ReadMark(self._step)

    def _check_mark(self, read_since: object) -> None:
        """A mark is a whole number from ``mark()`` of this list: nothing else (``None``, ``True``, a fraction, a
        negative figure, or one ahead of this list's own reads) may stand for "since the operation began"."""
        if type(read_since) is not int:
            raise TypeError(f"read_since must be a mark from mark(), not {read_since!r}")
        if not 0 <= read_since <= self._step:
            raise ValueError(f"read_since {read_since} is no mark of this list (it has made {self._step} reads and "
                             "sends)")

    def _next_step(self) -> int:
        self._step += 1
        return self._step

    # ---------------- joining ----------------
    def sending(self, order: OrderRequest, now: datetime, *, exit_order: bool = False) -> None:
        """Call BEFORE the send (and save). Every Mizan order is a DAY order (contract 3). An order that could not
        be sent, or would not load back, raises and is not listed. ``exit_order``: it is ``flatten``'s sell, and
        only such an order has an id starting ``flatten``."""
        _aware(now)
        if not isinstance(order.side, Side) or not isinstance(order.order_type, OrderType):
            raise ValueError(f"side {order.side!r} or type {order.order_type!r} is not one of the listed kinds")
        for name in ("quantity", "limit_price", "stop_price"):
            value = getattr(order, name)
            if (value is not None or name == "quantity") and _number(value) is None:
                raise ValueError(f"{name} {value!r} is not a usable Decimal")
        order.validate()
        if not _plain_symbol(order.symbol):
            raise ValueError(f"symbol {order.symbol!r} is not in plain capital letters")
        if not _usable_id(order.client_order_id) or self.knows(order.client_order_id):
            raise ValueError(f"order id {order.client_order_id!r} is empty, listed already or finished today")
        if order.client_order_id.startswith(EXIT_PREFIX) != exit_order:
            raise ValueError(f"order id {order.client_order_id!r}: an exit's id, and no other, starts {EXIT_PREFIX!r}")
        if exit_order and order.side is not Side.SELL:
            raise ValueError("an exit is a sell")
        self._entries[order.client_order_id] = Entry(
            client_order_id=order.client_order_id, symbols=frozenset({order.symbol}), side=order.side,
            order_type=order.order_type, quantity=order.quantity, sent_quantity=order.quantity,
            time_in_force=TimeInForce.DAY, limit_price=order.limit_price, stop_price=order.stop_price, joined=now)
        self._send_steps[order.client_order_id] = self._next_step()

    def send_ended(self, client_order_id: str, now: datetime) -> None:
        """The send call returned, or was given up. Expiry of an order never seen counts from here, and only a read
        recorded after this can speak for the order."""
        _aware(now)
        e = self._entries.get(client_order_id)
        if e is not None:
            self._entries[client_order_id] = replace(e, sent=_later(e.sent, now))
            self._send_steps[client_order_id] = self._next_step()

    def seen(self, orders: Iterable[OpenOrder], now: datetime) -> None:
        """A SUCCESSFUL read of the whole open list, at the time it returned."""
        _aware(now)
        rows = [_listed(o, now) for o in orders]
        self._forget_old_finals(now)
        nameless, shown = [], set()
        for row in rows:
            cid = row.client_order_id
            if not cid or cid in shown:              # a second row under one id is counted too, not merged away
                nameless.append(replace(row, client_order_id=""))
                continue
            shown.add(cid)
            if cid in self._finals:                  # a lagging list: it has already left as final
                continue
            old = self._entries.get(cid)
            if old is not None and old.ended_for_good:  # the same, a day or more later
                continue
            self._entries[cid] = row if old is None else _seen_again(old, row)
        self._nameless = tuple(nameless)
        self._read = (self._next_step(), frozenset(shown))

    def glimpsed(self, orders: Iterable[OpenOrder], now: datetime) -> None:
        """The rows of a read of the open list that FAILED part way. Each id not known yet joins, as from a whole read.
        Nothing listed is changed or removed, and no read is counted: these rows speak for nothing, and those without
        a usable id are not kept (the next whole read counts them). Of two rows under one new id the first is kept."""
        _aware(now)
        rows = [_listed(o, now) for o in orders]
        self._forget_old_finals(now)
        for row in rows:
            cid = row.client_order_id
            if cid and cid not in self._entries and cid not in self._finals:
                self._entries[cid] = row

    # ---------------- staying and leaving ----------------
    def status(self, client_order_id: str, answer: StatusAnswer, now: datetime) -> bool:
        """A status read. True if it reported the order final, which stops it counting. "No such order", a failed
        read and a reply about another order change nothing. An exit that had only expired takes whatever the status
        now says: final, or working and counting again."""
        _aware(now)
        e = self._entries.get(client_order_id)
        if e is None or e.ended_for_good or not answers(client_order_id, answer):
            return False
        if answer.status not in FINAL:
            self._entries[client_order_id] = replace(e, ended=None, last_working=_later(e.last_working, now))
            return False
        self._finish(e, answer, now)
        return True

    def cancel_asked(self, client_order_id: str, now: datetime) -> None:
        """A cancel was asked for. It removes nothing."""
        _aware(now)
        e = self._entries.get(client_order_id)
        if e is not None:
            self._entries[client_order_id] = replace(e, cancel_asked=now)

    def send_refused(self, client_order_id: str, *, nothing_was_sent: bool) -> bool:
        """The send was definitely refused; True if that removed the order. For an exit only an error raised before
        anything was sent counts (``nothing_was_sent``): a broker's refusal is noted and the exit stays. An order a
        read has shown working is never removed."""
        e = self._entries.get(client_order_id)
        if e is None:
            return False
        if e.is_exit and not nothing_was_sent:
            self._entries[client_order_id] = replace(e, send_refused_by_broker=True)
            return False
        if e.last_working is not None or e.ended is not None:
            return False
        del self._entries[client_order_id]
        return True

    def expire(self, client_order_id: str, answer: StatusAnswer, now: datetime, calendar: MarketCalendar, *,
               read_since: ReadMark) -> bool:
        """Expire a DAY order that the latest open read does not show and the status read calls "no such order",
        once a session has closed since it was last seen working (never seen: since its send ended). True if it did.
        ``read_since`` is the mark of this operation (``mark``): an older read expires nothing. An expired exit stays,
        counting nothing, until reported."""
        _aware(now)
        self._check_mark(read_since)
        e = self._entries.get(client_order_id)
        if e is None or e.ended is not None or e.time_in_force is not TimeInForce.DAY or answer is not NO_SUCH_ORDER:
            return False
        shown = self._shown_for(e, read_since)
        if shown is None or client_order_id in shown:
            return False
        times = [t for t in (e.sent, e.last_working) if t is not None]
        if not times or not calendar.day_order_may_expire(max(times), now):
            return False
        if e.is_exit:
            self._entries[client_order_id] = replace(e, ended=Ending(None))
        else:
            del self._entries[client_order_id]
        return True

    def release(self, client_order_id: str, answer: StatusAnswer, now: datetime, reason: str, override: bool = False,
                *, read_since: ReadMark) -> Entry:
        """The operator removes an order they have verified at the broker. Needs an open read made since
        ``read_since`` (the mark of this operation, ``mark``) that does not show it, and a status that is final or
        "no such order"; ``override`` only when the status read failed. An exit released as final stays, counting
        nothing, until reported. Returns the order, for the log. The guard must never send that id again."""
        _aware(now)
        self._check_mark(read_since)
        e = self._entries.get(client_order_id)
        if not reason.strip():
            raise ReleaseRefused("a release needs a reason")
        if e is None or e.ended is not None:
            raise ReleaseRefused(f"{client_order_id!r} is not an unfinished listed order")
        shown = self._shown_for(e, read_since)
        if shown is None:
            raise ReleaseRefused(f"no open list read in this operation can speak for {client_order_id!r}: it may be "
                                 "working")
        if client_order_id in shown:
            raise ReleaseRefused(f"{client_order_id!r} is on the open list: it is working")
        final = answers(client_order_id, answer) and answer.status in FINAL
        if answers(client_order_id, answer) and not final:
            raise ReleaseRefused(f"{client_order_id!r} reports {answer.status.value}: it is working")
        if not (final or answer is NO_SUCH_ORDER or override):
            raise ReleaseRefused(f"the status of {client_order_id!r} could not be read: release needs the override")
        if not final:
            del self._entries[client_order_id]
            return e
        self._finish(e, answer, now)
        return self._entries.get(client_order_id, e)

    def reported(self, client_order_id: str) -> None:
        """How a finished exit ended has been reported: drop it."""
        e = self._entries.get(client_order_id)
        if e is not None and e.ended is not None:
            del self._entries[client_order_id]

    def _finish(self, e: Entry, answer: OrderEvent, now: datetime) -> None:
        """A final status of ``e``: it leaves, or stays as a finished exit to be reported."""
        self._forget_old_finals(now)
        self._finals[e.client_order_id] = now.astimezone(NY).date()
        if e.is_exit:
            ending = Ending(answer.status, _stated_fill(answer.filled_quantity))
            self._entries[e.client_order_id] = replace(e, ended=ending)
        else:
            del self._entries[e.client_order_id]

    def _shown_for(self, e: Entry, read_since: ReadMark) -> frozenset[str] | None:
        """The ids the latest open read showed, if it can speak for ``e``: recorded after ``read_since``, after ``e``
        was sent and, once its send is marked ended, after that. None: it cannot. Times are not compared: a clock that
        was ahead must not stop a release, and one that stands still must not let an older read pass."""
        if self._read is None:
            return None
        step, shown = self._read
        if step <= read_since or step < self._send_steps.get(e.client_order_id, 0):
            return None
        return shown

    def _forget_old_finals(self, now: datetime) -> None:
        today = now.astimezone(NY).date()
        self._finals = {cid: day for cid, day in self._finals.items() if day >= today}

    # ---------------- saving ----------------
    def to_dict(self) -> dict:
        return {"entries": [_entry_to_dict(e) for e in self._entries.values()],
                "finals": {cid: day.isoformat() for cid, day in self._finals.items()}}

    @classmethod
    def from_dict(cls, data: object, now: datetime) -> OrderList:
        """Rebuild a saved list; anything malformed, or that the list never makes, raises. An order never seen whose
        send was not saved as ended (the program stopped mid-send) is taken to have been given up ``now``: SAVE the
        list after loading, or each restart moves that time and the order never expires. No open read comes back."""
        _aware(now)
        out = cls()
        try:
            _exact_keys(data, ("entries", "finals"))
            for raw in _items(data, "entries", list):
                e = _entry_from_dict(raw)
                if e.client_order_id in out._entries:
                    raise ValueError(f"order {e.client_order_id!r} listed twice")
                if e.sent is None and e.last_working is None:
                    e = replace(e, sent=now)
                out._entries[e.client_order_id] = e
            for cid, day in _items(data, "finals", dict).items():
                if not _usable_id(cid):
                    raise ValueError("empty id among the finished ones")
                if cid in out._entries and not out._entries[cid].ended_for_good:
                    raise ValueError(f"order {cid!r} is both unfinished and finished")
                out._finals[cid] = date.fromisoformat(day)
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as e:
            raise ValueError(f"malformed order list ({e!r})") from e
        return out


_TIMES = ("joined", "sent", "last_working", "cancel_asked")
_NUMBERS = ("quantity", "sent_quantity", "limit_price", "stop_price")
_FLAGS = ("foreign", "side_disputed", "send_refused_by_broker")
_ENTRY_KEYS = ("client_order_id", "symbols", "side", "order_type", "time_in_force", "ended",
               *_TIMES, *_NUMBERS, *_FLAGS)


def _items(data: object, key: str, kind: type):
    value = data[key]
    if not isinstance(value, kind):
        raise TypeError(f"{key} is not a {kind.__name__}")
    return value


def _exact_keys(data: object, keys: tuple[str, ...]) -> None:
    """A saved record holds these keys and no other: one that would be ignored may have meant something."""
    if not isinstance(data, dict) or set(data) != set(keys):
        raise ValueError(f"expected exactly the keys {sorted(keys)}, found {data!r}")


def _entry_to_dict(e: Entry) -> dict:
    out = {"client_order_id": e.client_order_id, "symbols": sorted(e.symbols),
           "side": None if e.side is None else e.side.value, "order_type": e.order_type.value,
           "time_in_force": e.time_in_force.value, "ended": None}
    for name in _FLAGS:
        out[name] = getattr(e, name)
    for name in _NUMBERS:
        out[name] = None if getattr(e, name) is None else str(getattr(e, name))
    for name in _TIMES:
        out[name] = None if getattr(e, name) is None else getattr(e, name).isoformat()
    if e.ended is not None:
        out["ended"] = {"status": None if e.ended.status is None else e.ended.status.value,
                        "filled": None if e.ended.filled is None else str(e.ended.filled)}
    return out


def _saved_number(value: object, zero_allowed: bool = False) -> Decimal | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"not a saved number: {value!r}")
    number = Decimal(value)
    if zero_allowed and number == ZERO:
        return number
    if _number(number) is None:
        raise ValueError(f"not a usable number: {value!r}")
    return number


def _saved_time(value: object) -> datetime | None:
    if value is None:
        return None
    when = datetime.fromisoformat(value)
    _aware(when)
    return when


def _entry_from_dict(d: dict) -> Entry:
    _exact_keys(d, _ENTRY_KEYS)
    cid, symbols = d["client_order_id"], d["symbols"]
    if not _usable_id(cid):
        raise ValueError(f"bad id: {cid!r}")
    if not (isinstance(symbols, list) and all(map(_plain_symbol, symbols)) and len(set(symbols)) == len(symbols)):
        raise ValueError(f"bad symbols: {symbols!r}")
    flags = {name: d[name] for name in _FLAGS}
    if not all(isinstance(value, bool) for value in flags.values()):
        raise ValueError(f"order {cid!r} has a mark that is not true or false: {flags!r}")
    times = {name: _saved_time(d[name]) for name in _TIMES}
    if times["joined"] is None:
        raise ValueError(f"order {cid!r} has no time it joined")
    ended = d["ended"]
    if ended is not None:
        _exact_keys(ended, ("status", "filled"))
        ended = Ending(None if ended["status"] is None else OrderStatus(ended["status"]),
                       _saved_number(ended["filled"], zero_allowed=True))
        if ended.status is not None and ended.status not in FINAL:
            raise ValueError(f"order {cid!r} ended as {ended.status.value}")
        if ended.status is None and ended.filled is not None:
            raise ValueError(f"order {cid!r} expired, yet states a fill")
    e = Entry(client_order_id=cid, symbols=frozenset(symbols), side=None if d["side"] is None else Side(d["side"]),
              order_type=OrderType(d["order_type"]), time_in_force=TimeInForce(d["time_in_force"]),
              ended=ended, **flags, **times,
              **{name: _saved_number(d[name]) for name in _NUMBERS})
    if e.side_disputed and e.side is not None:
        raise ValueError(f"order {cid!r} has a disputed side with a value")
    if not e.is_exit and (e.ended is not None or e.send_refused_by_broker):
        raise ValueError(f"order {cid!r} is no exit, yet is marked as one")
    return e
