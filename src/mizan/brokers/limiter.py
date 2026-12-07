"""Webull's rate limits, kept BEFORE a request is made (``docs/RISK-GUARD.md``, section 2). Only
``brokers/limited.py`` calls this, and only the new guard (``risk/new_guard.py``) uses that, and only the
replay, when asked, uses the guard.

The broker layer wraps EVERY HTTP request, each page included, in ``with limiter.request(call):``. Whoever drives
the broker says who is asking with ``with limiter.asking(...)``; anyone unnamed is ``Caller.GENERAL``.

- A request holds its place from when it is let through until a whole window after it ENDS (reply, error or
  give-up). Within one run of one process, a server counting arrivals therefore never sees more than the limit,
  however uneven the network. The exceptions: an emergency on a full long window (below); a request given up on that
  reaches the server later still; a restart, which forgets the reads made (order sends are restored); and a second
  process, which is not counted at all.
- A full SHORT window (no longer than ``longest_wait_seconds``) is waited out, whoever asks. Others are not held up
  meanwhile; who goes first among waiters is not decided.
- A full LONG window refuses the request, except for ``Caller.EMERGENCY``, which goes ahead and is counted.
- A window's ``reserve`` is the part of it that ``GENERAL`` may not use; ``emergency_reserve``, a part of that, is
  kept from ``SELL`` too, for ``EMERGENCY`` alone.
- ``fits`` says whether some requests would all find a place in the long windows now. It holds nothing.
- A refusal is a ``LimiterError`` raised on ENTERING the block, so that request was not sent. Nothing is retried.

The limits are configuration with no default: pass ``NO_LIMITS`` to say there are none. Webull's published figures
disagree and none is measured (``docs/broker-notes.md``), so ``WEBULL_STRICTEST`` takes the strictest of each.
Windows and deadlines run on ``monotonic`` (seconds), so a step of the computer's clock cannot empty a window;
``monotonic`` and ``sleep`` must move together. ``wall`` is used only to carry requests across a restart.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

MIN_SLEEP_SECONDS = 0.02  # longer than a coarse clock's step, so a real sleep always shows on the clock
MAX_SHORT_SLEEPS = 20     # in a row: a clock that only creeps cannot keep the caller here for ever


class Call(Enum):
    """The kinds of HTTP request that are limited."""

    ORDER_QUERY = "order query"      # open orders, order detail, order history
    BALANCE = "balance"
    POSITIONS = "positions"
    ACCOUNT_LIST = "account list"
    PREVIEW = "preview order"
    PLACE = "place order"
    CANCEL = "cancel order"
    MARKET_DATA = "market data"


class Caller(Enum):
    GENERAL = "general"        # buys, monitor(), public reads, and anyone who does not say
    SELL = "sell"              # an ordinary sell: may use a window's reserve
    EMERGENCY = "emergency"    # kill() and flatten(): may use the reserve, and is not stopped by a long window


class LimiterError(RuntimeError):
    """The request was stopped before it was made: it was not sent."""


class RateLimited(LimiterError):
    def __init__(self, call: Call, window: str | None, wait_seconds: float, why: str) -> None:
        super().__init__(f"{call.value}: {why}")
        self.call, self.window, self.wait_seconds = call, window, wait_seconds


class ClockStopped(LimiterError):
    """Waiting did not move the clock enough, so a place in a window may never come free."""


@dataclass(frozen=True)
class Window:
    """At most ``limit`` requests of the kinds in ``calls``, counted together, in any ``seconds``."""

    name: str
    calls: frozenset[Call]
    limit: int
    seconds: float
    reserve: int = 0            # kept from GENERAL
    emergency_reserve: int = 0  # of the reserve, kept from SELL too

    def __post_init__(self) -> None:
        if not self.calls:
            raise ValueError(f"window {self.name!r}: needs the calls it counts")
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError(f"window {self.name!r}: the limit must be a whole number of at least 1")
        if not (math.isfinite(self.seconds) and self.seconds > 0):
            raise ValueError(f"window {self.name!r}: the length must be a positive number of seconds")
        if type(self.reserve) is not int or not 0 <= self.reserve < self.limit:
            raise ValueError(f"window {self.name!r}: the reserve must be a whole number, at least 0 and less than "
                             "the limit")
        if type(self.emergency_reserve) is not int or not 0 <= self.emergency_reserve <= self.reserve:
            raise ValueError(f"window {self.name!r}: the emergency reserve must be a whole number, at least 0 and no "
                             "more than the reserve")

    def allowed(self, caller: Caller) -> int:
        """How many places of the window ``caller`` may use."""
        kept = {Caller.GENERAL: self.reserve, Caller.SELL: self.emergency_reserve, Caller.EMERGENCY: 0}
        return self.limit - kept[caller]


@dataclass(frozen=True)
class Limits:
    windows: tuple[Window, ...]
    longest_wait_seconds: float = 5.0  # a window no longer than this is waited out

    def __post_init__(self) -> None:
        names = [w.name for w in self.windows]
        if len(set(names)) != len(names):
            raise ValueError(f"window names must be unique: {names}")
        if not (math.isfinite(self.longest_wait_seconds) and self.longest_wait_seconds >= 0):
            raise ValueError("longest_wait_seconds must be a number >= 0")


NO_LIMITS = Limits(())

_ACCOUNT = frozenset({Call.BALANCE, Call.POSITIONS, Call.ACCOUNT_LIST})
_READS = _ACCOUNT | {Call.ORDER_QUERY}
_ORDERS = frozenset({Call.PLACE, Call.CANCEL, Call.PREVIEW})
# Seen 2026-11-24 and -25 (docs pages and support's reply); see broker-notes.md and the plan, section 2.
WEBULL_STRICTEST = Limits((
    Window("order queries", frozenset({Call.ORDER_QUERY}), 2, 2),
    # One figure for the three together (chosen 2026-11-26): the overview page says "10 per 30 s each".
    # 4 are kept from buys and monitor, 2 of them from sells too, for flatten and kill (chosen 2026-11-28).
    Window("account reads", _ACCOUNT, 10, 30, reserve=4, emergency_reserve=2),
    Window("all reads", _READS, 2, 1),
    # No limit is published for a preview: counting it with the orders is a guess.
    Window("orders per second", _ORDERS, 15, 1),
    Window("orders per minute", _ORDERS, 600, 60),
    Window("market data", frozenset({Call.MARKET_DATA}), 60, 60),
))


@dataclass
class _Made:
    ended: float | None = None  # on the monotonic clock; None: still in flight


class Limiter:
    def __init__(self, limits: Limits, monotonic: Callable[[], float], sleep: Callable[[float], None],
                 wall: Callable[[], datetime]) -> None:
        self._limits, self._monotonic, self._sleep, self._wall = limits, monotonic, sleep, wall
        self._horizon = max((w.seconds for w in limits.windows), default=0)
        self._made: dict[Call, list[_Made]] = {call: [] for call in Call}
        self._lock = threading.Lock()    # never held while sleeping or while a request is in flight
        self._local = threading.local()

    @contextmanager
    def asking(self, caller: Caller, within: float | None = None) -> Iterator[None]:
        """Requests this thread makes inside the block come from ``caller``. With ``within`` (seconds from now), a
        request that could only be let through later than that is refused. A figure below 0 is a deadline that has
        passed, the same as 0 (a caller counting down to a deadline reaches it), so it refuses what has to wait. An
        inner block replaces both until it ends."""
        if within is not None and not (type(within) in (int, float) and math.isfinite(within)):
            raise ValueError(f"within must be a number of seconds, not {within!r}")  # NaN is no deadline
        before = self._asked()
        self._local.asked = (caller, None if within is None else self._monotonic() + max(within, 0))
        try:
            yield
        finally:
            self._local.asked = before

    @contextmanager
    def request(self, call: Call) -> Iterator[None]:
        """Put ONE HTTP request inside this block. Entering waits out any full short window and raises
        ``LimiterError`` instead if the request may not be made. One block at a time per thread."""
        if getattr(self._local, "in_request", False):
            raise LimiterError(f"{call.value}: asked for inside another request, whose place may be the one needed")
        made = self._admit(call)
        self._local.in_request = True
        try:
            yield
        finally:
            self._local.in_request = False
            with self._lock:
                made.ended = self._monotonic()

    def fits(self, calls: Iterable[Call]) -> bool:
        """Would one request for each of ``calls`` (a kind may be named twice) find a place in every LONG window, for
        who is asking now? So none of them would be refused for a full window, or, for an emergency, none would go
        past a limit. Short windows are waited out and are not asked about, nor is a deadline. Nothing is held: it
        says how things stand, and another thread may take a place a moment later."""
        calls = list(calls)
        if not all(isinstance(call, Call) for call in calls):
            raise TypeError(f"fits needs kinds of request, not {calls!r}")
        caller, _ = self._asked()
        with self._lock:
            now = self._monotonic()
            self._tidy(now)
            for w in self._limits.windows:
                wanted = sum(call in w.calls for call in calls)
                if not wanted or w.seconds <= self._limits.longest_wait_seconds:
                    continue
                if len(self._taken(w, now)) + wanted > w.allowed(caller):
                    return False
        return True

    def made(self, call: Call) -> tuple[datetime, ...]:
        """When requests of this kind ended, on the wall clock, as far back as the longest window looks. One still
        in flight is given as now."""
        with self._lock:
            now, wall = self._monotonic(), self._wall()
            self._tidy(now)
            return tuple(sorted(wall - timedelta(seconds=0 if m.ended is None else now - m.ended)
                                for m in self._made[call]))

    def restore(self, call: Call, times: Iterable[datetime]) -> None:
        """Count requests made before a restart (order sends must stay counted across one), from ``made``. A time
        in the future (the computer's clock stepped back) counts as now."""
        times = list(times)
        if any(t.utcoffset() is None for t in times):
            raise ValueError("restore needs times that carry a UTC offset")
        with self._lock:
            now, wall = self._monotonic(), self._wall()
            self._made[call] += [_Made(now - max((wall - t).total_seconds(), 0.0)) for t in times]
            self._tidy(now)

    # ---------------- internals ----------------
    def _asked(self) -> tuple[Caller, float | None]:
        return getattr(self._local, "asked", (Caller.GENERAL, None))

    def _admit(self, call: Call) -> _Made:
        """Take a place for one request, in flight until the caller says it ended."""
        caller, deadline = self._asked()
        short = 0
        while True:
            with self._lock:                          # checking and taking a place is one step
                now = self._monotonic()
                self._tidy(now)
                wait, window = self._wait_for(call, caller, now)
                if window is not None:
                    wait = max(wait, MIN_SLEEP_SECONDS)
                if deadline is not None and now + wait > deadline:
                    raise RateLimited(call, window, wait, "it could not be made before the deadline")
                if window is None:
                    made = _Made()
                    self._made[call].append(made)
                    return made
            self._sleep(wait)                         # unlocked: others may ask, go and end meanwhile
            moved = self._monotonic() - now
            if moved <= 0:
                raise ClockStopped(f"{call.value}: slept {wait:g}s for window {window!r} and the clock did not move")
            short = short + 1 if moved < wait / 2 else 0   # losing a place to someone else is not counted
            if short > MAX_SHORT_SLEEPS:
                raise ClockStopped(f"{call.value}: {short} sleeps in a row moved the clock less than half as far as "
                                   "asked: it is not keeping up")

    def _tidy(self, now: float) -> None:
        """Forget what no window can see."""
        for call, made in self._made.items():
            self._made[call] = [m for m in made if m.ended is None or m.ended + self._horizon > now]

    def _wait_for(self, call: Call, caller: Caller, now: float) -> tuple[float, str | None]:
        """(seconds, window name) for the longest wait any full short window needs; (0, None) if the request may
        go now. Raises for a full long window."""
        longest, name = 0.0, None
        for w in self._limits.windows:
            if call not in w.calls:
                continue
            frees = self._taken(w, now)
            allowed = w.allowed(caller)
            if len(frees) < allowed:
                continue
            free_in = frees[len(frees) - allowed] - now
            if w.seconds > self._limits.longest_wait_seconds:
                if caller is Caller.EMERGENCY:
                    continue
                raise RateLimited(call, w.name, free_in,
                                  f"window {w.name!r} is full for a {caller.value} request ({allowed} per "
                                  f"{w.seconds:g}s); a place comes free in {free_in:.1f}s at the earliest")
            if free_in > longest:
                longest, name = free_in, w.name
        return longest, name

    def _taken(self, w: Window, now: float) -> list[float]:
        """When each place taken in ``w`` comes free, soonest first. One still in flight cannot sooner than a whole
        window from now."""
        frees = sorted((now if m.ended is None else m.ended) + w.seconds for kind in w.calls for m in self._made[kind])
        return [f for f in frees if f > now]
