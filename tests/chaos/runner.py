"""Plays a scenario against a guard and records the trace.

For the new guard each write of the state is noted with the ids of the unfinished orders it would put in the file,
read from the text itself: this knows the file's layout (chosen 2026-12-01).

The guard under test sits behind an adapter, one built on ``new_guard.NewGuardTarget`` (``new_guard_adapter``; the first
guard and its adapter were removed in step 4g). An adapter has ``disk_module`` (whose writes the disk fault fails), is built from
the world and a state path, and has ``start``, ``do``, ``restart`` and ``view``.

``settings["world"]``, which may be absent, may set ``refuse_repeated_ids``, ``page_size`` and ``call_seconds``
(how far the clock moves while each broker request is served).
"""
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.data.bars import Bar
from mizan.risk.config import Quote
from mizan.risk.session import NY, load_calendar

from chaos.broker import FaultyBroker, SimulatedCrash
from chaos.scenario import GUARD_ACTIONS
from chaos.sim import GTC_PREFIX, HAND_PREFIX, ChaosSim
from chaos.trace import StepRecord, Trace

CALENDAR = load_calendar()
CENT = Decimal("0.01")
DEEP = Decimal(10_000)   # bar volume that fills everything


class HarnessError(BaseException):
    """A bug in the harness itself, not a fault it injects. Not an ``Exception``, so no guard code and no state module
    can take it for an error of their own (it would pass for a refused save): the run stops."""


class _GuardDisk:
    """The disk under the module that saves the guard's state. It stands in for ``os`` there (fsync is skipped, for
    speed, and writes can be made to fail; everything else is the real ``os``) and, for the new guard's state module,
    for the check made before writing, which a "save" fault makes refuse. Every write is noted in the step's record.
    After ``die`` nothing more is written: the program has stopped, whatever its code does while unwinding."""

    def __init__(self) -> None:
        self.failing = self.dead = False
        self.record = None
        self.refusals: tuple = ()
        self.checked = 0          # the saves checked in this step
        self.pending = None       # the ids in the text that passed the check and is about to be written
        self.halting = None       # ...and whether that text holds a halt

    def begin(self, record, faults, failing: bool) -> None:
        self.record, self.failing, self.checked, self.pending, self.halting = record, failing, 0, None, None
        self.refusals = tuple(f for f in faults if f.method == "save")

    def end(self) -> None:
        self.begin(None, (), False)

    def die(self) -> None:
        self.dead = True

    def _wrote(self, kind: str) -> None:
        if self.record is not None:
            self.record.writes.append((len(self.record.calls), kind))
            self.record.held.append(self.pending)
            self.record.halts.append(self.halting)

    def proxy(self):
        def replace(src, dst):
            if self.failing:
                os.unlink(src)
                self._wrote("failed")
                raise OSError("injected: state file cannot be written")
            os.replace(src, dst)
            self._wrote("ok")
        return SimpleNamespace(**{**{name: getattr(os, name) for name in dir(os) if not name.startswith("__")},
                                  "fsync": lambda fd: None, "replace": replace})

    def checking(self, check):
        def checked(state, now):             # every save of the new guard comes through here first
            if self.dead:
                raise SimulatedCrash()
            self.checked += 1
            self.pending = self.halting = None
            try:
                text = check(state, now)
                if any(f.nth in (0, self.checked) for f in self.refusals):
                    raise ValueError("injected: the state cannot be written out")
            except MemoryError:
                raise
            except Exception:
                self._wrote("refused")
                raise
            try:
                data = json.loads(text)
                self.pending = frozenset(e["client_order_id"] for e in data["orders"]["entries"] if e["ended"] is None)
                self.halting = data["halted"] is not None
            except Exception as e:  # noqa: BLE001  (the layout of the saved text changed: this reader is out of date)
                raise HarnessError(f"the harness cannot read the order ids in the state text: {e!r}") from e
            return text
        return checked


@contextmanager
def _guard_disk(module):
    disk, real = _GuardDisk(), module.os
    check = getattr(module, "_checked_text", None)      # the new guard's state module has one
    module.os = disk.proxy()
    if check:
        module._checked_text = disk.checking(check)
    try:
        yield disk
    finally:
        module.os = real
        if check:
            module._checked_text = check


class World:
    """The clock, the market and the true book."""

    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.now = self.started = datetime.fromisoformat(settings["start"]).astimezone(NY)
        self.record = None                       # the step being played
        world = settings.get("world", {})
        self.call_seconds = world.get("call_seconds", 0)
        self.base = {s: Decimal(v) for s, v in settings["prices"].items()}
        self.prices = dict(self.base)
        self.no_price = None
        self._bars = 0
        self.sim = ChaosSim(Decimal(settings["cash"]), max_participation=Decimal("0.5"),
                            refuse_repeated_ids=world.get("refuse_repeated_ids", False),
                            page_size=world.get("page_size"))
        self.broker = FaultyBroker(self.sim, self.tick, self.timing)
        self.tick()
        for symbol, quantity in settings["holdings"].items():
            self.sim.place_order(OrderRequest(symbol, Side.BUY, OrderType.MARKET, Decimal(quantity),
                                              client_order_id=f"seed{symbol}"))
        self.tick()

    def quote(self, symbol):
        if symbol == self.no_price:
            return None
        if self.record is not None:
            self.record.quotes.append((symbol, self.now))
        return Quote(self.prices[symbol], self.now)

    # ---------------- the clock a limiter runs on, and the time a request takes ----------------
    def timing(self):
        asked = self.now
        if self.call_seconds:
            self.advance(self.now + timedelta(seconds=self.call_seconds))
        return asked, self.now

    def monotonic(self) -> float:
        return (self.now - self.started).total_seconds()

    def sleep(self, seconds: float) -> None:
        self.advance(self.now + timedelta(seconds=seconds))

    def tick(self, volume=DEEP) -> None:
        self._bars += 1
        self.sim.on_bars({s: Bar(f"t{self._bars:08d}", p, p, p, p, Decimal(volume))
                          for s, p in self.prices.items()})

    def advance(self, to: datetime) -> None:
        """Move the clock forward, ending each trading session whose close is passed."""
        day = self.now.date()
        while day <= to.date():
            if CALENDAR.is_trading_day(day):
                close = CALENDAR.session_open_close(day)[1]
                if self.now < close <= to:
                    self.sim.end_of_session()
            day += timedelta(days=1)
        self.now = to

    # ---------------- world actions ----------------
    def act(self, action: str, args: dict) -> None:
        if action == "tick":
            for symbol, percent in args.get("moves", {}).items():
                self.prices[symbol] = (self.base[symbol] * Decimal(percent) / 100).quantize(CENT)
            self.tick(args.get("volume", DEEP))
        elif action == "wait":
            self.advance(self.now + timedelta(seconds=args.get("seconds", 60)))
        elif action == "to_bell":
            if CALENDAR.is_trading_day(self.now.date()):
                bell = CALENDAR.session_open_close(self.now.date())[1] - timedelta(seconds=args.get("before", 3))
                if bell > self.now:
                    self.advance(bell)
        elif action == "close":
            after = self.now.replace(hour=16, minute=30, second=0)
            if after > self.now:
                self.advance(after)
        elif action == "next_day":
            self.advance((self.now + timedelta(days=1)).replace(hour=10, minute=0, second=0))
            if args.get("forget"):
                self.broker.forget_finished()
        elif action == "hand_cancel":
            hand = sorted(c for c in self.sim.working_ids() if c.startswith(HAND_PREFIX))
            if hand:
                self.sim.cancel_order(hand[args.get("pick", 0) % len(hand)])
        else:
            self._hand_order(action, args)

    def _hand_order(self, action: str, args: dict) -> None:
        symbol, quantity = args.get("symbol", "NVDA"), Decimal(args.get("qty", 1))
        cid = (GTC_PREFIX if args.get("gtc") else HAND_PREFIX) + args["cid"]
        if CALENDAR.closed_reason(self.now) or self.sim.knows(cid):
            return
        if action == "hand_sell":
            book = self.sim.snapshot()
            quantity = min(quantity, book.holding(symbol) - book.working_sells(symbol))  # a real broker's rule
            if quantity < 1:
                return
        order = _order(symbol, Side.SELL if action == "hand_sell" else Side.BUY,
                       args.get("type", "stop" if action == "hand_sell" else "limit"), quantity,
                       self.prices[symbol], cid)
        self.sim.place_order(order)


def _order(symbol, side, kind, quantity, price, cid) -> OrderRequest:
    """``kind``: market, limit (resting, away from the price) or stop (protective, below the price)."""
    sell = side is Side.SELL
    if kind == "market":
        return OrderRequest(symbol, side, OrderType.MARKET, Decimal(quantity), client_order_id=cid)
    if kind == "limit":
        limit = (price * Decimal("1.03" if sell else "0.99")).quantize(CENT)
        return OrderRequest(symbol, side, OrderType.LIMIT, Decimal(quantity), limit_price=limit, client_order_id=cid)
    stop = (price * Decimal("0.95" if sell else "1.03")).quantize(CENT)
    return OrderRequest(symbol, side, OrderType.STOP_LOSS, Decimal(quantity), stop_price=stop, client_order_id=cid)


def run(scenario, settings: dict, guard) -> Trace:
    """Play ``scenario`` (a sequence of ``Step``) from a fresh start against ``guard``. Deterministic. A release
    adapter returns ``(order id, whether it was released)`` from ``do``."""
    trace = Trace()
    with tempfile.TemporaryDirectory() as directory, _guard_disk(guard.disk_module) as disk:
        world = World(settings)
        if getattr(guard, "dies_on_crash", False):
            world.broker.on_crash = disk.die
        target = guard(world, Path(directory) / "state.json")
        target.start()
        for index, step in enumerate(scenario):
            record = StepRecord(index, step.action, step.args, world.now.date(),
                                CALENDAR.closed_reason(world.now) is None)
            world.no_price = record.no_price = step.no_price
            record.disk_fail, record.view_before = step.disk_fail, target.view()
            disk.begin(record, step.faults, step.disk_fail)
            world.record = record
            world.broker.begin_step(record, step.faults)
            if step.action in GUARD_ACTIONS:
                try:
                    done = target.do(step.action, step.args)
                    if step.action == "release":
                        record.released = done
                    elif step.action in ("monitor", "kill", "flatten", "reconcile"):
                        record.report = done
                except SimulatedCrash:
                    record.error = "crash"
                    disk.dead = False                       # the program that starts now can write
                    target.restart(reconcile=False)
                except Exception as e:  # noqa: BLE001  (a refusal or broker error is a normal outcome)
                    record.error = type(e).__name__
            else:
                world.act(step.action, step.args)
            world.broker.end_step()
            disk.end()
            world.no_price, world.record = None, None
            record.after, record.ended, record.view = world.sim.snapshot(), world.now, target.view()
            trace.steps.append(record)
        trace.harness_errors = list(world.broker.harness_errors)
    return trace
