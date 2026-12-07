"""The failing broker the guard talks to. Every call is recorded; the injected faults come from the scenario.

The open list can be read whole or a page at a time. Each page is one "open_orders" call, recorded and faulted like
a whole read: ``nth`` counts pages, "stale" gives that page of an older list, and a fault that changes rows changes
the rows of its page. On a book with one page both ways answer alike.

The first guard reads no page, positions or balance, and the registered settings draw no fault of the new kinds. Not
modelled: an enforced read limit here (the new guard is driven through the limited broker; a rate limit appears as an
injected 429), threads, and the faults that break the broker contract (lagging positions, a final status turning
working, and so on).
"""
from collections import Counter
from dataclasses import replace

from mizan.brokers.base import (
    Broker,
    BrokerRequestError,
    OrderEvent,
    OrderStatus,
    OrderType,
    OrderValidationError,
    TimeInForce,
    UnknownOrderError,
)
from mizan.execution.sim_broker import DuplicateOrderIdError

from chaos.scenario import PARTIAL_VOLUME
from chaos.sim import one_page
from chaos.trace import Call

_CODES = {"fail": 500, "rate": 429, "refuse": 400, "refuse_rate": 429, "refuse_odd": 417}


class SimulatedCrash(BaseException):
    """The process dies inside a call. Not an ``Exception``, so the guard cannot catch it."""


class Injected(RuntimeError):
    """A connection failure with no reply: the caller cannot know what happened."""


class FaultyBroker(Broker):
    def __init__(self, sim, tick, timing=None) -> None:
        self.sim = sim
        self._tick = tick                # advances the market one bar
        self._timing = timing            # () -> (when a request is made, when it is answered); moves the clock
        self.on_crash = None             # called as a crash is raised, before any of the guard's code runs again
        self.harness_errors: list = []
        self.forgotten: set = set()
        self._delayed: list = []         # (due step, kind, payload)
        self._history: list = []         # (open orders, statuses) at the start of each step
        self._record = None
        self._faults: tuple = ()
        self._count: Counter = Counter()
        self._index = 0

    # ---------------- driven by the runner ----------------
    def begin_step(self, record, faults) -> None:
        self._record, self._faults, self._index = record, faults, record.index if record else 0
        self._count = Counter()
        self._history.append((list(self.sim.open_orders()), dict(self.sim._status)))

    def end_step(self) -> None:
        """Apply the cancels and sends that were delayed to the end of this step or earlier."""
        due = [d for d in self._delayed if d[0] <= self._index]
        self._delayed = [d for d in self._delayed if d[0] > self._index]
        for _, kind, payload in due:
            try:
                if kind == "cancel":
                    was_working = payload in self.sim.working_ids()
                    self.sim.cancel_order(payload)
                    if was_working:
                        self._record.applied.append(("cancel", payload))
                else:
                    self.sim.place_order(payload)
                    self._record.applied.append(("late_send", payload.client_order_id))
            except DuplicateOrderIdError:
                pass                     # the late copy of an id that was reused meanwhile: refused
            except UnknownOrderError:
                pass

    def forget_finished(self) -> None:
        """From now on the broker has no record of the orders that are finished today."""
        self.forgotten |= set(self.sim._status) - set(self.sim.working_ids())

    # ---------------- internals ----------------
    def _call(self, method, target=None, **kw):
        self._count[method] += 1
        call = Call(method, target, **kw)
        if self._timing is not None:
            call.at, call.done = self._timing()
        if self._record is not None:
            self._record.calls.append(call)
        fault = next((f for f in self._faults
                      if f.method == method and f.nth in (0, self._count[method])), None)
        if fault is not None:
            call.fault = fault.kind
            if fault.kind == "fill_first":
                self._tick()
            elif fault.kind == "partial_first":
                self._tick(PARTIAL_VOLUME)
        return call, fault

    def _serve(self, call, work):
        """Run ``work`` and record how it ended. An unexpected error is a harness bug: keep it visible, since
        the guard catches broad exceptions and would otherwise hide it."""
        try:
            return work()
        except SimulatedCrash:
            call.outcome = "SimulatedCrash"
            if self.on_crash:
                self.on_crash()
            raise
        except (Injected, BrokerRequestError, UnknownOrderError, OrderValidationError, DuplicateOrderIdError) as e:
            call.outcome = type(e).__name__
            if isinstance(e, BrokerRequestError):
                call.status_code = e.status
                call.says_duplicate = "DUPLICATE" in f"{e.code} {e.message}".upper()
            raise
        except Exception as e:
            call.outcome = type(e).__name__
            self.harness_errors.append(f"step {self._index} {call.method}: {e!r}")
            raise

    @staticmethod
    def _refuse(kind):
        raise BrokerRequestError(_CODES[kind], kind.upper(), "injected")

    def _lagged(self, delay):
        return self._history[max(0, len(self._history) - 1 - delay)]

    # ---------------- Broker interface ----------------
    def account_state(self):
        call, fault = self._call("account_state")

        def work():
            if fault and fault.kind in ("fail", "rate"):
                self._refuse(fault.kind)
            return self.sim.account_state()
        return self._serve(call, work)

    def positions(self):
        call, fault = self._call("positions")
        call.before = self.sim.snapshot() if hasattr(self.sim, "snapshot") else None

        def work():
            if fault and fault.kind in ("fail", "rate"):
                self._refuse(fault.kind)
            reply = self.sim.positions()
            call.data = {p.symbol: p.quantity for p in reply}
            return reply
        return self._serve(call, work)

    def balance(self):
        call, fault = self._call("balance")
        call.before = self.sim.snapshot() if hasattr(self.sim, "snapshot") else None

        def work():
            if fault and fault.kind in ("fail", "rate"):
                self._refuse(fault.kind)
            reply = self.sim.balance()
            call.data = reply.cash
            return reply
        return self._serve(call, work)

    def open_orders(self):
        call, fault = self._call("open_orders")
        return self._serve(call, lambda: self._list(call, fault, whole=True)[0])

    def open_orders_page(self, page):
        call, fault = self._call("open_orders")
        call.page = page
        return self._serve(call, lambda: self._list(call, fault, whole=False, page=page))

    def _list(self, call, fault, whole, page=None):
        """The rows of one open-list request, and the token of the next page."""
        kind, token = fault.kind if fault else None, None
        if kind in ("fail", "rate"):
            self._refuse(kind)
        if kind == "stale":
            orders = list(self._lagged(fault.delay)[0])
            if not whole:
                orders, token = getattr(self.sim, "page_of", one_page)(orders, page)
        elif whole:
            orders = self.sim.open_orders()
        else:
            orders, token = self.sim.open_orders_page(page)
        if kind == "ghost":
            done = [o for cid, o in self.sim._orders.items() if cid not in self.sim.working_ids()]
            orders = orders + [self.sim._listed(o, o.quantity) for o in done[-1:]]
        elif kind in ("no_id", "other", "double", "no_tif") and orders:
            first = orders[0]
            if kind == "no_id":
                first = replace(first, client_order_id="")
            elif kind == "other":
                first = replace(first, order_type=OrderType.OTHER, limit_price=None, stop_price=None)
            elif kind == "no_tif":
                first = replace(first, time_in_force=TimeInForce.UNKNOWN)
            orders = [first, *orders[1:]] + ([first] if kind == "double" else [])
        call.reply = tuple(o.client_order_id for o in orders)
        call.not_day = tuple(o.client_order_id for o in orders if o.time_in_force is not TimeInForce.DAY)
        call.next_page = token
        return orders, token

    def order_status(self, client_order_id):
        call, fault = self._call("order_status", client_order_id)

        def work():
            if fault and fault.kind in ("fail", "rate"):
                self._refuse(fault.kind)
            if client_order_id in self.forgotten:
                call.fault = "forgotten"
                raise UnknownOrderError(client_order_id)
            if fault and fault.kind == "unknown":
                raise UnknownOrderError(client_order_id)
            if fault and fault.kind == "stale":
                old = self._lagged(fault.delay)[1].get(client_order_id)
                if old is None:
                    raise UnknownOrderError(client_order_id)
                event = old
            else:
                event = self.sim.order_status(client_order_id)
            call.reply = event.status.value
            return event
        return self._serve(call, work)

    def place_order(self, order):
        call, fault = self._call("place_order", order.client_order_id, order=order)
        call.before = self.sim.snapshot()

        def work():
            kind = fault.kind if fault else None
            if kind == "crash_before":
                raise SimulatedCrash()
            if kind == "never":
                raise Injected("the send was lost")
            if kind == "late":
                self._delayed.append((self._index + fault.delay, "late_send", order))
                raise Injected("no reply; the order is still on its way")
            if kind in ("refuse", "refuse_rate", "refuse_odd"):
                self._refuse(kind)
            event = self.sim.place_order(order)   # a repeated identical id is answered idempotently
            call.reached_book = True
            call.reply = event.status.value
            if kind == "lost_reply":
                raise Injected("reply lost after the book accepted the order")
            if kind == "crash_after":
                raise SimulatedCrash()
            return event
        return self._serve(call, work)

    def cancel_order(self, client_order_id):
        call, fault = self._call("cancel_order", client_order_id)
        call.before = self.sim.snapshot()

        def work():
            kind = fault.kind if fault else None
            if client_order_id in self.forgotten or kind == "unknown":
                raise UnknownOrderError(client_order_id)
            if kind == "fail":
                raise Injected("cancel failed")
            if kind == "slow" and client_order_id in self.sim.working_ids():
                self._delayed.append((self._index + fault.delay, "cancel", client_order_id))
                call.reply = OrderStatus.PENDING.value
                return OrderEvent(client_order_id, OrderStatus.PENDING, message="cancel requested")
            event = self.sim.cancel_order(client_order_id)
            call.reply = event.status.value
            if kind == "lost_reply":
                raise Injected("reply lost after the cancel")
            if kind == "crash_after":
                raise SimulatedCrash()
            return event
        return self._serve(call, work)

    def preview_order(self, order):
        return self.sim.preview_order(order)
