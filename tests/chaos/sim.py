"""The true book: ``SimBroker`` with changes the fault tests need, plus snapshots of what is really there."""
from decimal import Decimal

from mizan.brokers.base import OrderStatus, OrderType, Side, TimeInForce
from mizan.execution.sim_broker import SimBroker, _Working

from chaos.trace import Snapshot, WorkingOrder

ZERO = Decimal(0)
HAND_PREFIX = "hand"    # placed in the broker's own app, not through the guard
GTC_PREFIX = "handgtc"  # a hand order that survives the end of a session


def one_page(orders: list, page: str | None) -> tuple[list, str | None]:
    """The whole of ``orders`` as the only page there is."""
    if page is not None:
        raise ValueError(f"no such page of the open list: {page!r}")
    return orders, None


class Pages:
    """For a ``SimBroker``: the open list in pages of ``page_size`` rows (None: one page). A token is the id of the
    last order given and the next page starts after that order's place among all orders ever placed, so an order that
    finishes between two pages moves no other (contract 5)."""

    page_size: int | None = None

    def page_of(self, orders: list, page: str | None) -> tuple[list, str | None]:
        """The page of ``orders`` that ``page`` asks for."""
        if self.page_size is None:
            return one_page(orders, page)
        placed = {cid: place for place, cid in enumerate(self._orders)}
        after = -1 if page is None else placed[page]
        rest = sorted((o for o in orders if placed[o.client_order_id] > after),
                      key=lambda o: placed[o.client_order_id])
        rows = rest[:self.page_size]
        return rows, rows[-1].client_order_id if len(rest) > len(rows) else None

    def open_orders_page(self, page: str | None) -> tuple[list, str | None]:
        return self.page_of(self.open_orders(), page)


class ChaosSim(Pages, SimBroker):
    """Differs from ``SimBroker`` in these ways:

    - a SELL is ACCEPTED even if it exceeds the shares held, so that an oversell by the guard can be seen. It
      never goes short: at fill time it is cut to the shares held. (A real cash account should refuse it.)
    - orders whose id starts with ``GTC_PREFIX`` survive ``end_of_session`` and are listed as GTC;
    - it can give its open list in pages (``page_size``).

    Unless built with ``refuse_repeated_ids`` it also keeps ``SimBroker``'s idempotent answer to a repeated id, which
    contract 7 does not allow.
    """

    def __init__(self, *args, page_size: int | None = None, **kw) -> None:
        super().__init__(*args, **kw)
        self.page_size = page_size

    def _check_and_reserve(self, o):
        if o.side is Side.SELL:
            self._pos.setdefault(o.symbol, (ZERO, ZERO))
            return _Working(o, next(self._seq), o.quantity, accepted_after=self._last_ts.get(o.symbol))
        return super()._check_and_reserve(o)

    def _execute(self, cid, w, price, bar):
        if w.order.side is Side.SELL:
            held = self._pos.get(w.order.symbol, (ZERO, ZERO))[0]
            if held <= 0:
                del self._working[cid]
                status = OrderStatus.CANCELLED if w.filled else OrderStatus.REJECTED
                self._emit(cid, status, w.filled, w.vwap, "no shares left at fill")
                return
            w.remaining = min(w.remaining, held)
        super()._execute(cid, w, price, bar)

    def _time_in_force(self, o):
        return TimeInForce.GTC if o.client_order_id.startswith(GTC_PREFIX) else TimeInForce.DAY

    def end_of_session(self):
        kept = {cid: self._working.pop(cid) for cid in list(self._working) if cid.startswith(GTC_PREFIX)}
        events = super().end_of_session()
        self._working.update(kept)
        return events

    # ---- the truth, for the trace ----
    def held(self, symbol: str) -> Decimal:
        return self._pos.get(symbol, (ZERO, ZERO))[0]

    def working_ids(self) -> list[str]:
        return list(self._working)

    def knows(self, cid: str) -> bool:
        return cid in self._orders

    def snapshot(self) -> Snapshot:
        working = {}
        for cid, w in self._working.items():
            o = w.order
            own = o.limit_price if o.order_type in (OrderType.LIMIT, OrderType.STOP_LOSS_LIMIT) else o.stop_price
            working[cid] = WorkingOrder(o.symbol, o.side, w.remaining, o.order_type, own)
        return Snapshot({s: q for s, (q, _) in self._pos.items() if q}, working, dict(self._last_close))
