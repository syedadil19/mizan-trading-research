"""Local simulated broker (P2/P3). Implements ``Broker``; touches no network and no Webull SDK.

Driver convention (prevents look-ahead): for each bar, call ``on_bars``/``on_bar`` FIRST (this fills
orders accepted earlier), THEN show the bar to the strategy. Orders the strategy places afterwards
are filled from the NEXT bar. Bars must have strictly increasing ``ts`` per symbol, or the simulator
raises. Call ``end_of_session()`` once per real trading session.

Fill model (deliberately conservative):
- ``place_order`` only ACCEPTS. Nothing fills until a later bar; accepted != filled.
- MARKET fills at the bar's open (+ slippage against the trader, rounded to the cent against you).
- LIMIT: if the open is at or better than the limit, fills at the open plus slippage, capped at the limit.
  Otherwise it fills at the limit only if the bar trades THROUGH it (strict). ``limit_touch_fills=True``
  also fills on a mere touch. Participation uses the whole bar's volume (not just volume at the limit).
- STOP_LOSS stays triggered once touched: a partial fill's remainder keeps working at market on later bars.
- STOP_LOSS triggers when the stop is touched (buy: high >= stop, sell: low <= stop) and fills at the
  worse of open/stop (+ slippage), so gaps fill at the open, not the stop.
- STOP_LOSS_LIMIT triggers like a stop, then behaves as a LIMIT starting with the NEXT bar.
- ``max_participation`` caps the shares filled per SYMBOL per bar (across all orders) at that fraction of the
  bar's volume, producing PARTIAL fills; remainders keep working (and keep their reservation).
- A gap can make a buy cost more than was reserved: the order fills as many whole shares as the cash
  allows and the remainder is cancelled (or rejected if none is affordable). It is never dropped
  silently, so bad gap fills stay in the results.
- Cash account: no shorting, no margin. Cash and shares are reserved by working orders. Sale proceeds
  settle ``settlement_sessions`` sessions later (default T+1, counted by ``end_of_session`` calls):
  unsettled cash shows in ``cash`` but not in ``buying_power``.
- Limit/stop prices must sit on the $0.01 tick. Every order is DAY and is cancelled by ``end_of_session``.
- Commission is charged once per order (on its first fill) and folded into cost basis and P&L.
- NOT modelled: splits and dividends (feed adjusted prices), queue position, spread beyond
  ``slippage_bps``, market impact beyond the participation cap, good-faith/free-riding penalties.
Commission, slippage and the rest are INPUTS: construct with ``SimBroker.from_config`` from
``config/paper.yaml`` for realistic settings. The bare constructor defaults to ZERO costs, which is
flattering and meant for unit tests only.
A repeated identical request is answered with the order's status (an idempotent retry). The broker contract
(``brokers/base.py``, item 7) does not allow that: pass ``refuse_repeated_ids=True`` for a broker that
refuses it. Off by default because the first guard and its tests rely on the answer.
Every state change is appended to ``events`` and every fill to ``fills`` for audit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from mizan.brokers.base import (
    AccountState,
    Balance,
    Broker,
    OpenOrder,
    OrderEvent,
    OrderRequest,
    OrderStatus,
    OrderType,
    Position,
    Side,
    TimeInForce,
    UnknownOrderError,  # re-exported: tests import it from here
)
from mizan.data.bars import Bar

__all__ = ["SimBroker", "Fill", "DuplicateOrderIdError", "UnknownOrderError"]

ZERO = Decimal(0)
BPS = Decimal(10_000)
CENT = Decimal("0.01")


class DuplicateOrderIdError(ValueError):
    """Same client_order_id reused with a DIFFERENT request (an identical retry is idempotent), or reused at
    all when the simulator was built with ``refuse_repeated_ids``."""


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: Side
    quantity: Decimal
    price: Decimal
    commission: Decimal
    ts: str


@dataclass
class _Working:
    order: OrderRequest
    seq: int
    remaining: Decimal
    reserve_px: Decimal = ZERO            # per-share cash reserved (buys only)
    accepted_after: str | None = None     # last bar ts seen for the symbol when accepted
    triggered: bool = False               # stop orders only
    skip_bar_ts: str | None = None        # a just-triggered stop-limit is not evaluated on the same bar
    filled: Decimal = ZERO
    filled_value: Decimal = ZERO
    commission_charged: bool = False

    @property
    def vwap(self) -> Decimal | None:
        return self.filled_value / self.filled if self.filled else None


class SimBroker(Broker):
    def __init__(self, cash: Decimal, commission_per_trade: Decimal = ZERO, slippage_bps: Decimal = ZERO, *,
                 limit_touch_fills: bool = False, max_participation: Decimal | None = None,
                 settlement_sessions: int = 1, gap_reserve_buffer: Decimal = Decimal("0.02"),
                 refuse_repeated_ids: bool = False) -> None:
        if cash < 0 or commission_per_trade < 0 or slippage_bps < 0 or gap_reserve_buffer < 0:
            raise ValueError("cash, commission, slippage and reserve buffer must be >= 0")
        if max_participation is not None and not (ZERO < max_participation <= 1):
            raise ValueError("max_participation must be in (0, 1]")
        if settlement_sessions < 0:
            raise ValueError("settlement_sessions must be >= 0")
        self._settled = Decimal(cash)
        self._unsettled: list[tuple[int, Decimal]] = []   # (session of sale, net proceeds)
        self._session = 0
        self._commission = Decimal(commission_per_trade)
        self._slip = Decimal(slippage_bps) / BPS
        self._touch = limit_touch_fills
        self._max_part = max_participation
        self._settle_n = settlement_sessions
        self._buffer = Decimal(gap_reserve_buffer)
        self._refuse_repeats = refuse_repeated_ids
        self._pos: dict[str, tuple[Decimal, Decimal]] = {}  # symbol -> (qty, avg cost incl. buy commission)
        self._orders: dict[str, OrderRequest] = {}
        self._status: dict[str, OrderEvent] = {}
        self._working: dict[str, _Working] = {}
        self._last_close: dict[str, Decimal] = {}
        self._last_ts: dict[str, str] = {}
        self._last_volume: dict[str, Decimal | None] = {}
        self._bar_used: dict[str, Decimal] = {}             # shares already filled on the current bar, per symbol
        self._seq = itertools.count(1)
        self.realized_pnl = ZERO
        self.events: list[OrderEvent] = []
        self.fills: list[Fill] = []

    @property
    def has_costs(self) -> bool:
        """True when this simulator charges commission or slippage (zero-cost results flatter a strategy)."""
        return self._commission > 0 or self._slip > 0

    def liquidation_value(self, marks: dict[str, Decimal]) -> Decimal:
        """What the account would be worth after selling every position at ``marks`` with this simulator's own
        slippage and commission, counting unsettled proceeds as cash. Working orders are ignored. Used to
        compare runs net of the cost of getting out, so open positions cannot flatter a result."""
        value = self._settled + sum((amount for _, amount in self._unsettled), ZERO)
        for symbol, (qty, _) in self._pos.items():
            if qty > 0:
                value += qty * self._slipped(marks[symbol], False) - self._commission   # same rounding as a fill
        return value

    def positions_over_volume_cap(self) -> list[str]:
        """Positions too large to sell within the participation cap of the last bar: ``liquidation_value``
        assumes they go at once, so it is optimistic for them."""
        if self._max_part is None:
            return []
        out = []
        for symbol, (qty, _) in sorted(self._pos.items()):
            volume = self._last_volume.get(symbol)
            if qty > 0 and volume is not None and qty > int(volume * self._max_part):
                out.append(f"{symbol}: holding {qty}, one bar allows {int(volume * self._max_part)}")
        return out

    @property
    def slippage_fraction(self) -> Decimal:
        return self._slip

    def describe(self) -> dict[str, str]:
        """Every cost and fill assumption, for reports and experiment identity."""
        return {"commission_per_trade": str(self._commission), "slippage_bps": str(self._slip * BPS),
                "limit_touch_fills": str(self._touch), "max_participation": str(self._max_part),
                "settlement_sessions": str(self._settle_n), "gap_reserve_buffer": str(self._buffer)}

    @property
    def requires_volume(self) -> bool:
        """True when fills are capped by bar volume, so every bar fed to the simulator must carry volume."""
        return self._max_part is not None

    @classmethod
    def from_config(cls, cash: Decimal, cfg: dict) -> SimBroker:
        """Build from the ``sim:`` block of config/paper.yaml (all keys required, so nothing silently
        falls back to a flattering default)."""
        mp = cfg["max_participation"]
        return cls(Decimal(str(cash)),
                   commission_per_trade=Decimal(str(cfg["commission_per_trade_usd"])),
                   slippage_bps=Decimal(str(cfg["slippage_bps"])),
                   limit_touch_fills=bool(cfg["limit_touch_fills"]),
                   max_participation=None if mp is None else Decimal(str(mp)),
                   settlement_sessions=int(cfg["settlement_sessions"]),
                   gap_reserve_buffer=Decimal(str(cfg["gap_reserve_buffer"])))

    # ---------------- Broker interface ----------------
    def account_state(self) -> AccountState:
        positions, balance = self.positions(), self.balance()
        return AccountState(cash=balance.cash, buying_power=balance.buying_power, positions=positions)

    def balance(self) -> Balance:
        unsettled = sum((a for _, a in self._unsettled), ZERO)
        reserved = sum((self._res_cash(w) for w in self._working.values()), ZERO)
        return Balance(cash=self._settled + unsettled, buying_power=self._settled - reserved)

    def positions(self) -> tuple[Position, ...]:
        return tuple(Position(s, q, c) for s, (q, c) in sorted(self._pos.items()) if q > 0)

    def preview_order(self, order: OrderRequest) -> dict:
        order.validate()
        px = self._reference_price(order)
        notional = None if px is None else px * order.quantity
        return {"symbol": order.symbol, "side": order.side.value, "quantity": order.quantity,
                "est_price": px, "est_notional": notional, "est_commission": self._commission}

    def place_order(self, order: OrderRequest) -> OrderEvent:
        order.validate()
        existing = self._orders.get(order.client_order_id)
        if existing is not None:
            if existing != order or self._refuse_repeats:
                raise DuplicateOrderIdError(order.client_order_id)
            return self._status[order.client_order_id]  # idempotent retry: no second order
        self._orders[order.client_order_id] = order

        result = self._check_and_reserve(order)
        if isinstance(result, str):
            return self._emit(order.client_order_id, OrderStatus.REJECTED, message=result)
        self._working[order.client_order_id] = result
        return self._emit(order.client_order_id, OrderStatus.ACCEPTED)

    def cancel_order(self, client_order_id: str) -> OrderEvent:
        if client_order_id not in self._orders:
            raise UnknownOrderError(client_order_id)
        w = self._working.pop(client_order_id, None)
        if w is None:
            return self._status[client_order_id]  # already terminal: unchanged
        return self._emit(client_order_id, OrderStatus.CANCELLED, w.filled, w.vwap, "cancelled")

    def order_status(self, client_order_id: str) -> OrderEvent:
        try:
            return self._status[client_order_id]
        except KeyError:
            raise UnknownOrderError(client_order_id) from None

    def open_orders(self) -> list[OpenOrder]:
        """Working orders with their REMAINING quantity (a partly filled order is smaller than it was)."""
        return [self._listed(w.order, w.remaining) for w in self._working.values()]

    def open_orders_page(self, page: str | None) -> tuple[list[OpenOrder], str | None]:
        """The open list as the limited broker asks for it (contract 13). Here one page holds all of it."""
        if page is not None:
            raise ValueError(f"no such page of the open list: {page!r}")
        return self.open_orders(), None

    # ---------------- simulation clock ----------------
    def on_bar(self, symbol: str, bar: Bar) -> list[OrderEvent]:
        return self.on_bars({symbol: bar})

    def on_bars(self, bars: dict[str, Bar]) -> list[OrderEvent]:
        """Advance every symbol in ``bars`` to the same moment. Deterministic regardless of dict order:
        SELLs are evaluated before BUYs, each group in order of acceptance. Returns this call's events."""
        for symbol, bar in bars.items():
            last = self._last_ts.get(symbol)
            if last is not None and bar.ts <= last:
                raise ValueError(f"bar for {symbol} at {bar.ts!r} is not after the last one ({last!r})")
        start = len(self.events)
        self._bar_used = {}
        todo = sorted(((cid, w) for cid, w in self._working.items() if w.order.symbol in bars),
                      key=lambda cw: (cw[1].order.side is Side.BUY, cw[1].seq))
        for cid, w in todo:
            if cid in self._working:
                self._step(cid, w, bars[w.order.symbol])
        for symbol, bar in bars.items():
            self._last_close[symbol] = bar.close
            self._last_ts[symbol] = bar.ts
            self._last_volume[symbol] = bar.volume
        return self.events[start:]

    def end_of_session(self) -> list[OrderEvent]:
        """Cancel every working order (all orders are DAY), then advance the settlement clock."""
        start = len(self.events)
        for cid in list(self._working):
            w = self._working.pop(cid)
            self._emit(cid, OrderStatus.CANCELLED, w.filled, w.vwap, "day order expired")
        self._session += 1
        keep = []
        for sold_in, amount in self._unsettled:
            if self._session - sold_in >= self._settle_n:
                self._settled += amount
            else:
                keep.append((sold_in, amount))
        self._unsettled = keep
        return self.events[start:]

    # ---------------- internals ----------------
    def _listed(self, o: OrderRequest, quantity: Decimal) -> OpenOrder:
        """``o`` as it appears on the open-order list."""
        return OpenOrder(client_order_id=o.client_order_id, symbol=o.symbol, side=o.side, order_type=o.order_type,
                         quantity=quantity, time_in_force=self._time_in_force(o), limit_price=o.limit_price,
                         stop_price=o.stop_price)

    def _time_in_force(self, o: OrderRequest) -> TimeInForce:
        return TimeInForce.DAY  # every order here expires in end_of_session

    def _reference_price(self, o: OrderRequest) -> Decimal | None:
        if o.order_type is OrderType.LIMIT or o.order_type is OrderType.STOP_LOSS_LIMIT:
            return o.limit_price
        if o.order_type is OrderType.STOP_LOSS:
            return o.stop_price
        return self._last_close.get(o.symbol)

    def _res_cash(self, w: _Working) -> Decimal:
        if w.order.side is Side.SELL:
            return ZERO
        return w.remaining * w.reserve_px + (ZERO if w.commission_charged else self._commission)

    @staticmethod
    def _off_tick(p: Decimal | None) -> bool:
        return p is not None and p >= 1 and p % CENT != 0

    def _check_and_reserve(self, o: OrderRequest) -> _Working | str:
        if self._off_tick(o.limit_price) or self._off_tick(o.stop_price):
            return "price is not on the $0.01 tick"
        last = self._last_ts.get(o.symbol)
        if o.side is Side.SELL:
            held = self._pos.get(o.symbol, (ZERO, ZERO))[0]
            reserved = sum((w.remaining for w in self._working.values()
                            if w.order.symbol == o.symbol and w.order.side is Side.SELL), ZERO)
            if o.quantity > held - reserved:
                return "insufficient shares (no shorting in a cash account)"
            return _Working(o, next(self._seq), o.quantity, accepted_after=last)
        px = self._reference_price(o)
        if px is None:
            return "no reference price for market buy yet"
        # Market and plain-stop buys can fill above the reference price (gaps): reserve a buffer.
        if o.order_type in (OrderType.MARKET, OrderType.STOP_LOSS):
            px = px * (1 + self._buffer)
        need = o.quantity * px + self._commission
        available = self._settled - sum((self._res_cash(w) for w in self._working.values()), ZERO)
        if need > available:
            return "insufficient buying power (settled cash net of working orders)"
        return _Working(o, next(self._seq), o.quantity, reserve_px=px, accepted_after=last)

    def _emit(self, cid: str, status: OrderStatus, filled: Decimal = ZERO,
              price: Decimal | None = None, message: str = "") -> OrderEvent:
        ev = OrderEvent(cid, status, filled_quantity=filled, avg_fill_price=price, message=message)
        self._status[cid] = ev
        self.events.append(ev)
        return ev

    def _step(self, cid: str, w: _Working, bar: Bar) -> None:
        if w.accepted_after is not None and bar.ts <= w.accepted_after:
            return  # defence in depth: never fill on a bar that was already history when accepted
        o = w.order
        buy = o.side is Side.BUY
        ot = o.order_type
        price: Decimal | None = None

        if ot is OrderType.MARKET:
            price = self._slipped(bar.open, buy)
        elif ot is OrderType.LIMIT or (ot is OrderType.STOP_LOSS_LIMIT and w.triggered):
            if w.skip_bar_ts == bar.ts:
                return
            price = self._limit_fill(o.limit_price, bar, buy)
        elif ot is OrderType.STOP_LOSS and w.triggered:
            price = self._slipped(bar.open, buy)  # already stopped out: work the remainder at market
        elif ot in (OrderType.STOP_LOSS, OrderType.STOP_LOSS_LIMIT):
            touched = bar.high >= o.stop_price if buy else bar.low <= o.stop_price
            if not touched:
                return
            if ot is OrderType.STOP_LOSS_LIMIT:
                w.triggered, w.skip_bar_ts = True, bar.ts  # becomes a limit order from the next bar
                return
            w.triggered = True  # a partly filled stop must NOT go back to waiting if price bounces
            base = max(bar.open, o.stop_price) if buy else min(bar.open, o.stop_price)
            price = self._slipped(base, buy)
        if price is None:
            return
        self._execute(cid, w, price, bar)

    def _slipped(self, px: Decimal, buy: bool) -> Decimal:
        slipped = px * (1 + self._slip) if buy else px * (1 - self._slip)
        return slipped.quantize(CENT, rounding=ROUND_CEILING if buy else ROUND_FLOOR)  # cent against you

    def _limit_fill(self, limit: Decimal, bar: Bar, buy: bool) -> Decimal | None:
        if buy:
            if bar.open <= limit:  # marketable at the open: pays slippage like a market order, capped at the limit
                return min(limit, self._slipped(bar.open, True))
            touched = bar.low <= limit if self._touch else bar.low < limit
        else:
            if bar.open >= limit:
                return max(limit, self._slipped(bar.open, False))
            touched = bar.high >= limit if self._touch else bar.high > limit
        return limit if touched else None

    def _execute(self, cid: str, w: _Working, price: Decimal, bar: Bar) -> None:
        o = w.order
        buy = o.side is Side.BUY
        qty = w.remaining
        if self._max_part is not None:
            if bar.volume is None:
                raise ValueError(f"bar for {o.symbol} at {bar.ts!r} has no volume but max_participation is set")
            # the cap is per SYMBOL per bar, shared by every order that fills on it
            room = Decimal(int(bar.volume * self._max_part)) - self._bar_used.get(o.symbol, ZERO)
            qty = min(qty, max(ZERO, room))
        comm = ZERO if w.commission_charged else self._commission

        cash_limited = False
        if buy:
            others = sum((self._res_cash(x) for k, x in self._working.items() if k != cid), ZERO)
            affordable = Decimal(int(max(ZERO, self._settled - others - comm) // price))
            if affordable < qty:
                qty, cash_limited = affordable, True
        if qty <= 0:
            if cash_limited:  # a gap made even one share unaffordable: end the order, keep what filled
                del self._working[cid]
                if w.filled == 0:
                    self._emit(cid, OrderStatus.REJECTED, message="insufficient cash at fill (gap)")
                else:
                    self._emit(cid, OrderStatus.CANCELLED, w.filled, w.vwap, "remainder cancelled: cash gone (gap)")
            return  # otherwise the volume cap allowed 0 shares this bar: keep working

        value = qty * price
        if buy:
            self._settled -= value + comm
            held, avg = self._pos.get(o.symbol, (ZERO, ZERO))
            self._pos[o.symbol] = (held + qty, (held * avg + value + comm) / (held + qty))
        else:
            held, avg = self._pos[o.symbol]
            net = value - comm
            self._pos[o.symbol] = (held - qty, avg)
            self.realized_pnl += net - qty * avg
            if self._settle_n > 0:
                self._unsettled.append((self._session, net))
            else:
                self._settled += net
        w.commission_charged = True
        self._bar_used[o.symbol] = self._bar_used.get(o.symbol, ZERO) + qty
        w.remaining -= qty
        w.filled += qty
        w.filled_value += value
        self.fills.append(Fill(cid, o.symbol, o.side, qty, price, comm, bar.ts))

        if w.remaining == 0:
            del self._working[cid]
            self._emit(cid, OrderStatus.FILLED, w.filled, w.vwap)
        elif cash_limited:
            del self._working[cid]
            self._emit(cid, OrderStatus.CANCELLED, w.filled, w.vwap, "remainder cancelled: cash gone (gap)")
        else:
            self._emit(cid, OrderStatus.PARTIALLY_FILLED, w.filled, w.vwap)
