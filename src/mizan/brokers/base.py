"""Broker-neutral interface. Strategy/risk/analytics depend on this, never on the Webull SDK."""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS = "STOP_LOSS"
    STOP_LOSS_LIMIT = "STOP_LOSS_LIMIT"
    # Trailing stops are NOT broker-native in Webull Malaysia's Trading API; deliberately absent.
    OTHER = "OTHER"  # only on an OpenOrder: a type Mizan does not know. An OrderRequest cannot carry it.


class TimeInForce(str, Enum):
    DAY = "DAY"
    GTC = "GTC"
    UNKNOWN = "UNKNOWN"  # the broker did not say, or said something else: never to be read as DAY


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


MIN_FRACTIONAL_NOTIONAL_USD = Decimal("5")
# Off by default: Webull's written reply says fractional orders are unsupported on the MY OpenAPI.
# Flip only if UAT proves otherwise (then update docs/DECISIONS.md D4).
ALLOW_FRACTIONAL = False


class OrderValidationError(ValueError):
    pass


class UnknownOrderError(KeyError):
    """Contract: ``Broker.order_status``/``cancel_order`` raise this ONLY for a definitive "no such order"
    answer from the broker. Timeouts, HTTP 429/5xx, auth failures and "not indexed yet" responses are NOT
    "unknown order": adapters must raise ``BrokerRequestError`` (or another error) for those.

    Even this answer does not show that an order is finished or never arrived (``docs/RISK-GUARD.md``,
    rule 2). The first guard still takes it, for an old enough send with no reply, as leave to re-send; that
    goes when the guard is replaced."""


class ReadOnlyBrokerError(RuntimeError):
    """An order-affecting call was attempted on a read-only (production) connection."""


class BrokerRequestError(RuntimeError):
    """The broker rejected or failed a request (wraps the SDK's exception so callers never import the SDK).
    ``status`` is the HTTP status when known."""

    def __init__(self, status: int | None, code: str | None, message: str | None) -> None:
        super().__init__(f"HTTP {status} {code} - {message}")
        self.status, self.code, self.message = status, code, message


def new_client_order_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    side: Side
    order_type: OrderType
    quantity: Decimal
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    est_price: Decimal | None = None  # used only to check the fractional US$5 minimum
    client_order_id: str = field(default_factory=new_client_order_id)

    def validate(self) -> None:
        if not self.symbol or not self.symbol.isalpha() or not self.symbol.isupper():
            raise OrderValidationError(f"bad US symbol: {self.symbol!r}")
        if self.quantity <= 0:
            raise OrderValidationError("quantity must be positive")
        for name in ("limit_price", "stop_price", "est_price"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise OrderValidationError(f"{name} must be > 0")
        ot = self.order_type
        if ot is OrderType.OTHER:
            raise OrderValidationError("order type OTHER only describes an order found at the broker")
        if ot in (OrderType.LIMIT, OrderType.STOP_LOSS_LIMIT) and self.limit_price is None:
            raise OrderValidationError(f"{ot.value} requires limit_price")
        if ot in (OrderType.STOP_LOSS, OrderType.STOP_LOSS_LIMIT) and self.stop_price is None:
            raise OrderValidationError(f"{ot.value} requires stop_price")
        if self.quantity % 1 != 0:
            if not ALLOW_FRACTIONAL:
                # Webull support (2026-11-24): MY OpenAPI orders are quantity-based, whole shares;
                # fractional/value-based orders are not supported. See docs/DECISIONS.md D4.
                raise OrderValidationError("fractional quantities are not supported by Webull Malaysia OpenAPI")
            # Fractional shares (older docs): market-only, minimum US$5 value.
            if ot is not OrderType.MARKET:
                raise OrderValidationError("fractional orders must be MARKET")
            if self.est_price is None or self.quantity * self.est_price < MIN_FRACTIONAL_NOTIONAL_USD:
                raise OrderValidationError("fractional order value must be >= US$5 (est_price required)")


@dataclass(frozen=True, kw_only=True)
class OpenOrder:
    """One order on the broker's open-order list. Not an ``OrderRequest``: no id is made up and nothing is
    validated, so an order Mizan could never have sent is still listed. An adapter passes the symbol as the broker's
    text, unchanged, and gives None only when there is none. It gives None for a side, quantity or price it cannot
    read, and an empty id if there is none it can use: it never drops the row. The first guard cannot yet handle any of
    those, or a repeated id (``docs/PLAN.md``, gate 13)."""

    client_order_id: str             # "": none that works for status and cancel
    symbol: str | None               # as the broker reports it
    side: Side | None
    order_type: OrderType            # OTHER: a type Mizan does not know
    quantity: Decimal | None         # what is STILL WORKING: total less filled
    time_in_force: TimeInForce
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None


@dataclass(frozen=True)
class Position:
    symbol: str
    quantity: Decimal
    avg_cost: Decimal


@dataclass(frozen=True)
class Balance:
    cash: Decimal
    buying_power: Decimal


@dataclass(frozen=True)
class AccountState:
    cash: Decimal
    buying_power: Decimal
    positions: tuple[Position, ...] = ()


@dataclass(frozen=True)
class OrderEvent:
    client_order_id: str
    status: OrderStatus
    filled_quantity: Decimal | None = None  # cumulative; None: not stated, which is not the same as zero
    avg_fill_price: Decimal | None = None
    message: str = ""


class Broker(ABC):
    """Execution adapter contract. 'Accepted' is not 'filled': fills arrive as OrderEvents.

    What the guard is being rebuilt to rely on (``docs/RISK-GUARD.md``). NOTHING here is verified
    against Webull yet (``docs/PLAN.md``, gate 11); ``tests/unit/test_broker_contract.py`` checks what a
    simulator can show.

    1. A position or balance read is never older than anything the broker has already returned, in any list,
       status or reply. A strong claim: an oversell is possible if it is false.
    2. A final status (filled, cancelled, rejected) never becomes working again.
    3. Mizan sends DAY orders for the regular session only (Webull: ``time_in_force=DAY``,
       ``support_trading_session=CORE``).
    4. A cancel not yet carried out is reported as working, and an accepted cancel REQUEST is not reported as
       cancelled.
    5. ``open_orders`` holds every working order, hand-placed ones included, across all pages.
       - Each carries what is still working and its time-in-force, and an id that works for ``order_status``
         and ``cancel_order``, the same on every read and after an amendment.
       - Nothing is left out: an unknown type is ``OrderType.OTHER``, an unknown time-in-force is
         ``TimeInForce.UNKNOWN`` (never DAY), a symbol Mizan does not trade is listed as reported, and one
         unreadable field never fails the whole list (see ``OpenOrder`` for how it is shown).
       - The open list and ``positions`` spell a symbol the same way. The order list matches plain capital letters
         only and takes any other spelling for unreadable.
       - Finished orders are filtered out.
       - An order working throughout a read of the list in pages is on at least one page (to be checked, gate 11).
       - A lagging list is tolerated only for orders the guard has already listed, and never for a row with no usable
         id, or a second row under one id: those are counted from the latest read only. Linked orders (one cancels
         the other) are listed separately. A list that goes back to an order's old size after it was raised leaves
         too few shares reserved (accepted; to be checked, gate 11).
    6. ``OrderEvent.filled_quantity`` is cumulative, and ``None`` (not stated) is distinct from zero.
    7. A repeated ``client_order_id`` never creates a second order and is not answered as a success.
    8. A cash account refuses a sell beyond the holding. Used only as a backstop.
    9. How a refusal is signalled is not yet known.
    10. Cancelling one order never cancels another.
    11. ``order_status`` raises on a status it cannot map: it never answers PENDING for one.
    12. ``positions``, ``balance``, ``order_status``, ``preview_order``, ``place_order`` and ``cancel_order`` each make
        at most one HTTP request per call, so that every request can be limited and counted. ``place_order`` raises
        ``LimiterError`` only if the order request was not sent.
    13. A broker wrapped by ``brokers/limited.py`` also has ``open_orders_page(page)``: one page of the open list for
        one request. None asks for the first page; it returns the rows and the next page's token, or None after the
        last. A broker whose list is one request returns all of it with None. A wrapper passes the method on, and
        never answers it with a list that takes more than one request. A class that changes ``open_orders`` changes
        this method with it: the limited broker refuses one that does not.
    """

    @abstractmethod
    def account_state(self) -> AccountState: ...

    @abstractmethod
    def positions(self) -> tuple[Position, ...]:
        """Positions alone: a sell needs no balance, and Webull limits the two reads separately."""

    @abstractmethod
    def balance(self) -> Balance:
        """Cash and buying power alone, one request. Where both are needed, read the positions first. The two answers
        are two moments: a fill between them is in one and not the other, and a sale between them shows its shares and
        its proceeds both, which overstates equity."""

    @abstractmethod
    def preview_order(self, order: OrderRequest) -> dict: ...

    @abstractmethod
    def place_order(self, order: OrderRequest) -> OrderEvent: ...

    @abstractmethod
    def cancel_order(self, client_order_id: str) -> OrderEvent: ...

    @abstractmethod
    def order_status(self, client_order_id: str) -> OrderEvent: ...

    @abstractmethod
    def open_orders(self) -> list[OpenOrder]:
        """Every order still working at the BROKER (including ones this process never sent: manual
        orders, earlier runs, resting GTC). The risk guard sizes exposure and the kill switch from this.
        See contract 5."""
