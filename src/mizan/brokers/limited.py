"""A broker whose every request goes through the limiter first (``docs/RISK-GUARD.md``, section 2). Only
the new guard (``risk/new_guard.py``) uses it, and only the replay, when asked, uses that.

It counts one request for each call it passes on, taking the broker to make at most one (contract 12; unverified,
gate 11); ``account_state`` is two such calls. It reads the open-order list only through ``open_orders_page``, one page
per request, so each page is limited and counted by itself (contract 13). A broker is refused unless that method is
one of its class's own and goes with its ``open_orders``: one that passed neither on, or changed the list and inherited
the pages, would otherwise hide requests. Who is asking, and by when, is set on the limiter by whoever drives the
broker (``limiter.asking``). A ``LimiterError`` means the request it was raised for was not sent; for the open list,
earlier pages were.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from mizan.brokers.base import (
    AccountState,
    Balance,
    Broker,
    BrokerRequestError,
    OpenOrder,
    OrderEvent,
    OrderRequest,
    Position,
)
from mizan.brokers.limiter import Call, Limiter

MOST_PAGES = 100  # of one open-order list: more than that is a fault, not a long list
Reply = TypeVar("Reply")


def _pages_go_with_the_list(inner: object) -> bool:
    """Is ``open_orders_page`` a method of ``inner``'s class, given by that class or by one at least as close to it as
    the class giving ``open_orders``? Not seen: what the method itself does."""
    if not callable(getattr(inner, "open_orders_page", None)):
        return False
    classes = type(inner).__mro__
    pages, whole = (next((place for place, cls in enumerate(classes) if name in vars(cls)), None)
                    for name in ("open_orders_page", "open_orders"))
    return pages is not None and (whole is None or pages <= whole)


class LimitedBroker(Broker):
    """``inner``, each of whose requests takes a place in ``limiter`` before it is made.

    The open list: ``inner.open_orders_page(page)`` takes None for the first page and returns its rows and the next
    page's token, or None after the last. ``open_orders`` returns the whole list or nothing: a page that fails or is
    refused, a token that comes twice and a list of more than ``MOST_PAGES`` pages all raise. ``open_orders_partial``
    gives the rows that did come, with that error. That covers failures, NOT a list that changes while it is read:
    nothing here would notice a working order falling between two pages. Contract 5 requires that none does
    (unverified, gate 11). ``inner.open_orders`` is never called. NOT seen from here: a page method that makes more
    than one request, or answers with a whole list that took several."""

    def __init__(self, inner: Broker, limiter: Limiter) -> None:
        if not _pages_go_with_the_list(inner):
            raise TypeError(f"{type(inner).__name__} has no open_orders_page of its own to go with its open_orders, so "
                            "the requests for its open list could not be counted (contract 13)")
        self._inner = inner
        self.limiter = limiter

    def _request(self, call: Call, work: Callable[[], Reply]) -> Reply:
        with self.limiter.request(call):
            return work()

    def account_state(self) -> AccountState:
        """Two requests, the positions first, each limited by itself."""
        positions = self.positions()
        balance = self.balance()
        return AccountState(cash=balance.cash, buying_power=balance.buying_power, positions=positions)

    def positions(self) -> tuple[Position, ...]:
        return self._request(Call.POSITIONS, self._inner.positions)

    def balance(self) -> Balance:
        return self._request(Call.BALANCE, self._inner.balance)

    def open_orders(self) -> list[OpenOrder]:
        rows, error = self.open_orders_partial()
        if error is not None:
            raise error
        return rows

    def open_orders_partial(self) -> tuple[list[OpenOrder], Exception | None]:
        """The whole open list and None; or, when it cannot be had whole, the rows of the pages that did come and why.
        A part of the list is for cancelling and for noting what was seen: nothing may be sized from it."""
        rows: list[OpenOrder] = []
        try:
            page, asked = None, set()
            while len(asked) < MOST_PAGES:
                asked.add(page)
                more, page = self._request(Call.ORDER_QUERY, lambda page=page: self._inner.open_orders_page(page))
                rows.extend(more)
                if page is None:
                    return rows, None
                if page in asked:
                    raise BrokerRequestError(None, "PAGES", f"the open order list gave page {page!r} again")
            raise BrokerRequestError(None, "PAGES", f"the open order list did not end within {MOST_PAGES} pages")
        except Exception as e:  # noqa: BLE001  (a refused or failed page, in whatever way)
            return rows, e

    def order_status(self, client_order_id: str) -> OrderEvent:
        return self._request(Call.ORDER_QUERY, lambda: self._inner.order_status(client_order_id))

    def preview_order(self, order: OrderRequest) -> dict:
        return self._request(Call.PREVIEW, lambda: self._inner.preview_order(order))

    def place_order(self, order: OrderRequest) -> OrderEvent:
        return self._request(Call.PLACE, lambda: self._inner.place_order(order))

    def cancel_order(self, client_order_id: str) -> OrderEvent:
        return self._request(Call.CANCEL, lambda: self._inner.cancel_order(client_order_id))
