"""Webull Malaysia OpenAPI adapter. The ONLY module allowed to import the Webull SDK.

Environments (see docs/DECISIONS.md D4):
- ``uat``           Webull's test environment. Only ever talks to a ``*.uat.webullbroker.com`` host, so
                    production keys mislabelled as "uat" cannot reach production. Webull Malaysia
                    currently offers no UAT credentials, so this mode is dormant.
- ``prod_readonly`` Production keys used for account and market-data reads ONLY. Only ``api.webull.com.my``.
                    Every order method raises ``ReadOnlyBrokerError``.

Honest limits of this guard: Webull has no read-only key scope, so the credentials themselves could
still place orders if someone wrote SDK code. This module keeps only the SDK's read FUNCTION, but that is
not a sandbox: the SDK's HTTP client is reachable through it (``__self__.client``) and could send order
requests. The guard protects Mizan's own code paths, not the credentials. Mitigations: (1) SDK imports are
confined to this module (enforced by tests/unit/test_readonly_adapter.py), (2) the environment is fixed at
construction and cannot be changed afterwards, (3) there is no default environment, (4) a new public
method fails the test suite until it is classified as read or order-affecting.

Token storage: the SDK writes its 2FA access token to ``./conf/token.txt`` unless
``WEBULL_OPENAPI_TOKEN_DIR`` says otherwise, i.e. inside this repository when run from it. The adapter
redirects it to ``~/.mizan/webull-token`` and refuses a directory inside the repository.

Logs: left alone, the SDK logs request headers (app key, access token) into the working directory and to
stdout. The adapter calls ``sdk_logging.configure_sdk_logging`` first, which masks them and writes under
``~/.mizan/webull-logs`` only.

There is deliberately no production *trading* environment before phase P5. Adding one is a reviewed
code change (see docs/PLAN.md, P5 live switch), never a config flag alone.

Install the SDK with: pip install -e ".[webull]"
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

from .base import (  # noqa: F401  (the two errors are re-exported: callers import them from here)
    AccountState,
    Balance,
    Broker,
    BrokerRequestError,
    OpenOrder,
    OrderEvent,
    OrderRequest,
    Position,
    ReadOnlyBrokerError,
)
from .sdk_logging import configure_sdk_logging

ENVIRONMENTS = ("uat", "prod_readonly")
UAT_HOST_SUFFIX = ".uat.webullbroker.com"
UAT_HOST_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)*\.uat\.webullbroker\.com$")  # a hostname, nothing else
PROD_API_HOST = "api.webull.com.my"
REGION = "my"
TOKEN_DIR_ENV = "WEBULL_OPENAPI_TOKEN_DIR"        # read by the SDK's token storage
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TOKEN_DIR = Path.home() / ".mizan" / "webull-token"


def token_directory(environ: Mapping[str, str] | None = None) -> Path:
    """Where the SDK may keep its access token: never inside the repository."""
    environ = os.environ if environ is None else environ
    path = Path(environ.get(TOKEN_DIR_ENV) or DEFAULT_TOKEN_DIR).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise RuntimeError(f"{TOKEN_DIR_ENV} points inside the repository ({path}): the access token must "
                           "never be stored where it could be committed")
    return path


def _check_host(environment: str, api_host: str) -> None:
    if environment == "uat" and not UAT_HOST_RE.fullmatch(api_host):
        raise RuntimeError(f"environment 'uat' requires a plain hostname under {UAT_HOST_SUFFIX!r}, got {api_host!r}")
    if environment == "prod_readonly" and api_host != PROD_API_HOST:
        raise RuntimeError(f"environment 'prod_readonly' requires host {PROD_API_HOST!r}, got {api_host!r}")


class WebullAdapter(Broker):
    """Public surface (classified in tests): reads = account_state, positions, balance, order_status, open_orders,
    list_accounts, environment, api_host, read_only. Order-affecting = preview_order, place_order, cancel_order."""

    def __init__(self, environment: str, api_host: str, app_key: str | None = None,
                 app_secret: str | None = None) -> None:
        # No default for `environment` on purpose: callers must choose, so a bare WebullAdapter() is an error.
        if environment not in ENVIRONMENTS:
            raise RuntimeError(
                f"Unknown or forbidden environment {environment!r}. Allowed: {ENVIRONMENTS}. "
                "Live trading stays locked until phase P5 entry gates are met (see docs/PLAN.md)."
            )
        _check_host(environment, api_host)
        for name, value in (("_environment", environment), ("_api_host", api_host),
                            ("_app_key", app_key), ("_app_secret", app_secret), ("_acct", None)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"WebullAdapter is immutable (tried to set {name!r})")

    def __repr__(self) -> str:  # never include credentials
        return f"WebullAdapter(environment={self._environment!r}, api_host={self._api_host!r})"

    @property
    def environment(self) -> str:
        return self._environment

    @property
    def api_host(self) -> str:
        return self._api_host

    @property
    def read_only(self) -> bool:
        return self._environment != "uat"

    def _require_orders_allowed(self, action: str) -> None:
        # Two independent signals: the environment label AND the host. Tampering with one is not enough.
        if self.read_only or self._api_host == PROD_API_HOST:
            raise ReadOnlyBrokerError(
                f"{action} refused: environment {self._environment!r} on {self._api_host!r} is read-only. "
                "Mizan never places orders with production credentials before P5."
            )

    def _account_api(self):
        """The SDK's account-list read function (see the module docstring: not a sandbox)."""
        if self._acct is None:
            if not self._app_key or not self._app_secret:
                raise RuntimeError("app_key/app_secret not provided")
            os.environ[TOKEN_DIR_ENV] = str(token_directory())  # BEFORE the SDK picks its default ./conf
            from webull.core.client import ApiClient
            from webull.trade.trade_client import TradeClient

            api = ApiClient(self._app_key, self._app_secret, REGION)
            api.add_endpoint(REGION, self._api_host)
            # BEFORE any SDK client is built: otherwise it logs credentials into the working directory
            configure_sdk_logging(api, lambda: (self._app_key, self._app_secret, api.get_token()))
            trade = TradeClient(api)  # also runs the SDK's token/2FA check
            object.__setattr__(self, "_acct", trade.account_v2.get_account_list)
        return self._acct

    # ---- reads (allowed in every environment) ----
    def list_accounts(self):
        """Read-only account list. Returns the SDK's HTTP response."""
        from webull.core.exception.exceptions import ServerException

        try:
            return self._account_api()()
        except ServerException as e:
            raise BrokerRequestError(e.get_http_status(), e.get_error_code(), e.get_error_msg()) from e

    def account_state(self) -> AccountState:
        raise NotImplementedError("P0: map balances/positions from the SDK (read-only)")

    def positions(self) -> tuple[Position, ...]:
        raise NotImplementedError("P0: map positions from the SDK (read-only)")

    def balance(self) -> Balance:
        raise NotImplementedError("P0: map balances from the SDK (read-only)")

    def order_status(self, client_order_id: str) -> OrderEvent:
        raise NotImplementedError("P2: read-only query")

    def open_orders(self) -> list[OpenOrder]:
        raise NotImplementedError("P2: read-only query of the broker's open orders (kill switch + exposure)")

    # ---- order-affecting (refused when read_only; guard is the FIRST statement) ----
    def preview_order(self, order: OrderRequest) -> dict:
        self._require_orders_allowed("preview_order")
        raise NotImplementedError("P2")

    def place_order(self, order: OrderRequest) -> OrderEvent:
        self._require_orders_allowed("place_order")
        order.validate()
        raise NotImplementedError("P2")

    def cancel_order(self, client_order_id: str) -> OrderEvent:
        self._require_orders_allowed("cancel_order")
        raise NotImplementedError("P2")
