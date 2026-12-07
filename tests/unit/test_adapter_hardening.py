"""Fixes from advisor review #3: strict UAT host, no route to the order API, price validation."""
import ast
from decimal import Decimal as D
from pathlib import Path

import pytest

from mizan.brokers.base import OrderRequest, OrderType, OrderValidationError, Side
from mizan.brokers.webull_adapter import ReadOnlyBrokerError, WebullAdapter

ROOT = Path(__file__).resolve().parents[2]
PROD = "api.webull.com.my"


@pytest.mark.parametrize("host", [
    "attacker.com/.uat.webullbroker.com",
    "evil.com#.uat.webullbroker.com",
    "evil.com?.uat.webullbroker.com",
    "my-api.uat.webullbroker.com.evil.com",
    "my-api.uat.webullbroker.com:8443@evil.com",
    "user@my-api.uat.webullbroker.com",
    ".uat.webullbroker.com",
    "MY-API.uat.webullbroker.com",
    "my api.uat.webullbroker.com",
    "https://my-api.uat.webullbroker.com",
])
def test_uat_host_must_be_a_plain_hostname_under_the_uat_domain(host):
    with pytest.raises(RuntimeError):
        WebullAdapter("uat", host)


@pytest.mark.parametrize("host", ["my-api.uat.webullbroker.com", "a.b.uat.webullbroker.com"])
def test_real_uat_hostnames_are_accepted(host):
    assert WebullAdapter("uat", host).api_host == host


def test_tampering_with_the_environment_label_still_cannot_unlock_orders_on_the_production_host():
    a = WebullAdapter("prod_readonly", PROD)
    object.__setattr__(a, "_environment", "uat")  # a deliberate attack on the label
    assert not a.read_only
    order = OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(1))
    for call in (lambda: a.place_order(order), lambda: a.preview_order(order), lambda: a.cancel_order("x")):
        with pytest.raises(ReadOnlyBrokerError):
            call()


def test_nothing_outside_the_adapter_touches_its_sdk_handles():
    # The adapter keeps only the SDK's ACCOUNT api (never the order api); no other module may reach
    # for the private handles either.
    banned = {"_client", "_trade", "_acct", "_account_api"}
    adapter = ROOT / "src" / "mizan" / "brokers" / "webull_adapter.py"
    offenders = []
    for base in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
        for path in base.rglob("*.py"):
            if path == adapter or path.name == "test_adapter_hardening.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute) and node.attr in banned:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} .{node.attr}")
    assert not offenders, offenders


def test_the_only_thing_the_adapter_takes_from_the_trade_client_is_the_account_list_function():
    # An ALLOWLIST: any other attribute of the SDK's TradeClient (order_v2, order_v3, .order, ...) fails.
    tree = ast.parse((ROOT / "src" / "mizan" / "brokers" / "webull_adapter.py").read_text(encoding="utf-8"))

    def chain(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        return (node.id, ".".join(reversed(parts))) if isinstance(node, ast.Name) else (None, "")

    attribute_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
    inner = {id(n.value) for n in attribute_nodes if isinstance(n.value, ast.Attribute)}
    taken = {path for base, path in (chain(n) for n in attribute_nodes if id(n) not in inner) if base == "trade"}
    assert taken == {"account_v2.get_account_list"}
    bare_uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "trade"
                 and isinstance(n.ctx, ast.Load)]
    assert len(bare_uses) == 1                      # the client object itself is never passed or stored elsewhere


@pytest.mark.parametrize("kw", [
    dict(order_type=OrderType.LIMIT, limit_price=D(0)),
    dict(order_type=OrderType.LIMIT, limit_price=D("-5")),
    dict(order_type=OrderType.STOP_LOSS, stop_price=D(0)),
    dict(order_type=OrderType.STOP_LOSS_LIMIT, stop_price=D(0), limit_price=D(90)),
    dict(order_type=OrderType.STOP_LOSS_LIMIT, stop_price=D(95), limit_price=D("-1")),
    dict(order_type=OrderType.MARKET, est_price=D(0)),
])
def test_zero_or_negative_prices_are_invalid_orders(kw):
    with pytest.raises(OrderValidationError, match="must be > 0"):
        OrderRequest("NVDA", Side.BUY, quantity=D(1), **kw).validate()
