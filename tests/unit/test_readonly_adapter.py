import ast
import inspect
from decimal import Decimal as D
from pathlib import Path

import pytest

from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.brokers.webull_adapter import ENVIRONMENTS, ReadOnlyBrokerError, WebullAdapter

ROOT = Path(__file__).resolve().parents[2]
PROD = "api.webull.com.my"
UAT = "my-api.uat.webullbroker.com"

# Every public member must be classified here. Adding a method fails test_every_public_member_is_classified
# until someone decides whether it is a read or an order-affecting call (and guards it).
READ_MEMBERS = {"account_state", "positions", "balance", "order_status", "open_orders", "list_accounts",
                "environment", "api_host", "read_only"}
ORDER_METHODS = {"preview_order", "place_order", "cancel_order"}


def order():
    return OrderRequest(symbol="NVDA", side=Side.BUY, order_type=OrderType.MARKET, quantity=D(1))


def prod():
    return WebullAdapter("prod_readonly", PROD)


def test_environments_pinned():
    assert ENVIRONMENTS == ("uat", "prod_readonly")


def test_no_default_environment():
    with pytest.raises(TypeError):
        WebullAdapter()  # type: ignore[call-arg]
    sig = inspect.signature(WebullAdapter.__init__)
    assert sig.parameters["environment"].default is inspect.Parameter.empty
    assert sig.parameters["api_host"].default is inspect.Parameter.empty


@pytest.mark.parametrize("env", ["prod", "live", "production", "", "UAT", "PROD_READONLY"])
def test_unknown_or_live_environments_refused(env):
    with pytest.raises(RuntimeError):
        WebullAdapter(env, PROD)


def test_uat_cannot_point_at_production_host():
    with pytest.raises(RuntimeError):
        WebullAdapter("uat", PROD)  # production keys mislabelled "uat" must not reach production


def test_prod_readonly_only_accepts_the_production_host():
    with pytest.raises(RuntimeError):
        WebullAdapter("prod_readonly", UAT)
    with pytest.raises(RuntimeError):
        WebullAdapter("prod_readonly", "evil.example.com")


def test_prod_readonly_blocks_every_order_method():
    a = prod()
    assert a.read_only
    with pytest.raises(ReadOnlyBrokerError):
        a.place_order(order())
    with pytest.raises(ReadOnlyBrokerError):
        a.preview_order(order())
    with pytest.raises(ReadOnlyBrokerError):
        a.cancel_order("abc")


def test_guard_runs_before_validation():
    bad = OrderRequest(symbol="nvda", side=Side.BUY, order_type=OrderType.MARKET, quantity=D(1))
    with pytest.raises(ReadOnlyBrokerError):
        prod().place_order(bad)


def test_environment_is_immutable():
    a = prod()
    for name in ("environment", "_environment", "read_only", "_api_host"):
        with pytest.raises(AttributeError):
            setattr(a, name, "uat" if "env" in name else "x")
    assert a.read_only and a.environment == "prod_readonly"


def test_repr_has_no_credentials():
    a = WebullAdapter("prod_readonly", PROD, "KEY123456", "SECRET123456")
    assert "KEY123456" not in repr(a) and "SECRET123456" not in repr(a)


def test_uat_is_not_read_only():
    a = WebullAdapter("uat", UAT)
    assert not a.read_only
    with pytest.raises(NotImplementedError):  # past the guard, into the unimplemented P2 body
        a.place_order(order())


def test_every_public_member_is_classified():
    public = {n for n, _ in inspect.getmembers(WebullAdapter) if not n.startswith("_")}
    # inherited abstract methods are included by getmembers; all must be classified
    assert public == READ_MEMBERS | ORDER_METHODS, (
        f"unclassified public members: {public - (READ_MEMBERS | ORDER_METHODS)}; "
        f"missing: {(READ_MEMBERS | ORDER_METHODS) - public}"
    )


def test_each_order_method_starts_with_the_guard():
    for name in ORDER_METHODS:
        src = inspect.getsource(getattr(WebullAdapter, name))
        body = [ln.strip() for ln in src.splitlines()[1:] if ln.strip() and not ln.strip().startswith(('"""', '#'))]
        assert body[0].startswith("self._require_orders_allowed("), f"{name} must call the guard first"


def test_webull_sdk_imported_only_inside_brokers_package():
    allowed = ROOT / "src" / "mizan" / "brokers"
    offenders = []
    for base in (ROOT / "src", ROOT / "scripts"):
        for path in base.rglob("*.py"):
            if allowed in path.parents:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                if any(n == "webull" or n.startswith("webull.") for n in names):
                    offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"Webull SDK imported outside src/mizan/brokers: {offenders}"


def test_base_module_stays_sdk_free():
    # base.py is what strategy/risk import; it must never pull in the SDK
    tree = ast.parse((ROOT / "src" / "mizan" / "brokers" / "base.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        assert not any(m == "webull" or m.startswith("webull.") for m in mods)
