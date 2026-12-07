"""The adapter's token directory stays outside the repository (moved out of the first guard's test files, step 4g)."""
import os
import sys
import types
from pathlib import Path

import pytest

from mizan.brokers import webull_adapter
from mizan.brokers.webull_adapter import TOKEN_DIR_ENV, WebullAdapter, token_directory


ROOT = Path(__file__).resolve().parents[2]


def test_the_default_token_directory_is_outside_the_repository():
    path = token_directory({})
    assert ROOT not in path.parents and path != ROOT


@pytest.mark.parametrize("value", [str(ROOT), str(ROOT / "conf"), str(ROOT / "output" / "token"), "conf", "."])
def test_a_token_directory_inside_the_repository_is_refused(value, monkeypatch):
    monkeypatch.chdir(ROOT)                                          # relative values resolve against the cwd
    with pytest.raises(RuntimeError, match="inside the repository"):
        token_directory({TOKEN_DIR_ENV: value})


def test_an_outside_directory_is_accepted(tmp_path):
    assert token_directory({TOKEN_DIR_ENV: str(tmp_path)}) == tmp_path.resolve()


def test_the_adapter_redirects_the_token_before_building_the_sdk_client_and_keeps_only_the_read_function(
        monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("MIZAN_WEBULL_LOG_DIR", str(tmp_path))

    def account_list():
        return "accounts"

    class FakeApiClient:
        def __init__(self, *a):
            seen["token_dir_at_construction"] = os.environ.get(TOKEN_DIR_ENV)

        def add_endpoint(self, *a):
            pass

        def set_file_logger(self, path, **kw):
            seen["log_before_trade_client"] = path

        def get_token(self):
            return None

    class FakeTradeClient:
        def __init__(self, api):
            assert "log_before_trade_client" in seen, "the SDK client was built before logging was configured"
            self.account_v2 = types.SimpleNamespace(get_account_list=account_list)
            self.order_v2 = "must not be kept"

    for name, attrs in (("webull", {}), ("webull.core", {}), ("webull.trade", {}), ("webull.core.exception", {}),
                        ("webull.core.exception.exceptions", {"ServerException": type("ServerException", (Exception,), {})}),
                        ("webull.core.client", {"ApiClient": FakeApiClient}),
                        ("webull.trade.trade_client", {"TradeClient": FakeTradeClient})):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv(TOKEN_DIR_ENV, "")                            # unset: the SDK would default to ./conf
    adapter = WebullAdapter("prod_readonly", "api.webull.com.my", "k" * 8, "s" * 8)
    assert adapter.list_accounts() == "accounts"                     # goes through the retained read function
    assert seen["token_dir_at_construction"] == str(webull_adapter.DEFAULT_TOKEN_DIR.resolve())


def test_gitignore_backstops_the_token_file():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"conf/", "**/token.txt", "token.txt"} <= set(lines)
