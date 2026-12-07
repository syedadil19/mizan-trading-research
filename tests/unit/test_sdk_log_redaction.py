"""The SDK's logs hold no credentials and never land in the repository (T1 of advisor review #5; moved out of the first
guard's test files, step 4g)."""
import json
import logging
from fnmatch import fnmatch
from pathlib import Path

import pytest

from mizan.brokers import webull_adapter
from mizan.brokers.base import BrokerRequestError


ROOT = Path(__file__).resolve().parents[2]


APP_KEY, APP_SECRET, TOKEN = "fakeKEY0123456789abcdef", "fakeSECRET9876543210fedcba", "fakeTOKEN00112233445566778899"


@pytest.fixture
def clean_sdk_loggers():
    names = ("webull", "webull.core", "webull.core.http.response", "webull.data")
    before = {n: (list(logging.getLogger(n).handlers), logging.getLogger(n).propagate, logging.getLogger(n).level,
                  [h.formatter for h in logging.getLogger(n).handlers]) for n in names}
    yield
    for n, (handlers, propagate, level, formatters) in before.items():
        log = logging.getLogger(n)
        for h in [h for h in log.handlers if h not in handlers]:
            log.removeHandler(h)
            h.close()
        for h, f in zip(handlers, formatters, strict=True):
            h.setFormatter(f)
        log.propagate, log.level = propagate, level


def fake_webull_server(monkeypatch, replies):
    """The REAL SDK signs each request (so headers carry the key and token); only the network is faked."""
    from webull.core.client import ApiClient

    original = ApiClient._make_http_response

    class Reply:
        def __init__(self, status, payload):
            self.status_code, self._payload = status, payload
            self.headers, self.text = {}, json.dumps(payload)

        def json(self):
            return self._payload

    def fake(self, endpoint, request, *a, **k):
        http = original(self, endpoint, request, *a, **k)
        reply = Reply(*(replies.pop(0) if len(replies) > 1 else replies[0]))
        http.get_response_object = lambda: (reply.status_code, {}, reply.text.encode(), reply)
        return http

    monkeypatch.setattr(ApiClient, "_make_http_response", fake)


def test_a_failing_sdk_call_leaves_no_credential_in_any_log_or_on_screen(tmp_path, monkeypatch, capsys,
                                                                         clean_sdk_loggers):
    pytest.importorskip("webull")
    work, logs = tmp_path / "work", tmp_path / "logs"
    work.mkdir()
    monkeypatch.chdir(work)                                          # where the SDK writes by default
    monkeypatch.setenv(webull_adapter.TOKEN_DIR_ENV, str(tmp_path / "token"))
    monkeypatch.setenv("MIZAN_WEBULL_LOG_DIR", str(logs))
    fake_webull_server(monkeypatch, [(200, {"token_check_enabled": True}),
                                     (200, {"token": TOKEN, "status": "NORMAL", "expires": 4102444800000}),
                                     (400, {"error_code": "BAD_REQUEST", "message": "nope", "token": TOKEN})])
    adapter = webull_adapter.WebullAdapter("prod_readonly", "api.webull.com.my", APP_KEY, APP_SECRET)
    with pytest.raises(BrokerRequestError):
        adapter.list_accounts()
    for h in logging.getLogger("webull").handlers:
        h.flush()
    written = "".join(p.read_text(encoding="utf-8") for p in logs.glob("*"))
    screen = "".join(capsys.readouterr())
    assert list(work.iterdir()) == []                                # nothing in the working directory
    assert "ServerException" in written and "x-app-key" in written   # the log still records what failed
    for secret in (APP_KEY, APP_SECRET, TOKEN):
        assert secret not in written and secret not in screen
    assert logging.getLogger("webull").propagate is False            # nothing raw reaches other handlers


@pytest.mark.parametrize("text", [
    '"x-access-token": "abc123DEF456ghi789"',
    "'x-app-key': 'abc123DEF456ghi789'",
    r'{\"token\": \"abc123DEF456ghi789\"}',
    "b'{\"access_token\":\"abc123DEF456ghi789\"}'",
    "x-signature=abc123DEF456ghi789&host=api",
    "init token:abc123DEF456ghi789 expires:1",
    '"x-signature": "abc1+/23DEF456ghi789="',
])
def test_labelled_credentials_are_masked_in_every_shape_the_sdk_prints(text):
    from mizan.brokers.sdk_logging import redact

    assert "abc1" not in redact(text) and "***" in redact(text)


@pytest.mark.parametrize("text", [
    '"x-signature-algorithm": "HMAC-SHA1"',
    "_check_token_enable result is True",
    "storage_token initialized path:C:/Users/x/.mizan/webull-token/token.txt.",
    "token_check_enabled: True",
])
def test_ordinary_log_text_is_left_alone(text):
    from mizan.brokers.sdk_logging import redact

    assert redact(text) == text


def test_known_values_are_masked_wherever_they_appear_including_tracebacks(tmp_path, monkeypatch, clean_sdk_loggers):
    from mizan.brokers import sdk_logging

    monkeypatch.setenv(sdk_logging.LOG_DIR_ENV, str(tmp_path / "logs"))

    class Api:
        def set_file_logger(self, path, log_level=logging.INFO, logger_name="webull.core", **kw):
            log = logging.getLogger(logger_name)
            log.setLevel(log_level)
            log.addHandler(logging.FileHandler(path, encoding="utf-8"))

    sdk_logging.configure_sdk_logging(Api(), lambda: (APP_KEY, None, TOKEN))
    path = sdk_logging.configure_sdk_logging(Api(), lambda: (APP_KEY, None, TOKEN))     # twice: no duplicate lines
    try:
        raise RuntimeError(f"boom {TOKEN}")
    except RuntimeError:
        logging.getLogger("webull.core.client").error("sent %s to host", APP_KEY, exc_info=True)
    for h in logging.getLogger("webull").handlers:
        h.flush()
    text = path.read_text(encoding="utf-8")
    assert text.count("to host") == 1 and "Traceback" in text
    assert APP_KEY not in text and TOKEN not in text


def test_a_log_directory_inside_the_repository_is_refused(monkeypatch, clean_sdk_loggers):
    from mizan.brokers import sdk_logging

    monkeypatch.setenv(sdk_logging.LOG_DIR_ENV, str(ROOT / "output" / "logs"))
    with pytest.raises(RuntimeError, match="inside the repository"):
        sdk_logging.configure_sdk_logging(object(), lambda: ())


@pytest.mark.parametrize("name", ["webull_trade_sdk.log", "webull_trade_sdk.log.2026-11-25_12",
                                  "webull_data_sdk.log.2026-11-25_12", "webull_data_streaming_sdk.log"])
def test_gitignore_backstops_every_sdk_log_name(name):
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert any(fnmatch(name, p) for p in patterns if p and not p.startswith(("#", "!")))
