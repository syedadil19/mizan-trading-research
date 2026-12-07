"""C1 (advisor review #6): when a log line cannot be written, Python's default is to print the raw line to the
screen, past the masking. Every failure to write must show nothing of the line. Fake credentials, no network."""
import io
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mizan.brokers import sdk_logging

SRC = Path(__file__).resolve().parents[2] / "src"
APP_KEY, APP_SECRET, TOKEN = "fakeKEY0123456789abcdef", "fakeSECRET9876543210fedcba", "fakeTOKEN00112233445566778899"
SECRETS = (APP_KEY, APP_SECRET, TOKEN)
DEBUG_LOGGER = "webull.core.http.response"


def sdk_loggers():
    names = ["webull", *(n for n in logging.Logger.manager.loggerDict if n.startswith("webull."))]
    return [logging.getLogger(n) for n in sorted(set(names))]


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    """The REAL SDK's client and log handlers, configured into a temporary directory and restored afterwards."""
    pytest.importorskip("webull")
    import webull.trade.trade_client  # noqa: F401  (loads every module the trade client logs from)
    from webull.core.client import ApiClient

    before = {log: (list(log.handlers), log.propagate, log.level,
                    [(h, h.formatter, h.__dict__.get("handleError")) for h in log.handlers]) for log in sdk_loggers()}
    debug = logging.getLogger(DEBUG_LOGGER)
    if not sdk_handlers(debug):          # the SDK adds it once, at import; another test's clean-up may remove it
        debug.addHandler(logging.StreamHandler())
    monkeypatch.setenv(sdk_logging.LOG_DIR_ENV, str(tmp_path / "logs"))
    api = ApiClient(APP_KEY, APP_SECRET, "my")
    path = sdk_logging.configure_sdk_logging(api, lambda: SECRETS)
    yield path
    for log in sdk_loggers():
        handlers, propagate, level, saved = before.get(log, ([], True, logging.NOTSET, []))
        for h in [h for h in log.handlers if h not in handlers]:
            log.removeHandler(h)
            h.close()
        for h, formatter, error in saved:
            h.setFormatter(formatter)
            if error is None:
                h.__dict__.pop("handleError", None)
        log.propagate, log.level = propagate, level


def sdk_handlers(logger):
    """The handlers that write somewhere: not pytest's own capture handlers, not the SDK's do-nothing one."""
    return [h for h in logger.handlers
            if not type(h).__module__.startswith("_pytest") and type(h).__name__ != "NullHandler"]


def file_handler():
    [handler] = sdk_handlers(logging.getLogger("webull"))
    assert isinstance(handler, logging.FileHandler)
    return handler


def make_rotation_due(handler):
    handler.rolloverAt = int(time.time()) - 1


def log_credentials(name="webull.core.client"):
    logging.getLogger(name).error("request failed: key %s token %s", APP_KEY, TOKEN)


def assert_withheld(capsys, error):
    screen = "".join(capsys.readouterr())
    assert not [s for s in SECRETS if s in screen], screen
    assert "request failed" not in screen, screen
    assert f"could not be written ({error})" in screen, screen


def test_a_rotation_that_fails_shows_nothing_of_the_line(sdk, capsys, monkeypatch):
    handler = file_handler()

    def refuse(*_):
        raise PermissionError("held by another program")

    monkeypatch.setattr(handler, "rotate", refuse)
    make_rotation_due(handler)
    log_credentials()
    assert_withheld(capsys, "PermissionError")


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to rename a file that is open")
def test_a_log_file_held_open_at_rotation_shows_nothing_of_the_line(sdk, capsys):
    log_credentials()
    handler = file_handler()
    with open(sdk, encoding="utf-8"):
        make_rotation_due(handler)
        log_credentials()                        # lost: the rotation is refused
        log_credentials()                        # written: Python has already put the next rotation off
    assert_withheld(capsys, "PermissionError")
    assert sdk.read_text(encoding="utf-8").count("request failed: key *** token ***") == 2


class Full(io.StringIO):
    def write(self, _):
        raise OSError(28, "No space left on device")


def test_a_full_disk_shows_nothing_of_the_line(sdk, capsys, monkeypatch):
    monkeypatch.setattr(file_handler(), "stream", Full())
    log_credentials()
    assert_withheld(capsys, "OSError")


def test_a_malformed_line_shows_nothing_of_the_line(sdk, capsys):
    log = logging.getLogger("webull.core.client")
    record = log.makeRecord(log.name, logging.ERROR, __file__, 1, "request failed: %s", (APP_KEY, TOKEN), None)
    file_handler().handle(record)                # one value too many; given to our handler only, not to pytest's
    assert_withheld(capsys, "TypeError")


def test_masking_that_itself_fails_shows_nothing_of_the_line(sdk, capsys):
    formatter = file_handler().formatter

    def broken():
        raise KeyError(TOKEN)

    formatter._secrets = broken
    log_credentials()
    assert_withheld(capsys, "KeyError")


def test_the_sdk_console_handler_failing_shows_nothing_of_the_line(sdk, monkeypatch, capsys):
    """``webull.core.http.response`` prints to the screen itself; a console that cannot encode a character fails."""
    [console] = sdk_handlers(logging.getLogger(DEBUG_LOGGER))
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
    monkeypatch.setattr(console, "stream", narrow)
    logging.getLogger(DEBUG_LOGGER).error("request failed: %s — %s", APP_KEY, TOKEN)
    assert_withheld(capsys, "UnicodeEncodeError")


FRESH_PROCESS = """
import logging
import webull.trade.trade_client
from webull.core.client import ApiClient
from mizan.brokers import sdk_logging

api = ApiClient("fake-key", "fake-secret", "my")
sdk_logging.configure_sdk_logging(api, lambda: ())
names = ["webull", *sorted(n for n in logging.Logger.manager.loggerDict if n.startswith("webull."))]
for name in names:
    for h in logging.getLogger(name).handlers:
        if type(h).__name__ != "NullHandler":
            safe = (isinstance(h.formatter, sdk_logging._RedactingFormatter)
                    and h.__dict__.get("handleError") is sdk_logging._withhold)
            print(name, type(h).__name__, safe)
"""


def test_every_handler_the_sdk_installs_is_masked_and_guarded(tmp_path):
    """In a fresh process, so that no other test has changed which handlers exist."""
    pytest.importorskip("webull")
    env = {**os.environ, sdk_logging.LOG_DIR_ENV: str(tmp_path / "logs"), "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-B", "-c", FRESH_PROCESS], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=60, check=True)
    assert sorted(done.stdout.split("\n")[:-1]) == [
        "webull TimedRotatingFileHandler True", f"{DEBUG_LOGGER} StreamHandler True"]


def test_a_screen_that_cannot_be_written_to_raises_nothing(sdk, monkeypatch):
    monkeypatch.setattr(file_handler(), "stream", Full())
    monkeypatch.setattr(sys, "stderr", None)     # as under pythonw
    log_credentials()                            # the stand-in for handleError must not raise into the SDK
