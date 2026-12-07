"""Keep the Webull SDK's logs free of credentials and out of the repository.

Left to itself the SDK writes ``webull_trade_sdk.log`` into the working directory and echoes to stdout, and its
HTTP error messages dump the request headers, which carry the app key and the access token (advisor review #5,
T1). ``configure_sdk_logging`` must run on every SDK ``ApiClient`` BEFORE a trade or data client is built from
it: it sends the SDK's log to ``~/.mizan/webull-logs`` with credentials masked, and because the SDK then
considers logging configured, it adds no handler of its own.

Masking covers the values Mizan knows (key, secret, current token) wherever they appear, and anything printed
next to a credential's name. It is a safety net, not a guarantee: treat the log directory as sensitive. The
SDK's streaming market-data client (not used yet) installs a logger of its own and needs the same treatment.

A line that cannot be written (the hourly rotation refused because another program holds the file, a full disk,
a console that cannot encode a character) is dropped, and only the kind of error is shown: Python's default is to
print the raw line to the screen, past the masking (review #6, C1).
"""
from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

LOG_DIR_ENV = "MIZAN_WEBULL_LOG_DIR"
DEFAULT_LOG_DIR = Path.home() / ".mizan" / "webull-logs"
LOG_FILE = "webull_sdk.log"
REPO_ROOT = Path(__file__).resolve().parents[3]
_FORMAT = "%(thread)d %(asctime)s %(name)s %(levelname)s %(message)s"
_HTTP_DEBUG_LOGGER = "webull.core.http.response"    # has a console handler of its own (WEBULL_API_DEBUG)
_NAMES = r"x-access-token|x-app-key|x-app-secret|x-signature|access_token|app_key|app_secret|token"
# <name> [quote] :|= [quote] <value>, where a quote may be backslash-escaped (JSON inside JSON)
_LABELLED = re.compile(
    rf"(?<![\w-])((?:{_NAMES})(?:\\*[\"'])?\s*[:=]\s*(?:\\*[\"'])?)([^\s\"'\\,;&{{}}]+)", re.IGNORECASE)


def redact(text: str, secrets: Iterable[str | None] = ()) -> str:
    for value in secrets:
        if value:
            text = text.replace(value, "***")
    return _LABELLED.sub(r"\1***", text)


class _RedactingFormatter(logging.Formatter):
    """Masks the finished line, so messages, arguments and tracebacks are all covered."""

    def __init__(self, secrets: Callable[[], Iterable[str | None]]) -> None:
        super().__init__(_FORMAT)
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record), self._secrets())


def _withhold(record: logging.LogRecord) -> None:
    """Stands in for ``Handler.handleError``. Shows nothing taken from the record or from the error's message."""
    kind = type(sys.exc_info()[1]).__name__
    try:
        sys.stderr.write(f"mizan: an SDK log line could not be written ({kind}); its content is withheld\n")
    except Exception:  # noqa: BLE001  (no screen to write to: nothing safe is left to do)
        pass


def _protect(handler: logging.Handler, formatter: logging.Formatter) -> None:
    handler.setFormatter(formatter)
    handler.handleError = _withhold


def log_directory(environ: Mapping[str, str] | None = None) -> Path:
    """Where the SDK log goes: never inside the repository."""
    environ = os.environ if environ is None else environ
    path = Path(environ.get(LOG_DIR_ENV) or DEFAULT_LOG_DIR).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise RuntimeError(f"{LOG_DIR_ENV} points inside the repository ({path}): SDK logs must never be "
                           "stored where they could be committed")
    return path


def configure_sdk_logging(api, secrets: Callable[[], Iterable[str | None]]) -> Path:
    """``api`` is the SDK's ``ApiClient``; ``secrets()`` returns the values to mask at the time of writing.
    Returns the log file's path."""
    directory = log_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOG_FILE
    root = logging.getLogger("webull")                    # parent of every SDK logger
    for old in [h for h in root.handlers if getattr(h, "_mizan", False)]:
        root.removeHandler(old)
        old.close()
    before = list(root.handlers)
    # The SDK's own method: it also marks logging as configured, so no stdout or working-directory handler is added.
    api.set_file_logger(str(path), log_level=logging.INFO, logger_name=root.name)
    formatter = _RedactingFormatter(secrets)
    for handler in root.handlers:
        if handler not in before:
            handler._mizan = True
            _protect(handler, formatter)
    root.propagate = False                                # raw records must not reach the application's handlers
    for handler in logging.getLogger(_HTTP_DEBUG_LOGGER).handlers:
        _protect(handler, formatter)
    return path
