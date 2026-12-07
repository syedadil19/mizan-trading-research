"""The new guard's state file, version 5 (``docs/RISK-GUARD.md``). Only ``new_guard.py`` uses it, and
only the replay uses that, when asked; the first guard reads and writes version 4, and neither reads the other's file.

The file holds what must survive a restart: the halt, the daily-loss baseline, every order id ever used, the
order list, when orders and cancels were sent (they stay counted against the rate limits) and when it was saved.
A key the loader does not know is refused, never skipped.

A state that cannot be written out and loaded back as it is, is REFUSED: nothing is saved, and new orders are blocked
until a person clears the block (``lift_block``). The block is a file of its own beside the state,
``<state name>.blocked``, so no later save drops it; it blocks by being there, whatever it holds. A disk fault is not
a refusal and blocks nothing. The block is best effort: one that cannot be written holds only as long as this object
does, a stop between the refusal and the write loses it, and ``docs/IMPLEMENTATION.md`` lists further ways it can
be lost or missed. Nothing here refuses an order: that is the guard's part.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from mizan.brokers.limiter import Call
from mizan.risk.order_list import OrderList

STATE_VERSION = 5
SAVED_CALLS = (Call.PLACE, Call.CANCEL)
_KEYS = ("version", "saved_at", "halted", "baseline", "baseline_history", "ids", "orders", "requests")
_ID_KEYS = ("fp", "reject", "note")
_ANY_TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)  # a load time, only to check what is about to be written
BLOCK_SUFFIX = ".blocked"
_MARKER_NOTE = ("New orders are blocked until this is cleared with clear_block, after checking Webull. Deleting this "
                "file also lifts the block, at the next start.")
_MOST_TEXT = 1000  # of a marker or an error, kept as the reason


class StateRefused(OSError):
    """The state could not be written out and loaded back, so nothing was saved: new orders are blocked."""


@dataclass
class GuardState:
    orders: OrderList = field(default_factory=OrderList)
    halted: str | None = None
    baseline: tuple[date, Decimal] | None = None
    baseline_history: list[dict] = field(default_factory=list)
    # id -> {"fp": str | None, "reject": str | None, "note": str | None}. No fingerprint (an order Mizan did not
    # send, released by hand) only with a note.
    ids: dict[str, dict] = field(default_factory=dict)
    requests: dict[Call, tuple[datetime, ...]] = field(default_factory=lambda: dict.fromkeys(SAVED_CALLS, ()))
    saved_at: datetime | None = None   # set by a load: when the file was written
    blocked: str | None = None         # why new orders are blocked; kept beside the state file, never in it
    marker_error: str | None = None    # why the block is not on disk, so would not survive a restart


def save_state(path: Path, state: GuardState, now: datetime) -> None:
    """Write the whole file or none of it, stamped ``now``; on any failure the last file stays.

    - ``ValueError``: ``now`` carries no UTC offset. The caller's fault: it blocks nothing.
    - ``StateRefused``: the state cannot be written out and loaded back as it is. The block is first set on ``state``
      and written beside the file (``state.marker_error`` says why if it could not be).
    - any other ``OSError``: the disk. ``MemoryError`` passes through. Neither blocks.

    A block that never reached the disk is written again at every later save."""
    path = Path(path)
    if not (isinstance(now, datetime) and now.utcoffset() is not None):
        raise ValueError(f"{path}: state not saved, the time given has no UTC offset: {now!r}")
    try:
        text = _checked_text(state, now)
    except MemoryError:
        raise
    except Exception as e:  # whatever is wrong with the state, it cannot be saved
        why = f"state not saved at {now.isoformat()}, it could not be written and loaded back ({_describe(e)})"
        state.blocked = state.blocked or why
        _write_marker(path, state)
        lost = f"; the block is NOT on disk and will not survive a restart ({state.marker_error})"
        raise StateRefused(f"{path}: {why}{lost if state.marker_error else ''}") from e
    if state.marker_error is not None:
        _write_marker(path, state)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())  # a power cut must not leave an empty state file behind the rename
        os.replace(tmp, path)     # atomic
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def check_state(state: GuardState, now: datetime) -> None:
    """What ``save_state`` checks, and nothing written: for a program that keeps no file (the replay). A state that cannot
    be written out and loaded back sets the block on ``state`` and raises ``StateRefused``; a ``now`` with no UTC offset
    raises ``ValueError``. No marker is written."""
    if not (isinstance(now, datetime) and now.utcoffset() is not None):
        raise ValueError(f"state not checked, the time given has no UTC offset: {now!r}")
    try:
        _checked_text(state, now)
    except MemoryError:
        raise
    except Exception as e:  # whatever is wrong with the state, it cannot be saved
        why = f"state not saved at {now.isoformat()}, it could not be written and loaded back ({_describe(e)})"
        state.blocked = state.blocked or why
        raise StateRefused(why) from e


def block_snapshot(path: Path) -> tuple[tuple[str, str], ...]:
    """Every block beside the state ``path`` as (name, text), sorted: what an operator who looks now sees. A folder that
    cannot be listed raises ``OSError``; a block that cannot be read is told as such in its text."""
    path = Path(path)
    out = []
    for name in sorted(_markers(path)):
        try:
            with open(path.parent / name, encoding="utf-8", errors="replace") as f:
                text = f.read(_MOST_TEXT)
        except OSError as e:
            text = f"<cannot be read: {e!r}>"
        out.append((name, text))
    return tuple(out)


class BlockChanged(RuntimeError):
    """The block beside the state is not what the operator looked at: it was written, rewritten or removed by someone
    else. Nothing was lifted; look at it again. ``now`` is ``block_snapshot`` as it is now, and the message says it."""

    def __init__(self, message: str, now: tuple[tuple[str, str], ...] = ()) -> None:
        super().__init__(message)
        self.now = now


def lift_block(path: Path, state: GuardState, now: datetime,
               seen: tuple[tuple[str, str], ...] | None = None) -> None:
    """The saved half of ``clear_block``: save the state, then remove the block. The caller has read the open list
    successfully and has the operator's reason. If the save fails, or the block cannot be removed, this raises and the
    block stays.

    ``seen`` is ``block_snapshot`` as the caller (and so the operator) saw it (``NewGuard.block_note`` keeps it);
    without it, the snapshot is taken here, before the save. Only blocks in ``seen`` are removed, and only if the
    blocks now are exactly those, in name and in text: otherwise ``BlockChanged`` is raised and nothing is removed (a
    block another process wrote while the open list was being read is never lifted unseen). A person who rewrites it
    in the instant between that look and the removal is not caught."""
    path = Path(path)
    if seen is None:
        seen = block_snapshot(path)
    save_state(path, state, now)
    found = block_snapshot(path)
    if found != seen:
        says = "; ".join(f"{name}: {(text.strip().splitlines() or [''])[0][:200]}" for name, text in found) or "none"
        raise BlockChanged("the block beside the state is not the one that was looked at (it was written, changed or "
                           f"removed meanwhile): nothing was lifted; it now says: {says}; look at it and clear it "
                           "again", found)
    for name, _ in seen:
        os.remove(path.parent / name)
    state.blocked = state.marker_error = None


def write_block(path: Path, state: GuardState) -> None:
    """Put the block of ``state`` beside ``path`` and leave the state file alone: for a state that could not be read, where
    nothing may be written over the file. One already there keeps what it says, unless this state's own block never
    reached the disk (``state.marker_error``): then it is written again. If it cannot be written, ``state.marker_error``
    says why; this never raises an ``OSError``."""
    if state.blocked is None:
        raise ValueError("there is no block to write")
    _write_marker(Path(path), state)


def block_reason(path: Path) -> str | None:
    """Why new orders are blocked, as the file beside the state ``path`` says; None ONLY if the folder can be listed
    and holds no such file. One that is empty or cannot be read blocks all the same. A folder that cannot be listed
    raises."""
    path = Path(path)
    found = _markers(path)
    if not found:
        return None
    try:
        with open(path.parent / found[0], encoding="utf-8", errors="replace") as f:
            lines = f.read(_MOST_TEXT).strip().splitlines()
    except OSError as e:
        return f"the block cannot be read ({e!r})"
    return lines[0] if lines else "the block says nothing"


def _markers(path: Path) -> list[str]:
    """The names in the folder that are this state's block, in any case of letters. Listed, never asked with
    ``exists``, which says "no" when it cannot tell."""
    name = (path.name + BLOCK_SUFFIX).casefold()
    return [n for n in os.listdir(path.parent) if n.casefold() == name]


def _write_marker(path: Path, state: GuardState) -> None:
    """Put the block of ``state`` on disk, or note in ``state.marker_error`` why not. One already there keeps what it
    says, unless this state's own block never reached the disk: then it is written over."""
    try:
        if state.marker_error is None and _markers(path):
            return
        with open(path.with_name(path.name + BLOCK_SUFFIX), "w", encoding="utf-8", errors="backslashreplace") as f:
            f.write(f"{state.blocked}\n{_MARKER_NOTE}\n")
            f.flush()
            os.fsync(f.fileno())
        state.marker_error = None
    except OSError as e:
        state.marker_error = repr(e)


def _describe(e: Exception) -> str:
    try:
        return repr(e)[:_MOST_TEXT // 2]
    except Exception:  # a value whose own text fails must not stop the block
        return type(e).__name__


def _checked_text(state: GuardState, now: datetime) -> str:
    """The text to write. Raises if ``state`` could not be loaded back from it as it is."""
    written = _to_dict(state, now)
    text = json.dumps(written, indent=1)
    back = _to_dict(_from_dict(json.loads(text), _ANY_TIME), now)
    for was, loaded in zip(written["orders"]["entries"], back["orders"]["entries"], strict=True):
        if was["sent"] is None and was["last_working"] is None:
            loaded["sent"] = None  # a load stamps a send still in flight; nothing else may differ
    if back != written:
        raise ValueError("it would load back changed")
    return text


def _to_dict(state: GuardState, now: datetime) -> dict:
    if not set(state.requests) <= set(SAVED_CALLS):  # these two would be left out without a word
        raise ValueError("request times under a key that is not saved")
    if state.baseline is not None and len(state.baseline) != 2:
        raise ValueError("a baseline that is not a date and an equity")
    return {
        "version": STATE_VERSION,
        "saved_at": now.isoformat(),
        "halted": state.halted,
        "baseline": None if state.baseline is None
        else {"date": state.baseline[0].isoformat(), "equity": str(state.baseline[1])},
        "baseline_history": state.baseline_history,
        "ids": state.ids,
        "orders": state.orders.to_dict(),
        "requests": {call.value: [t.isoformat() for t in state.requests.get(call, ())] for call in SAVED_CALLS},
    }


def load_state(path: Path, now: datetime) -> GuardState | None:
    """The saved state, or None ONLY if the folder can be listed and holds no such file and no block. A block is set
    on the result (``blocked``), also with no state file: that is a blocked fresh start. A folder that cannot be listed
    gives a block of its own ("cannot be checked"). A file that cannot be read, a missing folder, another version and
    anything malformed all raise: none of them is a fresh start. Save the result at once (see
    ``OrderList.from_dict``)."""
    path = Path(path)
    try:
        blocked = block_reason(path)
    except (FileNotFoundError, NotADirectoryError):
        raise  # no such folder: not a fresh start
    except OSError as e:  # a folder that cannot be listed: whether a block is there cannot be told, so it blocks
        blocked = f"the block cannot be checked ({e!r})"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        try:
            listed = path.name in os.listdir(path.parent)
        except OSError:
            listed = False  # the read said the file is not there; the listing cannot say more
        if listed:
            raise
        return None if blocked is None else GuardState(blocked=blocked)
    raw = json.loads(text)
    try:
        state = _from_dict(raw, now)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    state.blocked = blocked
    return state


def _from_dict(raw: object, now: datetime) -> GuardState:
    """The state the parsed file holds; anything else raises ``ValueError``."""
    if not isinstance(raw, dict) or raw.get("version") != STATE_VERSION:
        found = raw.get("version") if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"not a version {STATE_VERSION} state file (found {found!r}); refusing to treat it as a "
                         "fresh start")
    missing = [k for k in _KEYS if k not in raw]
    if missing:
        raise ValueError(f"malformed state file, missing {missing}")
    unknown = sorted(set(raw) - set(_KEYS))
    if unknown:
        raise ValueError(f"malformed state file, unknown keys {unknown}")
    try:
        halted, base, history, ids = raw["halted"], raw["baseline"], raw["baseline_history"], raw["ids"]
        if not (halted is None or (isinstance(halted, str) and halted)):
            raise TypeError("bad halt reason")
        if not isinstance(history, list) or not isinstance(ids, dict):
            raise TypeError("bad history or ids")
        for cid, rec in ids.items():
            _check_id(cid, rec)
        saved_at = datetime.fromisoformat(raw["saved_at"])
        if saved_at.utcoffset() is None:
            raise ValueError("the time it was saved has no UTC offset")
        baseline = None
        if base is not None:
            if set(base) != {"date", "equity"}:
                raise ValueError("bad baseline")
            baseline = (date.fromisoformat(base["date"]), Decimal(base["equity"]))
            if not isinstance(base["equity"], str) or not baseline[1].is_finite():
                raise ValueError("bad baseline equity")
        requests = {}
        if set(raw["requests"]) != {call.value for call in SAVED_CALLS}:
            raise ValueError("bad saved request times")
        for call in SAVED_CALLS:
            times = raw["requests"][call.value]
            if not isinstance(times, list):
                raise TypeError(f"bad times for {call.value}")
            requests[call] = tuple(datetime.fromisoformat(t) for t in times)
            if any(t.utcoffset() is None for t in requests[call]):
                raise ValueError(f"a saved time for {call.value} has no UTC offset")
        return GuardState(OrderList.from_dict(raw["orders"], now), halted, baseline, list(history), dict(ids),
                          requests, saved_at)
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as e:
        raise ValueError(f"malformed state file ({e!r})") from e


def _check_id(cid: str, rec: object) -> None:
    """One record of the id ledger, or ``ValueError``."""
    def text_or_none(value: object) -> bool:
        return value is None or (isinstance(value, str) and bool(value))

    if not (cid.strip() and isinstance(rec, dict) and set(rec) == set(_ID_KEYS)
            and (rec["fp"] is None or isinstance(rec["fp"], str))
            and (rec["reject"] is None or isinstance(rec["reject"], str))
            and text_or_none(rec["note"]) and (rec["fp"] is not None or rec["note"] is not None)):
        raise ValueError(f"bad id entry {cid!r}")
