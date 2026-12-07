"""State file version 5: what it keeps across a restart (check 13), that nothing unreadable, missing or of
another version is taken for a fresh start, and the block a refused save leaves beside it."""
import json
import os
import threading
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest
from test_order_list import CAL, TUE, at, expire, order, release, row, says, sent

from mizan.brokers.base import OrderStatus, OrderType, Side, TimeInForce
from mizan.brokers.limiter import Call
from mizan.risk import state as state_module
from mizan.risk.order_list import NO_SUCH_ORDER, OrderList
from mizan.risk.session import NY
from mizan.risk.state import GuardState, StateRefused, block_reason, lift_block, load_state, save_state


RECORD = {"fp": "abc", "reject": None, "note": None}
RELEASED = {"fp": None, "reject": None, "note": "released: checked in the app"}   # an order Mizan did not send


def full_state():
    """One of everything: never seen, hand-placed, in flight, asked to cancel, a disputed side, two symbols, a
    foreign one, finished (its send refused) and expired exits, unreadable fields, ids that left as final."""
    book = sent(order("never", 3), order("flattenDone", 4), order("flattenOld", 2), order("gone", 1))
    book.seen([row("hand", None, side=None, symbol=None, kind=OrderType.OTHER, tif=TimeInForce.UNKNOWN, limit=None),
               row("twice", 2), row("stop", 5, kind=OrderType.STOP_LOSS, limit=None, stop=95, tif=TimeInForce.GTC),
               row("odd", 1, symbol="BRK.B"), row("", 9)], at(24, 11))
    book.seen([row("twice", 2, side=Side.BUY, symbol="AAPL")], at(24, 11, 5))
    book.cancel_asked("stop", at(24, 12))
    book.send_refused("flattenDone", nothing_was_sent=False)
    book.sending(order("flying", 6), at(24, 12))
    book.status("flattenDone", says("flattenDone", OrderStatus.CANCELLED, D(0)), at(24, 12))
    expire(book, "flattenOld", now=at(25, 9))
    book.status("gone", says("gone"), at(25, 9))
    return GuardState(book, "daily loss limit reached", (date(2026, 11, 25), D("20000.50")),
                      [{"date": "2026-11-25", "equity": "20000.50", "reason": "start"}],
                      {"never": RECORD, "no": {"fp": "d", "reject": "too big", "note": None}, "hand": RELEASED},
                      {Call.PLACE: (at(25, 10), at(25, 10, 1)), Call.CANCEL: (at(25, 10, 2),)})


def saved(tmp_path, state=None):
    path = tmp_path / "state.json"
    save_state(path, state or full_state(), at(25, 11))
    return path


def test_everything_saved_comes_back(tmp_path):
    before = full_state()
    after = load_state(saved(tmp_path, before), at(25, 12))
    assert after.saved_at == at(25, 11) and before.saved_at is None
    assert after.blocked is None and after.marker_error is None
    assert (after.halted, after.baseline, after.baseline_history, after.ids, after.requests) == (
        before.halted, before.baseline, before.baseline_history, before.ids, before.requests)
    kept = {e.client_order_id: e for e in before.orders.entries() if e.client_order_id}
    back = {e.client_order_id: e for e in after.orders.entries()}
    assert set(back) == set(kept) == {"never", "flattenDone", "flattenOld", "hand", "twice", "stop", "odd",
                                      "flying"}
    for cid in set(kept) - {"flying"}:
        assert back[cid] == kept[cid], cid
    assert after.orders.knows("gone")                                  # still ignored for the day
    after.orders.seen([row("gone")], at(25, 11))
    assert after.orders.get("gone") is None


def test_a_reload_changes_no_decision(tmp_path):
    before = full_state().orders
    before.seen([row("twice", 2)], at(25, 10))                         # as any sizing does first: a fresh read
    after = load_state(saved(tmp_path, GuardState(before)), at(25, 10)).orders
    after.seen([row("twice", 2)], at(25, 10))
    before.send_ended("flying", at(25, 10))                            # the one declared difference
    marks = [book.mark() for book in (before, after)]
    for book in (before, after):
        book.seen([row("twice", 2)], at(25, 10))
    for symbol in ("NVDA", "AAPL", "MSFT"):
        assert (after.reserving(symbol, D(10), read_since=marks[1])
                == before.reserving(symbol, D(10), read_since=marks[0]))
    assert after.buys() == before.buys() and after.buy_blockers() == before.buy_blockers()
    assert after.unattributed() == before.unattributed() and after.ended_exits() == before.ended_exits()
    later = at(30, 17)
    expired = []
    for book in (before, after):
        since = book.mark()
        book.seen([row("twice", 2)], later)
        expired.append([book.expire(cid, NO_SUCH_ORDER, later, CAL, read_since=since)
                        for cid in ("never", "flying", "hand", "stop", "twice", "odd")])
    assert expired[1] == expired[0] and any(expired[1])
    assert after.to_dict() == before.to_dict()


def test_a_send_cut_off_by_a_stop_counts_from_the_load_and_that_moment_is_saved(tmp_path):
    book = OrderList()
    book.sending(order("a"), TUE)
    path = saved(tmp_path, GuardState(book))
    first = load_state(path, at(25, 17))                               # after Wednesday's close
    assert first.orders.get("a").sent == at(25, 17)
    save_state(path, first, at(25, 17))
    second = load_state(path, at(27, 13))                              # a later restart must not move it
    assert second.orders.get("a").sent == at(25, 17)
    assert expire(second.orders, now=at(27, 13)) is True


def test_a_load_by_a_clock_that_was_ahead_does_not_stop_a_release(tmp_path):
    book = OrderList()
    book.sending(order("a"), TUE)                                      # cut off mid-send, so the load stamps it
    after = load_state(saved(tmp_path, GuardState(book)), at(24, year=2027)).orders
    assert after.get("a").sent == at(24, year=2027)
    release(after, "a")
    assert after.entries() == ()


def test_no_read_comes_back_with_a_loaded_list(tmp_path):
    book = sent(order("flattenA", 3))
    book.seen([row("flattenA", 3)], TUE)
    after = load_state(saved(tmp_path, GuardState(book)), TUE).orders
    assert [q for _, q in after.reserving("NVDA", D(10), read_since=after.mark())] == [D(10)]
    assert [q for _, q in after.reserving("NVDA", D(10), read_since=0)] == [D(10)]


def test_a_send_that_ended_or_was_seen_is_not_restamped(tmp_path):
    book = sent(order("a"))
    book.sending(order("b"), TUE)
    book.seen([row("b")], at(24, 11))
    after = load_state(saved(tmp_path, GuardState(book)), at(30)).orders
    assert after.get("a").sent == TUE and after.get("b").sent is None


def test_a_proven_absence_is_the_only_fresh_start(tmp_path, monkeypatch):
    assert load_state(tmp_path / "state.json", TUE) is None
    with pytest.raises(FileNotFoundError):
        load_state(tmp_path / "no-such-folder" / "state.json", TUE)
    (tmp_path / "folder.json").mkdir()
    with pytest.raises(OSError):
        load_state(tmp_path / "folder.json", TUE)
    path = saved(tmp_path)
    for error in (PermissionError, OSError, FileNotFoundError):        # the file is there but cannot be read
        def broken(self, *a, error=error, **k):
            raise error("cannot read")

        monkeypatch.setattr(Path, "read_text", broken)
        monkeypatch.setattr(Path, "exists", lambda *a, **k: False)     # asking says "no" when it cannot tell
        with pytest.raises(error):
            load_state(path, TUE)


def edit(path, change):
    raw = json.loads(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(json.dumps(raw), encoding="utf-8")


def entry(raw, cid="never"):
    return next(e for e in raw["orders"]["entries"] if e["client_order_id"] == cid)


def record(raw, **fields):
    raw["ids"]["x"] = {**RECORD, **fields}


@pytest.mark.parametrize("change", [
    lambda r: r.update(version=4), lambda r: r.update(version=6), lambda r: r.pop("version"),
    lambda r: r.pop("halted"), lambda r: r.pop("orders"), lambda r: r.pop("requests"), lambda r: r.pop("ids"),
    lambda r: r.update(halted=""), lambda r: r.update(halted=True), lambda r: r.update(baseline_history={}),
    lambda r: r.update(ids=[]), lambda r: record(r, fp=1), lambda r: record(r, reject=False),
    lambda r: record(r, note=""), lambda r: record(r, note=3), lambda r: record(r, fp=None),
    lambda r: record(r, more=1), lambda r: r["ids"].update(x={}), lambda r: r["ids"].update(x="abc"),
    lambda r: r["ids"].update(x={"fp": "a", "reject": None}), lambda r: r["ids"].update({" ": RECORD}),
    lambda r: r.pop("saved_at"), lambda r: r.update(saved_at=None),
    lambda r: r.update(saved_at="2026-11-25T10:00:00"), lambda r: r.update(blocked="a refused save"),
    lambda r: r["baseline"].update(more=1), lambda r: r["requests"].update({"preview order": []}),
    lambda r: r["orders"].update(more=1),
    lambda r: r["baseline"].update(equity="NaN"), lambda r: r["baseline"].update(equity=5),
    lambda r: r["baseline"].update(date="soon"),
    lambda r: r["requests"].pop("place order"), lambda r: r["requests"].update({"cancel order": "now"}),
    lambda r: r["requests"].update({"place order": ["2026-11-25T10:00:00"]}),
    lambda r: r.update(orders=[]), lambda r: r["orders"].pop("finals"), lambda r: r["orders"].update(entries={}),
    lambda r: r["orders"]["entries"].append(entry(r)), lambda r: r["orders"]["entries"].append("x"),
    lambda r: r["orders"]["finals"].update({"": "2026-11-25"}), lambda r: r["orders"]["finals"].update(x="soon"),
    lambda r: entry(r).update(client_order_id=""), lambda r: entry(r).update(symbols="NVDA"),
    lambda r: entry(r).update(symbols=[""]), lambda r: entry(r).update(symbols=[3]),
    lambda r: entry(r).update(symbols=["nvda"]), lambda r: entry(r).update(symbols=["NVDА"]),   # Cyrillic
    lambda r: entry(r).update(symbols=["ＮＶＤＡ"]), lambda r: entry(r).update(symbols=["NVDA", "NVDA"]),
    lambda r: entry(r).pop("symbols"), lambda r: entry(r).update(symbol="NVDA"), lambda r: entry(r).update(more=1),
    lambda r: entry(r).update(foreign="yes"), lambda r: entry(r).update(side_disputed=1),
    lambda r: entry(r).update(send_refused_by_broker=None), lambda r: entry(r).update(side="sell"),
    lambda r: entry(r).update(side_disputed=True),                       # disputed, yet it has a side
    lambda r: entry(r).update(send_refused_by_broker=True),              # no exit
    lambda r: entry(r).update(ended={"status": "FILLED", "filled": None}),
    lambda r: entry(r).update(sent_quantity=3), lambda r: entry(r).update(sent_quantity="0"),
    lambda r: r["orders"]["finals"].update(never="2026-11-25"),         # unfinished and finished
    lambda r: r["orders"]["finals"].update(flattenOld="2026-11-25"),    # only expired, yet finished
    lambda r: entry(r, "flattenOld")["ended"].update(filled="1"),
    lambda r: entry(r, "flattenDone")["ended"].update(more=1),
    lambda r: entry(r).update(order_type="X"), lambda r: entry(r).update(time_in_force=None),
    lambda r: entry(r).update(quantity=3), lambda r: entry(r).update(quantity="NaN"),
    lambda r: entry(r).update(quantity="0"), lambda r: entry(r).update(limit_price="-1"),
    lambda r: entry(r).update(joined=None), lambda r: entry(r).update(sent="2026-11-25T10:00:00"),
    lambda r: entry(r).update(last_working=5), lambda r: entry(r).pop("cancel_asked"),
    lambda r: entry(r, "flattenDone")["ended"].update(status="ACCEPTED"),
    lambda r: entry(r, "flattenDone")["ended"].update(filled="-1"),
    lambda r: entry(r, "flattenDone").update(ended={}),
])
def test_anything_malformed_or_of_another_version_is_refused(tmp_path, change):
    path = saved(tmp_path)
    edit(path, change)
    with pytest.raises(ValueError):
        load_state(path, TUE)


def test_a_refused_load_names_the_file(tmp_path):
    path = saved(tmp_path)
    edit(path, lambda r: r.pop("halted"))
    with pytest.raises(ValueError, match="state.json: malformed"):
        load_state(path, TUE)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", "5"])
def test_a_file_that_is_not_a_state_file_is_refused(tmp_path, text):
    path = tmp_path / "state.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_state(path, TUE)


def test_a_version_4_file_of_the_removed_guard_is_not_read_as_a_state(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"version": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a version 5"):
        load_state(path, TUE)


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def full(*a, **k):
    raise OSError("disk full")


@pytest.mark.parametrize("what", ["open", "fsync", "replace"])
def test_a_disk_fault_keeps_the_last_file_whole_and_is_no_refusal(tmp_path, monkeypatch, what):
    path = saved(tmp_path)
    before = path.read_bytes()
    where = (state_module, "open") if what == "open" else (state_module.os, what)
    monkeypatch.setattr(*where, full, raising=False)
    state = GuardState()
    with pytest.raises(OSError, match="disk full") as failed:
        save_state(path, state, TUE)
    assert not isinstance(failed.value, StateRefused) and state.blocked is None
    assert path.read_bytes() == before and names(tmp_path) == ["state.json"]


def test_an_interrupted_save_leaves_no_temporary_file(tmp_path, monkeypatch):
    path = saved(tmp_path)
    before = path.read_bytes()

    def interrupt(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(state_module.os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        save_state(path, GuardState(), TUE)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_ids_that_the_written_text_would_merge_are_not_saved(tmp_path):
    book = OrderList()                                                 # two ids here, one once written as JSON
    book.seen([row("\ud800\udc00"), row("\U00010000")], TUE)
    assert len(book.entries()) == 2
    with pytest.raises(StateRefused, match="state not saved"):
        save_state(tmp_path / "state.json", GuardState(book), TUE)


def test_each_thread_writes_its_own_temporary_file(tmp_path, monkeypatch):
    names = []
    real = os.replace
    monkeypatch.setattr(state_module.os, "replace", lambda a, b: (names.append(Path(a).name), real(a, b)))
    saved(tmp_path)
    assert names == [f"state.json.{os.getpid()}.{threading.get_ident()}.tmp"]


def test_a_temporary_file_that_cannot_be_removed_does_not_hide_why_the_save_failed(tmp_path, monkeypatch):
    def full(*a):
        raise OSError("disk full")

    def locked(*a, **k):
        raise PermissionError("in use")

    monkeypatch.setattr(state_module.os, "replace", full)
    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(OSError, match="disk full"):
        save_state(tmp_path / "state.json", GuardState(), TUE)


class Unwritable(OrderList):
    def to_dict(self):
        raise RuntimeError("not a value, type or attribute error")


class Unprintable(Exception):
    def __repr__(self):
        raise RuntimeError("no text for this")


class Wordless(OrderList):
    def to_dict(self):
        raise Unprintable


class OutOfMemory(OrderList):
    def to_dict(self):
        raise MemoryError


def side_as_text():
    book = sent(order("a"))
    book._entries["a"] = replace(book.get("a"), side="SELL")           # sending() itself refuses this
    return book


def nested():
    deep = []
    for _ in range(100_000):
        deep = [deep]
    return [{"deep": deep}]


def refuse(path, state=None, now=at(25, 12)):
    """A save of a state that cannot be loaded back (by default, an empty halt reason)."""
    state = state or GuardState(halted="")
    with pytest.raises(StateRefused, match="state not saved") as refused:
        save_state(path, state, now)
    return state, refused.value


@pytest.mark.parametrize("bad", [
    dict(halted=""), dict(halted=True), dict(halted=object()),
    dict(baseline=(date(2026, 11, 24), D("NaN"))), dict(baseline=("2026-11-24", D(1))),
    dict(baseline=(date(2026, 11, 24), D(1), "more")), dict(baseline=5),
    dict(baseline_history=[{"equity": D(1)}]), dict(baseline_history={}),
    dict(baseline_history=[("a", "pair")]), dict(baseline_history=[{1: "a"}]),
    dict(baseline_history=[{"x": float("nan")}]), dict(baseline_history=nested()),
    dict(ids={"x": {"fp": None, "reject": None, "note": None}}), dict(ids={"x": {}}),
    dict(ids={1: RECORD}), dict(ids={"": RECORD}), dict(ids={"x": {**RECORD, "more": 1}}),
    dict(orders=Unwritable()), dict(orders=Wordless()), dict(orders=side_as_text),
    dict(requests={Call.PLACE: (datetime(2026, 11, 25, 10),), Call.CANCEL: ()}),
    dict(requests={Call.PLACE: ("now",), Call.CANCEL: ()}),
    dict(requests={"place order": (TUE,)}),
    dict(requests={Call.PLACE: (), Call.CANCEL: (), Call.PREVIEW: (TUE,)}),
    dict(requests=None), dict(orders=None),
], ids=lambda bad: next(iter(bad)))
def test_a_state_that_could_not_be_loaded_back_is_refused_and_blocks(tmp_path, bad):
    path = saved(tmp_path)
    before = path.read_bytes()
    bad = {key: value() if callable(value) else value for key, value in bad.items()}   # built when the test runs
    state, _ = refuse(path, GuardState(**bad))
    assert path.read_bytes() == before and names(tmp_path) == ["state.json", "state.json.blocked"]
    assert state.blocked and load_state(path, TUE).blocked == state.blocked


@pytest.mark.parametrize("fine", [
    dict(requests={Call.PLACE: (TUE,)}),
    dict(requests={Call.PLACE: (datetime(2026, 11, 1, 1, 30, tzinfo=NY, fold=1),), Call.CANCEL: ()}),
    dict(baseline_history=[{"date": "2026-11-25", "n": 1, "x": 0.1, "ok": True, "none": None, "list": [1]}]),
], ids=["one kind of request", "the repeated hour of a clock change", "plain history values"])
def test_an_ordinary_state_is_not_refused(tmp_path, fine):
    state = GuardState(**fine)
    save_state(tmp_path / "state.json", state, TUE)
    assert state.blocked is None and names(tmp_path) == ["state.json"]


@pytest.mark.parametrize("now", [datetime(2026, 11, 24, 10), None, "2026-11-24T10:00:00+00:00"],
                         ids=["no offset", "none", "text"])
def test_a_save_without_a_usable_time_is_the_callers_fault_and_blocks_nothing(tmp_path, now):
    state = GuardState(halted="")                                      # even for a state that would be refused
    with pytest.raises(ValueError, match="UTC offset"):
        save_state(tmp_path / "state.json", state, now)
    assert state.blocked is None and names(tmp_path) == []


def test_running_out_of_memory_blocks_nothing(tmp_path):
    state = GuardState(OutOfMemory())
    with pytest.raises(MemoryError):
        save_state(tmp_path / "state.json", state, TUE)
    assert state.blocked is None and names(tmp_path) == []


# ---------------- the block ----------------
def test_a_refused_save_writes_the_block_beside_the_state(tmp_path):
    path = saved(tmp_path)
    state, error = refuse(path)
    assert state.blocked.startswith("state not saved at 2026-11-25T12:00") and "bad halt reason" in state.blocked
    assert state.marker_error is None and "NOT on disk" not in str(error)
    marker = (tmp_path / "state.json.blocked").read_text(encoding="utf-8")
    assert marker.startswith(state.blocked + "\n") and "clear_block" in marker
    assert block_reason(path) == state.blocked and "blocked" not in json.loads(path.read_text(encoding="utf-8"))


def test_the_block_is_flushed_to_disk(tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(state_module.os, "fsync", done.append)
    refuse(tmp_path / "state.json")
    assert len(done) == 1


def test_the_first_reason_stays_and_a_later_save_lifts_nothing(tmp_path):
    path = saved(tmp_path)
    state, _ = refuse(path)
    first = state.blocked
    state.halted = True
    refuse(path, state, at(25, 13))
    assert state.blocked == first and block_reason(path) == first
    state.halted = None
    save_state(path, state, at(25, 14))                                # the state saves again; the block stays
    assert state.blocked == first and load_state(path, TUE).blocked == first


def test_a_block_already_on_disk_keeps_what_it_says(tmp_path):
    marker, held = tmp_path / "state.json.blocked", b"an earlier reason, then a line typed by hand"
    marker.write_bytes(held)
    refuse(tmp_path / "state.json")                                    # a state that did not load that block
    assert marker.read_bytes() == held


def test_a_block_with_no_state_file_is_a_blocked_fresh_start(tmp_path):
    path = tmp_path / "state.json"
    state, _ = refuse(path)
    after = load_state(path, TUE)
    assert (after.blocked, after.saved_at, after.orders.entries()) == (state.blocked, None, ())
    save_state(path, after, TUE)
    assert load_state(path, TUE).blocked == state.blocked


@pytest.mark.parametrize("held,reason", [
    (b"", "the block says nothing"), (b" \n\n", "the block says nothing"), (b"made by hand\nmore", "made by hand"),
    (b"\xff\xfe", "\ufffd\ufffd"), (b"x" * 5000, "x" * 1000),
], ids=["empty", "blank", "by hand", "not text", "long"])
def test_a_block_blocks_whatever_it_holds(tmp_path, held, reason):
    path = saved(tmp_path)
    (tmp_path / "state.json.blocked").write_bytes(held)
    assert load_state(path, TUE).blocked == reason


def test_a_block_that_cannot_be_read_blocks(tmp_path):
    path = saved(tmp_path)
    (tmp_path / "state.json.blocked").mkdir()
    assert "cannot be read" in load_state(path, TUE).blocked


def test_a_block_is_found_in_any_case_of_letters_and_by_listing_not_by_asking(tmp_path, monkeypatch):
    path = saved(tmp_path)
    (tmp_path / "STATE.json.Blocked").write_text("x", encoding="utf-8")
    monkeypatch.setattr(Path, "exists", lambda *a, **k: False)
    monkeypatch.setattr(state_module.os.path, "exists", lambda *a, **k: False)
    assert load_state(path, TUE).blocked == "x"


def test_only_this_states_block_blocks_it(tmp_path):
    path = saved(tmp_path)
    for other in ("other.json.blocked", "state.json.blocked.bak", "state.json.blocked2", "state.blocked"):
        (tmp_path / other).write_text("x", encoding="utf-8")
    assert load_state(path, TUE).blocked is None and block_reason(path) is None


def test_a_folder_that_cannot_be_listed_is_never_taken_to_hold_no_block(tmp_path, monkeypatch):
    path = saved(tmp_path)
    with pytest.raises(FileNotFoundError):
        block_reason(tmp_path / "no-such-folder" / "state.json")
    with pytest.raises(FileNotFoundError):                         # a missing folder is still no fresh start
        load_state(tmp_path / "no-such-folder" / "state.json", TUE)

    def denied(*a):
        raise PermissionError("cannot list")

    monkeypatch.setattr(state_module.os, "listdir", denied)
    with pytest.raises(PermissionError):
        block_reason(path)
    # the load goes on: the state file reads, and the guard is told it is blocked ("cannot be checked")
    state = load_state(path, TUE)
    assert "cannot be checked" in state.blocked and state.halted == "daily loss limit reached"  # the file was read


def test_an_unlistable_folder_with_no_state_file_is_a_blocked_fresh_start(tmp_path, monkeypatch):
    def denied(*a):
        raise PermissionError("cannot list")

    monkeypatch.setattr(state_module.os, "listdir", denied)
    state = load_state(tmp_path / "state.json", TUE)
    assert state is not None and "cannot be checked" in state.blocked


def unwritable_block(monkeypatch):
    """The block cannot be written; the state file still can."""
    real = open

    def denied(file, *a, **k):
        if str(file).endswith(".blocked"):
            raise PermissionError("not allowed")
        return real(file, *a, **k)

    monkeypatch.setattr(state_module, "open", denied, raising=False)


def test_a_block_that_cannot_be_written_is_reported_and_written_at_a_later_save(tmp_path, monkeypatch):
    path = saved(tmp_path)
    unwritable_block(monkeypatch)
    state, error = refuse(path)
    assert state.blocked and "not allowed" in state.marker_error and "NOT on disk" in str(error)
    assert names(tmp_path) == ["state.json"] and load_state(path, TUE).blocked is None      # best effort only
    state.halted = "a halt"
    save_state(path, state, at(25, 13))                                # still not allowed; the state is saved
    assert state.blocked and state.marker_error and load_state(path, TUE).halted == "a halt"
    monkeypatch.undo()
    save_state(path, state, at(25, 14))
    assert state.marker_error is None and load_state(path, TUE).blocked == state.blocked


def test_a_later_save_that_fails_on_the_disk_still_tries_the_block_first(tmp_path, monkeypatch):
    path = saved(tmp_path)
    unwritable_block(monkeypatch)
    state, _ = refuse(path)
    monkeypatch.undo()
    monkeypatch.setattr(state_module.os, "replace", full)
    state.halted = None
    with pytest.raises(OSError, match="disk full"):
        save_state(path, state, at(25, 13))
    assert state.marker_error is None and block_reason(path) == state.blocked


def test_a_block_that_may_not_have_reached_the_disk_is_written_again(tmp_path, monkeypatch):
    path = tmp_path / "state.json"

    def no_flush(fd):
        raise OSError("no flush")

    monkeypatch.setattr(state_module.os, "fsync", no_flush)
    state, _ = refuse(path)
    assert "no flush" in state.marker_error
    monkeypatch.undo()
    (tmp_path / "state.json.blocked").write_bytes(b"")                 # as a power cut might leave it
    state.halted = None
    save_state(path, state, at(25, 13))
    assert state.marker_error is None and block_reason(path) == state.blocked


def test_a_block_deleted_by_hand_stays_in_this_run_and_is_gone_at_the_next_start(tmp_path):
    path = saved(tmp_path)
    state, _ = refuse(path)
    marker = tmp_path / "state.json.blocked"
    marker.unlink()
    state.halted = None
    save_state(path, state, at(25, 13))
    assert state.blocked and not marker.exists() and load_state(path, TUE).blocked is None
    state.halted = ""
    refuse(path, state, at(25, 14))                                    # a new refusal writes it again
    assert load_state(path, TUE).blocked == state.blocked


def test_lifting_the_block_saves_the_state_and_removes_it(tmp_path):
    path = saved(tmp_path)
    state, _ = refuse(path)
    (tmp_path / "state.json.blocked").rename(tmp_path / "State.json.BLOCKED")
    state.halted = "kept"
    lift_block(path, state, at(25, 13))
    assert state.blocked is None and names(tmp_path) == ["state.json"]
    after = load_state(path, TUE)
    assert (after.blocked, after.halted, after.saved_at) == (None, "kept", at(25, 13))


def test_a_block_that_never_reached_the_disk_can_be_lifted(tmp_path, monkeypatch):
    path = saved(tmp_path)
    unwritable_block(monkeypatch)
    state, _ = refuse(path)
    state.halted = None
    lift_block(path, state, at(25, 13))
    assert (state.blocked, state.marker_error) == (None, None) and names(tmp_path) == ["state.json"]


@pytest.mark.parametrize("fault", ["refused", "disk", "cannot remove", "no time"])
def test_the_block_stays_if_lifting_it_fails(tmp_path, monkeypatch, fault):
    path = saved(tmp_path)
    state, _ = refuse(path)
    first, now = state.blocked, at(25, 13)
    if fault != "refused":
        state.halted = None
    if fault == "disk":
        monkeypatch.setattr(state_module.os, "replace", full)
    if fault == "cannot remove":
        monkeypatch.setattr(state_module.os, "remove", full)
    if fault == "no time":
        now = None
    with pytest.raises((OSError, ValueError)):
        lift_block(path, state, now)
    assert state.blocked == first
    monkeypatch.undo()
    assert load_state(path, TUE).blocked == first


def test_the_file_is_flushed_to_disk_before_it_replaces_the_old_one(tmp_path, monkeypatch):
    done = []
    real_sync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(state_module.os, "fsync", lambda fd: (done.append("fsync"), real_sync(fd)))
    monkeypatch.setattr(state_module.os, "replace", lambda a, b: (done.append("replace"), real_replace(a, b)))
    saved(tmp_path)
    assert done == ["fsync", "replace"] and [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_an_empty_state_round_trips(tmp_path):
    after = load_state(saved(tmp_path, GuardState()), TUE)
    assert (after.halted, after.baseline, after.ids, after.orders.entries()) == (None, None, {}, ())
    assert after.requests == {Call.PLACE: (), Call.CANCEL: ()}


def test_times_keep_their_offset_across_a_restart(tmp_path):
    state = GuardState(requests={Call.PLACE: (datetime.fromisoformat("2026-11-25T23:00:00+08:00"),),
                                 Call.CANCEL: ()})
    after = load_state(saved(tmp_path, state), TUE)
    assert after.requests[Call.PLACE][0].utcoffset() == timedelta(hours=8)


def test_an_id_with_a_split_surrogate_pair_is_refused_and_not_saved_as_another_id(tmp_path):
    """JSON writes the two halves of a pair as two escapes and reads them back as ONE character: another id (review
    6c, M26)."""
    split = chr(0xD83D) + chr(0xDE00)
    state = GuardState(sent(order(split, 3)))
    path = tmp_path / "state.json"
    with pytest.raises(StateRefused):
        save_state(path, state, at(25, 11))
    assert not path.exists() and state.blocked
