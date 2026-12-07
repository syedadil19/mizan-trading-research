"""Load the tradable universe from a Moomoo Shariah-list snapshot (docs/DECISIONS.md D2).

The list is the chosen authority; this module only reads it. It does not certify compliance.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "universe" / "moomoo_shariah_us.csv"
UNIVERSE_DIR = DEFAULT_PATH.parent      # the only place a snapshot used for research may live


@dataclass(frozen=True)
class UniverseEntry:
    ticker: str
    company: str
    market: str


def load_universe(path: Path = DEFAULT_PATH) -> list[UniverseEntry]:
    """Read the snapshot CSV (columns ticker,company,market; UTF-8 with optional BOM).

    Raises ValueError on a missing column, blank/invalid ticker, or duplicate ticker, so a bad
    snapshot fails loudly instead of silently shrinking or widening the universe.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"ticker", "company", "market"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        entries: list[UniverseEntry] = []
        seen: set[str] = set()
        for line_no, row in enumerate(reader, start=2):
            ticker = (row["ticker"] or "").strip().upper()
            if not ticker or not ticker.isalpha():
                raise ValueError(f"{path}:{line_no}: bad ticker {row['ticker']!r}")
            if ticker in seen:
                raise ValueError(f"{path}:{line_no}: duplicate ticker {ticker}")
            seen.add(ticker)
            entries.append(UniverseEntry(ticker, (row["company"] or "").strip(), (row["market"] or "").strip()))
    return entries


def tickers(path: Path = DEFAULT_PATH) -> frozenset[str]:
    return frozenset(e.ticker for e in load_universe(path))


@dataclass(frozen=True)
class UniverseSnapshot:
    """The list a research result was restricted to: recorded in reports so it can be checked later.
    Applying today's list to past data is itself a selection bias (docs/DECISIONS.md D2)."""

    tickers: frozenset[str]
    snapshot_date: str      # the date the list was taken (YYYY-MM-DD)
    sha256: str             # of the CSV file
    path: str


def load_snapshot(snapshot_date: str, path: Path = DEFAULT_PATH) -> UniverseSnapshot:
    """Load the list together with its provenance. The date is the operator's: it is not in the file."""
    if date.fromisoformat(snapshot_date) > date.today():  # also raises ValueError on anything but a real date
        raise ValueError(f"the snapshot date {snapshot_date} is in the future")
    raw = Path(path).read_bytes()
    return UniverseSnapshot(tickers(path), snapshot_date, hashlib.sha256(raw).hexdigest(), str(path))


def verify_snapshot(snapshot: UniverseSnapshot, today: date | None = None) -> str | None:
    """Check a snapshot against the file it claims to come from. Returns what is wrong, or None. This catches a
    hand-built or outdated object; it cannot tell whether the file really is the list that was exported."""
    today = date.today() if today is None else today
    try:
        taken = date.fromisoformat(snapshot.snapshot_date)
    except ValueError:
        return f"{snapshot.snapshot_date!r} is not a date"
    if taken > today:
        return f"the snapshot date {taken} is in the future"
    path = Path(snapshot.path).resolve()
    if UNIVERSE_DIR.resolve() not in path.parents:
        return f"{path} is not in {UNIVERSE_DIR}"
    try:
        raw, listed = path.read_bytes(), tickers(path)
    except (OSError, ValueError) as e:
        return f"{path} cannot be read ({e})"
    if hashlib.sha256(raw).hexdigest() != snapshot.sha256:
        return "the file's hash differs from the snapshot's"
    if listed != snapshot.tickers:
        return "the snapshot's tickers differ from the file's"
    return None


def tradable(symbol: str, universe: frozenset[str]) -> bool:
    """True only if the symbol is on the snapshot. A symbol dropped from the list is not tradable."""
    return symbol in universe
