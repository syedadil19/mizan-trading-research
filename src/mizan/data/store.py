"""Reproducible on-disk bar storage: one CSV per series plus a metadata sidecar.

The sidecar records a SHA-256 over the CSV bytes AND the metadata (symbol, timeframe, adjustment, source,
synthetic flag, ...), and loading verifies both it and the file name, so an accidental edit, truncation or
relabelling is refused. It is an integrity check, not a signature: someone who rewrites the hash can forge a
file. Saving never overwrites a file recorded with a different source or synthetic flag. Files go under
``data/bars/`` (git-ignored: market data is licensed and never committed). Writes are atomic.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from decimal import Decimal
from pathlib import Path

from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "data" / "bars"
COLUMNS = ("ts", "open", "high", "low", "close", "volume")
META_KEYS = ("symbol", "timeframe", "adjustment", "source", "is_synthetic", "fetched_at", "rows", "first_ts",
             "last_ts")


def series_path(directory: Path, series: BarSeries) -> Path:
    return Path(directory) / f"{series.symbol}_{series.timeframe.value}_{series.adjustment.value}.csv"


def _digest(csv_bytes: bytes, meta: dict) -> str:
    canonical = json.dumps({k: meta[k] for k in META_KEYS}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(csv_bytes + b"\x00" + canonical).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_series(series: BarSeries, directory: Path = DEFAULT_DIR) -> Path:
    """Write ``series`` and its sidecar; returns the CSV path. Decimals are written exactly (as strings).
    Refuses to overwrite a file that holds data of a different source or synthetic status."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = series_path(directory, series)
    meta_path = path.with_suffix(".meta.json")
    if path.exists() or meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            same = old["source"] == series.source and old["is_synthetic"] == series.is_synthetic
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f"{path.name} exists without a readable sidecar; refusing to overwrite it") from e
        if not same:
            raise ValueError(f"{path.name} holds data from {old['source']!r} (synthetic={old['is_synthetic']}); "
                             f"refusing to overwrite it with {series.source!r} "
                             f"(synthetic={series.is_synthetic}): use another directory or delete it deliberately")
    rows = [COLUMNS] + [(b.ts, str(b.open), str(b.high), str(b.low), str(b.close),
                         "" if b.volume is None else str(b.volume)) for b in series.bars]
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    meta = {
        "symbol": series.symbol, "timeframe": series.timeframe.value, "adjustment": series.adjustment.value,
        "source": series.source, "is_synthetic": series.is_synthetic, "fetched_at": series.fetched_at,
        "rows": len(series.bars), "first_ts": series.bars[0].ts if series.bars else None,
        "last_ts": series.bars[-1].ts if series.bars else None,
    }
    meta["sha256"] = _digest(raw, meta)
    _atomic_write(path, raw)
    _atomic_write(meta_path, json.dumps(meta, indent=1).encode("utf-8"))
    return path


def load_series(path: Path) -> BarSeries:
    """Read a series back. Raises ValueError if the sidecar is missing or malformed, the hash over data and
    metadata does not match, or the file name disagrees with the metadata."""
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise ValueError(f"{path.name}: missing sidecar {meta_path.name} (provenance unknown)")
    raw = path.read_bytes()
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected, actual = meta["sha256"], _digest(raw, meta)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{meta_path.name}: malformed sidecar ({e!r})") from e
    if actual != expected:
        raise ValueError(f"{path.name}: data or metadata do not match the recorded SHA-256 (edited or truncated)")
    reader = csv.DictReader(raw.decode("utf-8").splitlines())
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError(f"{path.name}: unexpected columns {reader.fieldnames}")
    bars = tuple(Bar(r["ts"], Decimal(r["open"]), Decimal(r["high"]), Decimal(r["low"]), Decimal(r["close"]),
                     None if r["volume"] == "" else Decimal(r["volume"])) for r in reader)
    series = BarSeries(symbol=meta["symbol"], timeframe=Timeframe(meta["timeframe"]),
                       adjustment=Adjustment(meta["adjustment"]), bars=bars, source=meta["source"],
                       is_synthetic=meta["is_synthetic"], fetched_at=meta["fetched_at"])
    if series_path(path.parent, series).name != path.name:
        raise ValueError(f"{path.name}: the file name does not match its metadata "
                         f"(expected {series_path(path.parent, series).name})")
    return series
