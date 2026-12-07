"""Calibration of the permutation test: does it cry wolf on noise, and does it see a real edge?

    python scripts/null_calibration.py [datasets] [permutations]      # defaults: 60 datasets, 39 reshuffles

Part 1 (false alarms): many independent random walks, which contain no timing structure by construction.
A well-calibrated test gives p <= 0.05 about 5% of the time and p <= 0.10 about 10% of the time.
Part 2 (power): planted-edge series of varying strength; the test should flag them.
Part 3 (the drift trap): random walks that fall early and rise later, so later test windows look better than
the sample as a whole. Plain exposure must NOT look like skill: rates should stay near nominal.

ARTIFICIAL DATA. This calibrates the TEST, not any strategy.
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from helpers_wf import SMALL_CFG, SMALL_GRID, costed_sim, risk_factory, sma_factory, trend_series  # noqa: E402

from mizan.analytics.multiple_testing import ExperimentLedger, run_null_test  # noqa: E402
from mizan.data.bars import Bar, Timeframe  # noqa: E402
from mizan.data.synthetic import generate_series  # noqa: E402
from mizan.risk.session import load_calendar  # noqa: E402

CALENDAR = load_calendar()
SCRATCH = Path(tempfile.mkdtemp(prefix="mizan-calibration-"))     # calibration runs are not research results


def p_for(series, permutations: int, seed: int, allow_synthetic: bool) -> Decimal:
    ledger = ExperimentLedger(SCRATCH / f"ledger-{seed}-{series.bars[-1].close}.jsonl")
    return run_null_test({"NVDA": series}, sma_factory(), SMALL_GRID, sim_factory=costed_sim,
                         risk_factory=risk_factory, config=SMALL_CFG, n_permutations=permutations, seed=seed,
                         allow_synthetic=allow_synthetic, ledger=ledger, strategy_id="sma-calibration",
                         strategy_version="1").p_value


def with_drift_change(series, down: str = "0.994", up: str = "1.004"):
    """Tilt a random walk: a steady fall over the first third of the bars, a steady rise afterwards."""
    factor, bars = Decimal(1), []
    for i, b in enumerate(series.bars):
        factor *= Decimal(down) if i < len(series.bars) // 3 else Decimal(up)
        o, h, low, c = ((x * factor).quantize(Decimal("0.01")) for x in (b.open, b.high, b.low, b.close))
        bars.append(Bar(b.ts, o, max(h, o, c), min(low, o, c), c, b.volume))
    return replace(series, bars=tuple(bars))


def main(datasets: int = 60, permutations: int = 39) -> int:
    print(f"False alarms on {datasets} random walks, {permutations} reshuffles each "
          f"(smallest possible p = {1 / (permutations + 1):.3f})")
    ps = []
    for k in range(datasets):
        series = generate_series("NVDA", Timeframe.D1, date(2026, 3, 2), date(2026, 11, 20), CALENDAR, seed=1000 + k)
        ps.append(p_for(series, permutations, k, allow_synthetic=True))
    for threshold in (Decimal("0.05"), Decimal("0.10"), Decimal("0.25")):
        hits = sum(p <= threshold for p in ps)
        print(f"  p <= {threshold}: {hits}/{datasets} = {hits / datasets:.1%} (a calibrated test gives about "
              f"{threshold:.0%})")
    print(f"  mean p = {sum(ps) / len(ps):.3f} (about 0.5 for a calibrated test)")
    print(f"Drift trap: {datasets} walks falling for the first third, rising after (no timing structure within either part)")
    drifted = []
    for k in range(datasets):
        series = generate_series("NVDA", Timeframe.D1, date(2026, 3, 2), date(2026, 11, 20), CALENDAR, seed=5000 + k,
                                 annual_drift=0.0)
        drifted.append(p_for(with_drift_change(series), permutations, k, allow_synthetic=True))
    for threshold in (Decimal("0.05"), Decimal("0.10"), Decimal("0.25")):
        hits = sum(p <= threshold for p in drifted)
        print(f"  p <= {threshold}: {hits}/{datasets} = {hits / datasets:.1%}")
    print("Power on planted edges (zig-zag legs of 20 bars):")
    for step in ("0.004", "0.008", "0.012"):
        series = trend_series(n=160, leg=20, step=float(step))
        print(f"  daily move {step}: p = {p_for(series, permutations, 7, allow_synthetic=False):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*(int(a) for a in sys.argv[1:3])))
