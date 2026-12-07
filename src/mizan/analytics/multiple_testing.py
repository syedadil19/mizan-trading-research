"""Multiple-testing safeguards for walk-forward results.

``evaluate`` is the entry point for a result you intend to rely on. It checks the universe snapshot against its
file, requires a strategy id and version, records the experiment in the ledger BEFORE returning anything, runs the
permutation test with a seed derived from the experiment, records the p-value and returns the report with both
attached.

1. Luck within one experiment. Each fold's out-of-sample score is already free of in-fold selection bias; what
   it does not say is how large a result luck produces. ``run_null_test`` re-runs the ENTIRE walk-forward on
   reshuffled data and compares a statistic that REMOVES MARKET EXPOSURE: the mean excess over each symbol's
   own buy and hold at the same average exposure to it, net of a round trip. (Comparing raw returns is wrong:
   shuffling spreads the whole sample's drift over every window, so a strategy that is merely invested during a
   better test period would look "skilful".) Daily data is shuffled bar by bar; intraday data is tested BOTH by
   shuffling whole sessions and by shuffling bars within sessions, and the WORSE p-value is reported. Neither the
   statistic nor the method can be chosen, and a test cannot be run without recording it.

2. Trials across experiments. Every grid, window, size, cost, risk limit, objective, code change, symbol or data
   update tried is another trial. ``ExperimentLedger`` is an append-only record. Trials are told apart by identity
   (strategy id and version plus a description of the objects, analytics/identity.py) AND by their results; the
   count for a report is every distinct trial whose data overlaps it in time, whatever the symbol. That count
   feeds a Bonferroni adjustment, computed whenever the report is read.

Limits: the ledger cannot see what is not run through it (``run_walk_forward`` alone records nothing), choices
made by eye (an idea picked after looking at a chart, a date range chosen because it looked good), a different
ledger file, or deletion of its file. The checks catch accidents and hand-picked settings, not deliberate
fabrication of a result.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from mizan.analytics.identity import describe_objective
from mizan.analytics.walk_forward import (
    TIMING_STATISTIC,
    EvidencePolicy,
    LedgerEntry,
    NullTest,
    Objective,
    WalkForwardConfig,
    WalkForwardReport,
    identify_experiment,
    permutation_p_value,
    run_walk_forward,
    total_return_objective,
    valid_candidates,
)
from mizan.data.bars import BarSeries
from mizan.data.identity import data_fingerprint, overlaps
from mizan.data.permutation import permute_series, required_methods
from mizan.data.universe import UniverseSnapshot, verify_snapshot
from mizan.execution.sim_broker import SimBroker
from mizan.risk.config import RiskConfig
from mizan.strategy.base import Strategy

__all__ = ["DEFAULT_LEDGER", "TIMING_STATISTIC", "ExperimentLedger", "evaluate", "permutation_p_value",
           "run_null_test"]

DEFAULT_LEDGER = Path(__file__).resolve().parents[3] / "output" / "experiments.jsonl"
_ROW_KEYS = ("experiment_id", "result", "null", "p_value", "coverage", "data_fingerprint")


def run_null_test(series: Mapping[str, BarSeries], strategy_factory: Callable[..., Strategy],
                  param_grid: Mapping[str, Sequence], *, ledger: ExperimentLedger,
                  sim_factory: Callable[[Decimal], SimBroker],
                  risk_factory: Callable[[Sequence[str], Decimal], RiskConfig],
                  config: WalkForwardConfig, policy: EvidencePolicy = EvidencePolicy(),
                  objective: Objective = total_return_objective, allow_synthetic: bool = False,
                  n_permutations: int = 99, seed: int | str | None = None,
                  observed: WalkForwardReport | None = None, allow_independent: bool = False,
                  strategy_id: str | None = None, strategy_version: str | None = None, note: str = "") -> NullTest:
    """Permutation test of the whole walk-forward procedure, recorded in ``ledger`` before any reshuffle runs and
    again with its p-value. ``seed=None`` (the only value the evidence checklist accepts) derives it from the
    experiment. ``observed`` must be the report of exactly this data and experiment; without it,
    ``strategy_id`` and ``strategy_version`` are needed."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    grid, candidates, _ = valid_candidates(strategy_factory, param_grid)
    common = dict(sim_factory=sim_factory, risk_factory=risk_factory, config=config, policy=policy,
                  objective=objective)
    if observed is None:
        observed = run_walk_forward(series, strategy_factory, grid, allow_synthetic=allow_synthetic,
                                    strategy_id=strategy_id, strategy_version=strategy_version, **common)
    else:
        if data_fingerprint(series) != observed.data_fingerprint:
            raise ValueError("the observed report was produced from different data")
        identity, _ = identify_experiment(series, candidates, grid, config, objective, sim_factory(config.capital),
                                          risk_factory(list(series), config.capital), observed.strategy_id,
                                          observed.strategy_version)
        if identity != observed.experiment_id:
            raise ValueError("the observed report belongs to a different experiment (strategy, grid, config, "
                             "objective, costs or risk limits differ)")
    observed = replace(observed, null_test=None)
    name = observed.strategy_id or "unidentified"
    ledger.record(observed, name=name, note=note)       # counted even if anything after this fails
    seed = observed.expected_seed if seed is None else seed
    value = observed.mean_timing_excess
    components: list[tuple[str, Decimal, tuple[Decimal, ...]]] = []
    for method in required_methods(series):
        null_values = []
        for i in range(n_permutations):
            shuffled = permute_series(series, seed=f"{seed}:{method}:{i}", block=method,
                                      allow_independent=allow_independent)
            null_values.append(run_walk_forward(shuffled, strategy_factory, grid, allow_synthetic=True,
                                                validate=False, **common).mean_timing_excess)
        components.append((method, permutation_p_value(value, null_values), tuple(null_values)))
    worst = max(components, key=lambda c: c[1])         # the first of any ties
    result = NullTest(TIMING_STATISTIC, value, worst[2], worst[1], seed, ",".join(c[0] for c in components),
                      observed.data_fingerprint, observed.experiment_id, observed.result_digest, tuple(components),
                      independent=len({tuple(b.ts for b in s.bars) for s in series.values()}) > 1)
    ledger.record(observed.with_null_test(result), name=name, note=note)
    return result


def _null_settings(null_test: NullTest | None) -> list | None:
    if null_test is None:
        return None
    return [str(null_test.seed), null_test.n, null_test.block, null_test.statistic]


class ExperimentLedger:
    """Append-only JSON-lines record of experiments. Nothing here ever edits or deletes a line."""

    def __init__(self, path: Path = DEFAULT_LEDGER) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                for key in _ROW_KEYS:
                    row[key]  # noqa: B018  (required keys)
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{self.path}:{lineno}: malformed ledger line ({e!r})") from e
            rows.append(row)
        return rows

    @staticmethod
    def _count(rows: Sequence[dict]) -> int:
        """Distinct trials: each experiment-and-result once, or once per distinct permutation-test setting run on
        it. Runs with the same identity but different results are different trials."""
        settings: dict[tuple, set] = {}
        for row in rows:
            seen = settings.setdefault((row["experiment_id"], row["result"]), set())
            if row["null"] is not None:
                seen.add(tuple(row["null"]))
        return sum(max(1, len(seen)) for seen in settings.values())

    def total_experiments(self) -> int:
        return self._count(self.entries())

    def trials_for(self, report: WalkForwardReport) -> int | None:
        """Distinct trials recorded on data overlapping this report's in time, or None if this report (these
        results, and its permutation settings and p-value) is not itself recorded."""
        rows = self.entries()
        wanted = _null_settings(report.null_test)
        p = None if report.null_test is None else str(report.null_test.p_value)
        recorded = report.experiment_id is not None and any(
            r["experiment_id"] == report.experiment_id and r["result"] == report.result_digest
            and (wanted is None or (r["null"] == wanted and r["p_value"] == p)) for r in rows)
        if not recorded:
            return None
        return self._count([r for r in rows if overlaps(r["coverage"], report.coverage)])

    def record(self, report: WalkForwardReport, *, name: str, note: str = "", when: str | None = None) -> LedgerEntry:
        """Append this experiment (everything is taken from the report, so it cannot be mismatched)."""
        if report.experiment_id is None:
            raise ValueError(f"unidentified experiment: {report.identity_problem}")
        when = when or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p = report.null_test.p_value if report.null_test else None
        row = {"when": when, "name": name, "experiment_id": report.experiment_id,
               "result": report.result_digest, "null": _null_settings(report.null_test),
               "data_fingerprint": report.data_fingerprint,
               "coverage": {s: list(span) for s, span in report.coverage.items()},
               "oos_return": str(report.oos_total_return), "p_value": None if p is None else str(p),
               "synthetic": report.synthetic, "note": note}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return LedgerEntry(when, name, report.experiment_id, self.trials_for(report), report.oos_total_return, p,
                           report.synthetic, note)


def evaluate(series: Mapping[str, BarSeries], strategy_factory: Callable[..., Strategy],
             param_grid: Mapping[str, Sequence], *, strategy_id: str, strategy_version: str,
             universe: UniverseSnapshot, ledger: ExperimentLedger,
             sim_factory: Callable[[Decimal], SimBroker],
             risk_factory: Callable[[Sequence[str], Decimal], RiskConfig],
             config: WalkForwardConfig, policy: EvidencePolicy = EvidencePolicy(),
             objective: Objective = total_return_objective, n_permutations: int = 99,
             allow_synthetic: bool = False, acknowledge_warnings: str | None = None,
             allow_independent: bool = False, note: str = "", notes: Sequence[str] = ()) -> WalkForwardReport:
    """Run, record and test one experiment (see the module docstring). Refuses to start without a universe
    snapshot that matches its file (synthetic data excepted: it is never evidence), a strategy id and version,
    and an objective it can identify; returns nothing for an experiment it cannot identify."""
    if universe is None:
        raise ValueError("evaluate() requires a universe snapshot (data/universe.load_snapshot)")
    problem = verify_snapshot(universe)
    if problem and not all(s.is_synthetic for s in series.values()):
        raise ValueError(f"the universe snapshot is not verified: {problem}")
    if describe_objective(objective) is None:
        raise ValueError("evaluate() requires a named module-level objective function, not a lambda or partial")
    if not all(isinstance(v, str) and v.strip() for v in (strategy_id, strategy_version)):
        raise ValueError("evaluate() requires a strategy id and version")
    grid = {k: list(v) for k, v in param_grid.items()}
    common = dict(sim_factory=sim_factory, risk_factory=risk_factory, config=config, policy=policy,
                  objective=objective, allow_synthetic=allow_synthetic)
    report = run_walk_forward(series, strategy_factory, grid, universe=universe, strategy_id=strategy_id,
                              strategy_version=strategy_version, acknowledge_warnings=acknowledge_warnings,
                              notes=notes, **common)
    if report.experiment_id is None:
        raise ValueError(f"unidentified experiment: {report.identity_problem}")
    null_test = run_null_test(series, strategy_factory, grid, ledger=ledger, observed=report,
                              n_permutations=n_permutations, allow_independent=allow_independent, note=note,
                              **common)
    return report.with_null_test(null_test).with_ledger(ledger)
