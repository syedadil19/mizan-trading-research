"""Random runs of the rebuilt guard through the fault harness. Not part of the registered search: it writes
nothing, prints one line of JSON and touches no broker.

    python scripts/chaos_new_guard.py MODE FIRST_SEED COUNT [PROJECT_ROOT]

MODE: plain (the registered write-fault rates, no read limits, check 13 on a second run), strict (Webull's strictest
limits) or clean (no failed or refused write and no crash, check 13 on a second run). Reports which checks fire; none
is expected to.
"""
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / "tests")]
from chaos.checks import CHECKS, check13, without_reloads  # noqa: E402
from chaos.generate import generate, load_settings  # noqa: E402
from chaos.new_guard_adapter import NewGuardAdapter, new_guard_settings  # noqa: E402
from chaos.runner import run  # noqa: E402

MODE = sys.argv[1]
settings = new_guard_settings(load_settings(), strict=MODE == "strict", clean=MODE == "clean")
first, count = int(sys.argv[2]), int(sys.argv[3])
found, examples, errors, paths = Counter(), {}, Counter(), Counter()
for seed in range(first, first + count):
    scenario = generate(settings, seed)
    trace = run(scenario, settings, NewGuardAdapter)
    assert not trace.harness_errors, (seed, trace.harness_errors[:3])
    for s in trace.steps:
        errors[str(s.error)] += 1
        paths["sends"] += sum(c.method == "place_order" for c in s.calls)
        paths["released"] += bool(s.released and s.released[1])
        paths["release refused"] += bool(s.released and not s.released[1])
        paths["restart"] += s.action == "restart"
        paths["crash"] += s.error == "crash"
        paths["refused write"] += any(k == "refused" for _, k in s.writes)
        paths["failed write"] += any(k == "failed" for _, k in s.writes)
        paths["block lifted"] += bool(s.action == "clear_block" and s.error is None and s.view_before.blocked
                                      and not s.view.blocked)
        paths["blocked at end of step"] += bool(s.view.blocked)
        paths["loss halt"] += bool(s.view.loss_halt and not s.view_before.loss_halt)
        paths["monitor sets"] += s.action == "monitor" and any(c.method == "balance" for c in s.calls)
        paths["flatten steps"] += s.action == "flatten"
        paths["exits sent"] += s.action == "flatten" and sum(c.method == "place_order" for c in s.calls)
        paths["flatten reports"] += s.action == "flatten" and s.report is not None
        paths["unreadable restarts"] += s.state_fault is not None
        paths["steps on an unreadable state"] += bool(s.view.unreadable)
    for number, check in CHECKS.items():
        what = check(trace, settings)
        if what:
            found[number] += 1
            examples.setdefault(number, []).append((seed, what))
    if MODE in ("plain", "clean"):
        # a reload forgets what was last judged, so the two runs would make different numbers of requests, and with a
        # request taking time, reach the bell at different moments: check 13 runs where requests take none
        still = {**settings, "world": {**settings["world"], "call_seconds": 0}}
        what = check13(run(without_reloads(scenario), still, NewGuardAdapter), run(scenario, still, NewGuardAdapter),
                       still)
        if what:
            found[13] += 1
            examples.setdefault(13, []).append((seed, what))
print(json.dumps({"mode": MODE, "seeds": [first, count], "found": dict(sorted(found.items())), "paths": dict(paths),
                  "errors": dict(errors),
                  "examples": {n: [f"seed {s}: {w[:260]}" for s, w in rows[:3]]
                               for n, rows in sorted(examples.items())}}))
