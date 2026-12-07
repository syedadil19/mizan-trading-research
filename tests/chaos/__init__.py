"""Fault tests: the risk guard (the rebuilt one) against a broker that fails in combinations
(docs/RISK-GUARD.md, section 3).

``sim`` is the TRUE book, ``broker`` is the failing view of it that the guard talks to, ``runner`` plays a
``scenario`` against a guard and records a ``trace``, ``patterns`` recognises the known faults of the old guard (removed
in step 4g) in a trace.
"""
