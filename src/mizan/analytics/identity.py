"""What makes one experiment different from another: the strategy id and version the caller states, plus a
description derived from the objects themselves, so that forgetting to change the version is still noticed.

Described: every candidate strategy and the simulator (the source of each class in the inheritance chain, class
attributes, instance state, and whatever their functions capture in closures), the simulator's stated cost
settings, the objective, every risk limit and the calendar, the walk-forward settings, the grid and the data.

Anything that cannot be described reliably (code with no readable source, an opaque object such as a lock or an
iterator) leaves the experiment UNIDENTIFIED, with the reason, and the ledger refuses it. Nothing falls back to
``repr()`` of an unknown object.

NOT covered: module-level variables a strategy reads, code in other modules that it calls, values captured only
by special (double-underscore) methods, and choices made outside the code. The ledger therefore also tells
experiments apart by their RESULTS: a change missed here is still counted if it changes an outcome.
"""
from __future__ import annotations

import collections
import enum
import functools
import hashlib
import inspect
import itertools
import json
import logging
import random
import sys
from collections.abc import Mapping
from dataclasses import fields
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import PurePath
from types import CodeType
from zoneinfo import ZoneInfo

from mizan.risk.config import RiskConfig

MAX_DEPTH = 60


class Unidentifiable(ValueError):
    """Something in the experiment cannot be described reliably; the message says what."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dumps(value) -> str:
    return json.dumps(value, sort_keys=True)


def _name(obj) -> str:
    return f"{getattr(obj, '__module__', None)}.{getattr(obj, '__qualname__', type(obj).__qualname__)}"


def _is_stdlib(module: str | None) -> bool:
    root = (module or "").split(".")[0]
    return root == "builtins" or root in sys.stdlib_module_names


@functools.lru_cache(maxsize=1024)
def _source(obj) -> str:
    try:
        return _sha(inspect.getsource(obj))
    except (OSError, TypeError):
        raise Unidentifiable(f"no readable source for {_name(obj)}") from None


def _code_digest(code: CodeType) -> str:
    """The compiled code itself: tells apart functions that share a source line."""
    constants = [_code_digest(c) if isinstance(c, CodeType)
                 else repr(sorted(map(repr, c))) if isinstance(c, frozenset) else repr(c) for c in code.co_consts]
    return _sha(repr((code.co_code.hex(), constants, code.co_names, code.co_varnames, code.co_freevars)))


def describe_value(value, _path: frozenset = frozenset(), _depth: int = 0):
    """A JSON-able description that is equal for equal behaviour-relevant content, across runs.
    Raises ``Unidentifiable`` rather than guessing."""
    if value is None or type(value) in (bool, int, str):
        return value
    if _depth > MAX_DEPTH:
        raise Unidentifiable("nested too deeply to describe")
    kind = type(value)
    if kind in (float, complex, Decimal, date, datetime, time, timedelta, timezone, ZoneInfo, itertools.count):
        return {kind.__name__: repr(value)}
    if kind in (bytes, bytearray):
        return {kind.__name__: hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, PurePath):
        return {"path": str(value)}
    if isinstance(value, logging.Logger):
        return {"logger": value.name}
    if inspect.ismodule(value):
        return {"module": value.__name__, "source": None if _is_stdlib(value.__name__) else _source(value)}
    if id(value) in _path:
        return {"cycle": kind.__qualname__}
    path = _path | {id(value)}

    def sub(v):
        return describe_value(v, path, _depth + 1)

    if isinstance(value, enum.Enum):
        return {"enum": sub(kind), "name": value.name, "value": sub(value.value)}
    if isinstance(value, (Mapping, list, tuple, set, frozenset, collections.deque)):
        if isinstance(value, Mapping):
            items = sorted(([sub(k), sub(v)] for k, v in value.items()), key=_dumps)
        elif isinstance(value, (set, frozenset)):
            items = sorted((sub(v) for v in value), key=_dumps)
        else:
            items = [sub(v) for v in value]
        out = {"container": sub(kind), "items": items}
        if isinstance(value, collections.deque):
            out["maxlen"] = value.maxlen
        if isinstance(value, collections.defaultdict):
            out["default"] = sub(value.default_factory)
        if not _is_stdlib(kind.__module__) and hasattr(value, "__dict__"):    # a subclass with its own state
            out["state"] = sub(vars(value))
        return out
    if kind is random.Random:
        return {"random": _sha(repr(value.getstate()))}
    if isinstance(value, functools.partial):
        return {"partial": sub(value.func), "args": sub(value.args), "keywords": sub(value.keywords)}
    if inspect.ismethod(value):
        return {"method": sub(value.__func__), "self": sub(value.__self__)}
    if inspect.isfunction(value):
        return _function(value, sub)
    if inspect.isclass(value):
        return _class(value, sub)
    if inspect.isbuiltin(value) or inspect.ismethoddescriptor(value) or inspect.ismethodwrapper(value):
        owner = getattr(value, "__self__", None)
        return {"builtin": _name(value), "self": None if owner is None or inspect.ismodule(owner) else sub(owner)}
    return _object(value, sub)


def _function(function, sub) -> dict:
    captured = []
    for cell in function.__closure__ or ():
        try:
            content = cell.cell_contents
        except ValueError:                                   # not yet assigned
            captured.append("empty cell")
            continue
        captured.append(sub(content))
    return {"function": function.__qualname__,
            "source": None if _is_stdlib(function.__module__) else _source(function),
            "code": _code_digest(function.__code__), "closure": captured,
            "defaults": sub(function.__defaults__), "kwdefaults": sub(function.__kwdefaults__)}


def _class(cls: type, sub) -> dict:
    if _is_stdlib(cls.__module__):
        return {"stdlib class": _name(cls)}
    chain = []
    for c in cls.__mro__:
        if _is_stdlib(c.__module__):
            continue
        module = inspect.getmodule(c)
        source = _source(module if module is not None else c)
        attributes = {}
        for name, attr in list(vars(c).items()):
            if (name.startswith("__") and name.endswith("__")) or name.startswith("_abc_") \
                    or name in ("_is_protocol", "_is_runtime_protocol") \
                    or inspect.ismemberdescriptor(attr) or inspect.isgetsetdescriptor(attr):
                continue
            if isinstance(attr, (staticmethod, classmethod)):
                attributes[name] = sub(attr.__func__)
            elif isinstance(attr, property):
                attributes[name] = {"property": [sub(f) for f in (attr.fget, attr.fset, attr.fdel)]}
            elif isinstance(attr, functools.cached_property):
                attributes[name] = {"cached property": sub(attr.func)}
            else:
                attributes[name] = sub(attr)
        chain.append({"class": c.__qualname__, "source": source, "attributes": attributes})
    return {"class": cls.__qualname__, "mro": chain}


def _object(value, sub) -> dict:
    cls = type(value)
    if _is_stdlib(cls.__module__):
        raise Unidentifiable(f"cannot describe a {_name(cls)} object")
    state = dict(vars(value)) if hasattr(value, "__dict__") else {}
    slotted = False
    for c in cls.__mro__:
        slots = c.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name in ("__dict__", "__weakref__"):
                continue
            slotted = True
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{c.__name__.lstrip('_')}{name}"
            if hasattr(value, name):
                state[name] = getattr(value, name)
    if not hasattr(value, "__dict__") and not slotted:
        raise Unidentifiable(f"cannot describe a {_name(cls)} object")
    return {"object": sub(cls), "state": {k: sub(v) for k, v in sorted(state.items())}}


def describe_strategy(instance) -> dict:
    return describe_value(instance)


def describe_simulator(sim) -> dict:
    """Its stated cost settings AND the object itself, so a subclass with different fills is a different one."""
    return {"settings": describe_value(sim.describe()), "object": describe_value(sim)}


def describe_objective(objective) -> dict | None:
    """None if the objective cannot be identified reliably (use a named module-level function)."""
    if not inspect.isfunction(objective) or objective.__name__ == "<lambda>":
        return None
    try:
        return describe_value(objective)
    except Unidentifiable:
        return None


def describe_risk(risk: RiskConfig) -> dict[str, str]:
    out = {}
    for f in fields(risk):
        value = getattr(risk, f.name)
        if f.name == "calendar":
            value = _sha(repr((sorted(value.years), sorted(value.holidays), sorted(value.early_closes.items()))))
        elif f.name == "universe":
            value = ",".join(sorted(value))
        out[f.name] = str(value)
    return out


def experiment_id(parts: Mapping) -> str:
    """``parts`` must already be descriptions (JSON-able)."""
    return _sha(_dumps(parts))
