"""Random scenarios from the settings in ``registered.json``: the same settings and seed give the same scenario."""
import json
import random
from pathlib import Path

from chaos.scenario import Fault, Step

SETTINGS_PATH = Path(__file__).with_name("registered.json")

# The broker calls each guard action can make: a fault is only drawn where it could take effect. The first guard reads
# the account in one call and the new one as positions then balance; a settings file draws only the faults it weighs.
_ACCOUNT = ("account_state", "positions", "balance")
_ORDER = (*_ACCOUNT, "open_orders", "order_status", "place_order")
_PULL = ("open_orders", "cancel_order")
CALLS = {
    "buy": _ORDER, "sell": _ORDER, "cancel": ("cancel_order",), "flatten": (*_ORDER, "cancel_order"),
    "kill": _PULL, "halt": _PULL, "monitor": (*_PULL, *_ACCOUNT), "start_day": _ACCOUNT,
    "reconcile": ("open_orders", "order_status"), "restart": ("open_orders", "order_status"),
}


# The new guard's calls, drawn when a settings file sets ``generator.new_guard_calls``: it reads positions and the
# balance apart, release, kill and monitor read statuses, and any action can have a save refused.
_READS = ("positions", "balance", "open_orders", "order_status")
_SENDS = (*_READS, "place_order", "save")
NEW_GUARD_CALLS = {
    "buy": _SENDS, "sell": _SENDS, "flatten": (*_SENDS, "cancel_order"), "cancel": ("cancel_order", "save"),
    "kill": (*_PULL, "order_status", "save"), "halt": (*_PULL, "save"), "reset_halt": ("save",),
    "monitor": (*_PULL, *_READS[:2], "order_status", "save"), "start_day": (*_READS[:3], "save"),
    "reconcile": ("open_orders", "order_status", "save"), "restart": ("open_orders", "order_status", "save"),
    "release": ("open_orders", "order_status", "save"), "clear_block": ("open_orders", "save"),
    "end_session": ("save",),
}


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def development_seeds(settings: dict) -> range:
    """Seeds for working on the harness. Never part of the registered search."""
    return range(settings["development_seeds"])


def generate(settings: dict, seed: int) -> list[Step]:
    rng = random.Random(seed)
    cfg = settings["generator"]
    symbols = list(settings["prices"])
    actions, weights = zip(*cfg["action_weights"].items(), strict=True)
    faults, fault_weights = zip(*cfg["fault_weights"].items(), strict=True)
    calls = NEW_GUARD_CALLS if cfg.get("new_guard_calls") else CALLS
    scenario, earlier = [], []
    for k in range(cfg["steps"]):
        action = rng.choices(actions, weights)[0]
        args = _arguments(rng, action, k, symbols, cfg)
        if cfg.get("repeat_order_probability") and action in ("buy", "sell"):
            # the new guard's rule 3: the caller asks again with an id it has used, the same request or, now and then,
            # another one under it. Drawn only when a settings file asks, so no other run's draws move.
            if earlier and rng.random() < cfg["repeat_order_probability"]:
                args = dict(rng.choice(earlier))
                if rng.random() < 0.3:
                    args["qty"] = args["qty"] % cfg["max_quantity"] + 1
            earlier.append(args)
        chosen = []
        possible = [(name, weight) for name, weight in zip(faults, fault_weights, strict=True)
                    if name.split(".")[0] in calls.get(action, ())]
        if possible and rng.random() < cfg["fault_probability"]:
            count = 2 if rng.random() < cfg["second_fault_probability"] else 1
            names, name_weights = zip(*possible, strict=True)
            for name in rng.choices(names, name_weights, k=count):
                method, kind = name.split(".")
                chosen.append(Fault(method, kind, nth=rng.choice(cfg["fault_nth"]),
                                    delay=rng.choice(cfg["fault_delay"])))
        disk_fail = rng.random() < cfg["disk_fail_probability"]
        no_price = rng.choice(symbols) if rng.random() < cfg["no_price_probability"] else None
        scenario.append(Step(action, args, tuple(chosen), disk_fail, no_price))
    return scenario


def _arguments(rng: random.Random, action: str, k: int, symbols: list, cfg: dict) -> dict:
    symbol = rng.choice(symbols)
    if action in ("buy", "sell", "hand_buy", "hand_sell"):
        args = {"symbol": symbol, "type": rng.choice(cfg["order_types"][action]),
                "qty": rng.randint(1, cfg["max_quantity"]), "cid": f"g{k}" if action in ("buy", "sell") else f"{k}"}
        if action.startswith("hand"):
            args["gtc"] = rng.random() < cfg["gtc_probability"]
        return args
    if action in ("cancel", "hand_cancel"):
        return {"pick": rng.randrange(100)}
    if action == "flatten":
        return {"symbol": symbol if rng.random() < 0.5 else None}
    if action == "release":
        args = {"pick": rng.randrange(100), "sent": rng.random() < 0.5}
        if cfg.get("new_guard_calls"):          # the operator's say-so for a status read that failed (rule 2)
            args["override"] = rng.random() < 0.5
        return args
    if action == "start_day":
        return {"force": rng.random() < 0.5}
    if action == "restart":
        args = {"reconcile": rng.random() < cfg["reconcile_on_restart_probability"]}
        if cfg.get("unreadable_restarts") and rng.random() < cfg["unreadable_restarts"]:
            args["state"] = rng.choice(("garbage", "garbage", "moved", "repaired"))
        return args
    if action == "tick":
        return {"moves": {s: rng.choice(cfg["price_percent"]) for s in symbols},
                "volume": rng.choice(cfg["bar_volume"])}
    if action == "wait":
        return {"seconds": rng.choice(cfg["wait_seconds"])}
    if action == "to_bell":
        return {"before": rng.choice(cfg["seconds_before_bell"])}
    if action == "next_day":
        return {"forget": rng.random() < cfg["forget_probability"]}
    return {}
