"""Cut a scenario that shows something down to the steps, faults and flags it needs."""
from collections.abc import Callable
from dataclasses import replace


def shrink(scenario: list, shows: Callable[[list], bool]) -> list:
    """``shows(scenario)`` must be True on entry and stays True. Removes runs of steps (halving the run length),
    then single faults, failed writes and missing prices, until nothing more can go."""
    steps = list(scenario)
    if not shows(steps):
        raise ValueError("the scenario does not show what is to be kept")
    while True:
        before = list(steps)
        size = max(1, len(steps) // 2)
        while size:
            start = 0
            while start < len(steps):
                candidate = steps[:start] + steps[start + size:]
                if candidate and shows(candidate):
                    steps = candidate
                else:
                    start += size
            size //= 2
        for i in range(len(steps)):
            for fault in list(steps[i].faults):
                slimmer = replace(steps[i], faults=tuple(f for f in steps[i].faults if f is not fault))
                candidate = [*steps[:i], slimmer, *steps[i + 1:]]
                if shows(candidate):
                    steps = candidate
            for change in ({"disk_fail": False}, {"no_price": None}):
                plain = replace(steps[i], **change)
                if plain != steps[i] and shows([*steps[:i], plain, *steps[i + 1:]]):
                    steps[i] = plain
        if steps == before:
            return steps
