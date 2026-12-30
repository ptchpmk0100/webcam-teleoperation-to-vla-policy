"""A delayed link between an operator and the simulated arm.

An added round trip of D ms is split in half: the operator's picture is D/2 old, and what the operator sends (hand, keys and
the takeover key) reaches the arm D/2 later. The arm, its physics and any policy that runs beside it are never delayed. Delays
are whole 50 ms control steps, so a round trip is a multiple of 100 ms; anything else is refused rather than rounded.

This is the ADDED delay. The webcam, the hand tracker and the screen have their own, the same at every level, and it is not
measured here. It differs from `rll.delayed_policy` (a policy's answers arrive late)."""
from __future__ import annotations

from collections import deque

from rll.delayed_policy import STEP_MS, delay_steps

ROUND_TRIPS_MS = (0, 200, 400)               # the study's levels


def one_way_steps(round_trip_ms) -> int:
    """Control steps of each half of a round trip."""
    steps = delay_steps(round_trip_ms)
    if steps % 2:
        raise ValueError(f"a round trip is split in two equal halves, so it is a multiple of {2 * STEP_MS} ms, not {round_trip_ms} ms")
    return steps // 2


class DelayLine:
    """`push(item)` once per control step returns the item pushed `steps` pushes earlier, or `before` while none has arrived."""

    def __init__(self, steps: int, before=None) -> None:
        if steps < 0 or steps != int(steps):
            raise ValueError(f"steps must be a whole number of control steps, not {steps}")
        self._waiting = deque([before] * int(steps))

    def push(self, item):
        self._waiting.append(item)
        return self._waiting.popleft()
