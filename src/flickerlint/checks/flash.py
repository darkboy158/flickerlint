"""One flash: the whole picture jumps in brightness and comes back a moment later."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..measure import Track
from ..settings import Settings


@dataclass
class Flash:
    start: int  # first changed frame
    end: int  # last changed frame
    size: float
    darker: bool


def find_flashes(track: Track, first: int, last: int, blocked: np.ndarray, fps: float, s: Settings) -> list[Flash]:
    level = track.level(first, last + 1)
    luma = level[..., 0]
    n = len(luma)
    longest = max(2, round(0.5 * fps))  # what stays longer is a step or moving light
    out: list[Flash] = []
    t = 1
    while t < n:
        change = luma[t] - luma[t - 1]
        jump = float(change.mean())
        # Most of the picture has to jump the same way. A passing object lights only a part.
        together = float((change * np.sign(jump) > 0.3 * abs(jump)).mean())
        if blocked[first + t] or abs(jump) < s.single_flash or together < 0.6:
            t += 1
            continue
        gap = float(np.abs(change).mean())
        back = None
        for k in range(1, min(longest, n - 1 - t) + 1):
            if blocked[first + t + k]:
                break
            # Moving pictures never come back exactly, so a third of the jump may be left.
            if abs(float((luma[t + k] - luma[t - 1]).mean())) < 0.35 * abs(jump) and (
                    float(np.abs(luma[t + k] - luma[t - 1]).mean()) < 0.6 * gap):
                back = k
                break
        if back is None:
            t += 1
            continue
        peak = float(np.abs((luma[t:t + back] - luma[t - 1]).mean((1, 2))).max())
        out.append(Flash(first + t, first + t + back - 1, peak, jump < 0))
        t += back + 1
    return out
