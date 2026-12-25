"""One flash: the whole picture jumps in brightness and comes back a moment later. And odd frames: a large
part of the picture is something else for a moment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..measure import Track, in_parts
from ..settings import Settings
from .swings import turning_points

#: A tile of an odd frame differs at least this much from the frames around it, brightness and colour added.
ODD = 6.0


@dataclass
class Flash:
    start: int  # first changed frame
    end: int  # last changed frame
    size: float
    darker: bool


@dataclass
class OddFrames:
    start: int
    end: int
    size: float  # typical change of the odd part, brightness and colour added
    share: float  # share of the picture
    tiles: np.ndarray  # tiles x 2 (row, column)


def count_flashes(track: Track, a: int, b: int, darker: bool, size: float) -> int:
    """How often the picture gets darker (or brighter) between frames a and b. The way back is not counted."""
    curve = track.light(max(0, a - 1), b + 2).mean((1, 2)) * (-1 if darker else 1)
    points = turning_points(curve[:, None], 0.5 * size)[0]
    return max(1, sum(bool(curve[p] > curve[q]) for q, p in zip(points, points[1:-1])))


def find_odd_frames(track: Track, first: int, last: int, blocked: np.ndarray, fps: float) -> list[OddFrames]:
    """Up to an eighth of a second in which a large part of the picture is something else.

    The frames before and after differ only as much as motion makes them, and the odd part stands out far
    more than that.
    """
    n = last - first + 1

    def part(rows: slice) -> np.ndarray:
        level = track.level(first + rows.start, first + rows.stop + 1)
        return np.abs(np.diff(level, axis=0)).sum(-1)

    if n < 4:
        return []
    step = np.concatenate([np.zeros((1, *track.change.shape[1:]), np.float32), in_parts(n - 1, part)])
    size = step.mean((1, 2))
    around = np.lib.stride_tricks.sliding_window_view(np.pad(size, 6, mode="reflect" if n > 6 else "edge"), 13)
    busy = ((step > ODD).mean((1, 2)) >= 0.15) & (size > 1.5 * np.median(around, axis=1))
    out: list[OddFrames] = []
    t = 1
    while t < n:
        best = None
        for k in range(1, max(1, round(fps / 8)) + 1):
            if t + k >= n or blocked[first + t + k]:
                break
            if not busy[t] or blocked[first + t] or not busy[t + k]:
                continue
            both = np.minimum(step[t], step[t + k])
            # The same time apart, across the odd frames, before them and after them.
            pairs = [(x, x + k + 1) for x in (t - 1, t - 2 - k, t + k) if x >= 0 and x + k + 1 < n]
            moves = np.max([np.abs(track.level(first + y, first + y + 1) - track.level(first + x, first + x + 1))[0].sum(-1)
                            for x, y in pairs], axis=0)
            odd = both > ODD
            back = odd & (both > 2 * moves)
            if back.mean() >= 0.15 and back.sum() >= 0.75 * odd.sum() and np.median(both[odd] / (moves[odd] + 0.1)) > 3:
                best = OddFrames(first + t, first + t + k - 1, float(np.median(both[back])), float(back.mean()),
                                 np.argwhere(back))
                break
        if best:
            out.append(best)
        t += best.end - best.start + 2 if best else 1
    return out


def find_flashes(track: Track, first: int, last: int, blocked: np.ndarray, fps: float, s: Settings) -> list[Flash]:
    luma = track.light(first, last + 1)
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
