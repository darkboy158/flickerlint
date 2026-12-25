"""Finding the ups and downs in a brightness curve, for many curves at once."""

from __future__ import annotations

import numpy as np


def turning_points(curves: np.ndarray, size) -> list[list[int]]:
    """Frames where each curve turns, ignoring wiggles smaller than ``size``.

    ``curves`` is frames x curves. The first and last point of the outer swings are included, so
    n points mean n - 1 swings, each at least ``size`` tall and opposite to the one before it.
    """
    n, k = curves.shape
    size = np.broadcast_to(np.asarray(size, np.float32), (k,))
    way = np.zeros(k, np.int8)
    low = curves[0].copy()
    high = curves[0].copy()
    low_at = np.zeros(k, np.int64)
    high_at = np.zeros(k, np.int64)
    found: list[list[int]] = [[] for _ in range(k)]
    for t in range(1, n):
        v = curves[t]
        # While a curve climbs, only a new high counts, and a drop of `size` from it is a turn.
        up = v > high
        high = np.where(up, v, high)
        high_at = np.where(up, t, high_at)
        down = v < low
        low = np.where(down, v, low)
        low_at = np.where(down, t, low_at)
        turn_down = (way >= 0) & (high - v >= size)
        turn_up = (way <= 0) & (v - low >= size) & ~turn_down
        for i in np.nonzero(turn_down)[0]:
            found[i].append(int(high_at[i]))
        for i in np.nonzero(turn_up)[0]:
            found[i].append(int(low_at[i]))
        turned = turn_down | turn_up
        if turned.any():
            way = np.where(turn_down, -1, np.where(turn_up, 1, way)).astype(np.int8)
            low = np.where(turned, v, low)
            high = np.where(turned, v, high)
            low_at = np.where(turned, t, low_at)
            high_at = np.where(turned, t, high_at)
        # Inside a climb the low side follows along, so it can start the next swing.
        low = np.where(way == 1, high, low)
        low_at = np.where(way == 1, high_at, low_at)
        keep = way == -1
        high = np.where(keep, low, high)
        high_at = np.where(keep, low_at, high_at)
    for i in range(k):
        if way[i] == 1:
            found[i].append(int(high_at[i]))
        elif way[i] == -1:
            found[i].append(int(low_at[i]))
    return found


def fast_runs(points: list[int], longest: int, least: int) -> list[tuple[int, int]]:
    """Stretches of at least ``least`` swings in a row that each take at most ``longest`` frames.

    Given as first and last position in ``points``.
    """
    runs, start = [], 0
    for i in range(1, len(points) + 1):
        if i == len(points) or points[i] - points[i - 1] > longest:
            if i - 1 - start >= least:
                runs.append((start, i - 1))
            start = i
    return runs
