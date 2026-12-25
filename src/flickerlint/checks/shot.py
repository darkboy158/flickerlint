"""One shot, prepared for the checks: its steps, and the exposure change that all of the frame shares."""

from __future__ import annotations

import numpy as np

from ..cuts import Edits
from ..measure import Track


def fit_exposure(change: np.ndarray, level: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step, the change that the whole frame shares: ``offset + gain * level``.

    Tiles that do something else (a passing object, local flicker) lose their weight.
    """
    base = weight.astype(np.float32) + 1e-4
    w = base
    offset = gain = np.zeros(len(change), np.float32)
    for _ in range(5):
        total = w.sum(1)
        mx, my = (w * level).sum(1) / total, (w * change).sum(1) / total
        dx, dy = level - mx[:, None], change - my[:, None]
        # The constant keeps the gain near zero when all tiles are about equally bright.
        gain = (w * dx * dy).sum(1) / ((w * dx * dx).sum(1) + 20 * total)
        offset = my - gain * mx
        left = np.abs(change - offset[:, None] - gain[:, None] * level)
        typical = 1.5 * np.median(left, axis=1)[:, None] + 0.05
        w = base / (1 + (left / (2 * typical)) ** 2) ** 2
    return offset, gain


def curve_of(steps: np.ndarray) -> np.ndarray:
    """Adds up steps to a brightness curve that starts at zero."""
    return np.concatenate([np.zeros((1, steps.shape[1]), np.float32), np.cumsum(steps, axis=0)]).astype(np.float32)


class ShotView:
    """The steps of one shot, flattened to steps x tiles, with untrusted values taken out."""

    def __init__(self, track: Track, edits: Edits, first: int, last: int):
        self.first, self.last = first, last
        a, b = first + 1, last + 1
        n = b - a
        self.h, self.w = track.change.shape[1:]
        self.change = track.change[a:b].astype(np.float32).reshape(n, -1)
        self.level = track.level(a, b)[..., 0].reshape(n, -1)
        self.uneven = track.uneven[a:b].astype(np.float32).reshape(n, -1)
        self.rough = rough = track.rough[a:b].astype(np.float32).reshape(n, -1)
        self.skip = (track.elsewhere[a:b] | track.entered[a:b]).reshape(n, -1)
        # Where most of the detail found no match, the picture moved too fast or changed too much.
        self.blocked = edits.blocked[a:b]
        self.lost = (edits.lost[a:b] > 0.6) | self.blocked
        self.offset, self.gain = fit_exposure(self.change, self.level, ~self.skip)
        self.shared = self.offset[:, None] + self.gain[:, None] * self.level
        good = ~self.lost
        # Exposure changes are strongest in bright parts, so they are read off at a bright tone.
        tone = np.percentile(self.level, 80)
        self.bright = (self.offset + self.gain * tone) * good
        self.middle = (self.offset + self.gain * np.median(self.level)) * good
        self.contrast = np.log1p(self.gain.clip(-0.5, 1)) * good

        # The same for the two colour differences, per block.
        self.tint = track.tint[a:b].astype(np.float32).reshape(n, -1, 2)
        block = self.level.reshape(n, self.h // 2, 2, self.w // 2, 2).mean((2, 4)).reshape(n, -1)
        trust = ~self.skip.reshape(n, self.h // 2, 2, self.w // 2, 2).any((2, 4)).reshape(n, -1)
        self.colour = np.zeros((n, 2), np.float32)
        self.shared_tint = np.zeros_like(self.tint)
        for c in range(2):
            offset, gain = fit_exposure(self.tint[..., c], block, trust)
            self.shared_tint[..., c] = offset[:, None] + gain[:, None] * block
            self.colour[:, c] = (offset + gain * tone) * good
        # Expected jitter of a tile's average from grain. Fine grain averages out over 64 pixels,
        # coarse grain shows as cells that differ. A low percentile keeps flicker out of it.
        self.noise = np.maximum(np.percentile(rough, 30, axis=0) / 8, 0.6 * np.percentile(self.uneven, 30, axis=0))
