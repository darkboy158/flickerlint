"""Slow change of brightness, colour or contrast from the start of a shot to its end."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..measure import Track, in_parts
from ..settings import Settings
from .shot import ShotView


@dataclass
class Drift:
    what: str  # brightness, colour, contrast
    amount: float  # signed for brightness and contrast
    toward: str  # plain word for the direction
    limit: float
    fail: bool = False  # past the limit that the user set


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    p = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")


def _trend(x: np.ndarray, fps: float) -> float:
    """Change from start to end, or 0 when the curve does not go steadily one way."""
    k = max(3, round(fps / 4))
    x = _smooth(np.asarray(x, np.float64), k)
    net = x[-1] - x[0]
    reach = x.max() - x.min()
    if reach < 1e-6 or abs(net) < 0.75 * reach:
        return 0.0
    fit = np.corrcoef(np.arange(len(x)), x)[0, 1]
    return float(net) if fit * fit > 0.75 else 0.0


def _agree(a: float, b: float) -> float:
    """The smaller of two measurements if they point the same way, else nothing."""
    return 0.0 if a * b <= 0 else float(np.sign(a) * min(abs(a), abs(b)))


def find_drift(track: Track, v: ShotView, fps: float, s: Settings, steps: list[int]) -> tuple[list[Drift], bool]:
    """Drifts, and whether the shot could be measured.

    ``steps`` are frames where the picture jumps. Those jumps are reported by themselves and taken
    out here, or one jump would count as a slow change too.
    """
    n = v.last - v.first
    if v.lost.mean() > 0.1:
        return [], False
    first = v.first
    # Average brightness and colour of each frame, and how far its tones spread.
    plain = in_parts(n + 1, lambda r: track.level(first + r.start, first + r.stop).mean((1, 2)))
    spread = in_parts(n + 1, lambda r: track.light(first + r.start, first + r.stop).std((1, 2))) + 0.5
    slow = np.ones(n, np.float32)
    for at in steps:
        slow[at - first - 1] = 0
        before, after = track.level(at - 1, at + 1)
        plain[at - first:] -= np.median(after - before, axis=(0, 1))
    # Two independent readings have to agree. The plain average moves when the camera shows
    # something else. The sum of matched steps ignores that, but adds up tiny errors.
    amount = _agree(_trend(plain[:, 0], fps), _trend(np.concatenate([[0], np.cumsum(v.middle * slow)]), fps))
    out = []

    def note(what: str, size: float, usual: float, toward: str) -> None:
        # A limit set by the user decides what fails. What is worth a look stays the same.
        top = s.max_drift
        if top is not None and abs(size) > top:
            out.append(Drift(what, size, toward, top, fail=True))
        elif abs(size) > usual:
            out.append(Drift(what, size, toward, usual))

    note("brightness", amount, s.drift_brightness, "brighter" if amount > 0 else "darker")

    pair = [_agree(_trend(plain[:, c + 1], fps),
                   _trend(np.concatenate([[0], np.cumsum(v.colour[:, c] * slow)]), fps)) for c in range(2)]
    amount = float(np.hypot(*pair))
    note("colour", amount, s.drift_colour, _colour_name(*pair))

    grown = 100 * (np.exp(_agree(_trend(np.log(spread), fps),
                                 _trend(np.concatenate([[0], np.cumsum(v.contrast * slow)]), fps))) - 1)
    if abs(grown) > s.drift_contrast:
        # Brighter footage has more contrast by itself. Report contrast only when it stands alone.
        if not any(d.what == "brightness" for d in out):
            # Below its own limit, contrast changes with what is in the picture, so that one always holds.
            note("contrast", float(grown), s.drift_contrast, "stronger" if grown > 0 else "weaker")
    return out, True


def _colour_name(cb: float, cr: float) -> str:
    """A plain word for a direction in the plane of the two colour differences."""
    angle = np.degrees(np.arctan2(cr, cb)) % 360
    names = ((22, "blue"), (67, "magenta"), (112, "red"), (157, "orange"), (202, "yellow"),
             (247, "green"), (292, "green"), (337, "cyan"), (361, "blue"))
    return next(name for top, name in names if angle < top)
