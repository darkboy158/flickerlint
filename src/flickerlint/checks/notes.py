"""Things worth knowing that are never a fault by themselves: white areas and visible steps in gradients."""

from __future__ import annotations

import numpy as np

#: Side of the squares that are judged for banding, in full-size pixels.
_SQUARE = 32
#: The next stripe must follow within this many squares.
_REACH = 4


def banded_share(luma: np.ndarray) -> float:
    """Percent of the picture where a soft gradient breaks up into flat stripes.

    ``luma`` is the brightness of one full-size frame in 0 to 255. A square counts when it is made
    of perfectly flat stripes with small steps of 2 to 6 levels in between, and when the next step
    the same way is close by. Natural pictures have noise there, a clean 8-bit gradient has steps of
    one level, and the edge of a black bar is one lone step.
    """
    y = luma.astype(np.int16)
    h, w = y.shape[0] // _SQUARE, y.shape[1] // _SQUARE
    if not h or not w:
        return 0.0
    y = y[:h * _SQUARE, :w * _SQUARE]
    hits = np.zeros((h, w), bool)
    for axis in (0, 1):
        last = y[-1:] if axis == 0 else y[:, -1:]
        d = np.diff(y, axis=axis, append=last).reshape(h, _SQUARE, w, _SQUARE)
        size = np.abs(d)
        flat = (size == 0).mean((1, 3))
        small = (size >= 2) & (size <= 6)
        other = ((size == 1) | (size > 6)).sum((1, 3))
        for way in (d > 0, d < 0):
            # One full stripe edge crosses the square in 32 pixels.
            steps = (small & way).sum((1, 3))
            edge = (flat > 0.9) & (steps >= _SQUARE) & (other < steps / 4)
            near = np.zeros_like(edge)
            for k in range(1, _REACH + 1):
                if k < edge.shape[axis]:
                    a, b = [slice(None)] * 2, [slice(None)] * 2
                    a[axis], b[axis] = slice(k, None), slice(None, -k)
                    near[tuple(a)] |= edge[tuple(b)]
                    near[tuple(b)] |= edge[tuple(a)]
            hits |= edge & (near | (steps >= 2 * _SQUARE))
    return 100 * float(hits.mean())
