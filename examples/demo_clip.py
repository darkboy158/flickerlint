"""Draws a six-second clip with three planted faults, so you can see what flickerlint reports.

    python examples/demo_clip.py demo.mp4
    flickerlint check demo.mp4 --html demo.html

Shot 1, 0.0 to 3.0 s: a cabin at night. The window light flickers from 1.0 to 2.0 s.
Shot 2, 3.0 to 6.0 s: the same hills by day. The picture stops for 8 frames at 4.0 s, and it slowly
gets brighter and warmer. The cut and the fade-out at the end are intended.
"""

from __future__ import annotations

import sys
from fractions import Fraction

import av
import numpy as np

WIDTH, HEIGHT, FPS, FRAMES = 960, 540, 24, 144
CUT = 72
FLICKER = range(24, 48)
HOLD = range(97, 105)


def _mix(low, high, amount):
    return np.asarray(low, np.float32) + (np.asarray(high, np.float32) - np.asarray(low, np.float32)) * amount[..., None]


def _ridge(x, seed, height, rough):
    """A hill line: a few sine waves, the same every time."""
    rng = np.random.default_rng(seed)
    y = np.zeros_like(x)
    for k in range(1, 7):
        y += np.sin(x * k * rough + rng.uniform(0, 6.3)) / k**1.35
    return height + 0.055 * y


def draw(index: int, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    night = index < CUT
    step = index if index not in HOLD else HOLD.start - 1
    pan = 0.0016 * step
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = x / height, y / height
    if night:
        img = _mix((13, 20, 44), (62, 78, 118), np.clip(y / 0.75, 0, 1) ** 1.6)
        rng = np.random.default_rng(4)
        for sx, sy, size in zip(rng.uniform(0, 1.8, 70), rng.uniform(0, 0.42, 70), rng.uniform(0.4, 1.0, 70)):
            col, row = (sx - pan * 0.05) * height, sy * height
            here = np.s_[int(row):int(row) + 6, max(0, int(col)):int(col) + 6]
            d = (x[here] * height - col - 2) ** 2 + (y[here] * height - row - 2) ** 2
            img[here] += 190 * size * np.exp(-d / 0.9)[..., None]
        disc, glow, sun = (0.36, 0.2, 0.052), (52, 56, 66), (226, 228, 214)
        hills = [((40, 53, 88), 0.56, 1.5, 0.2), ((25, 35, 62), 0.67, 2.1, 0.45), ((13, 19, 36), 0.82, 2.7, 1.0)]
    else:
        img = _mix((112, 158, 196), (238, 214, 178), np.clip(y / 0.7, 0, 1) ** 1.3)
        disc, glow, sun = (1.28, 0.3, 0.06), (70, 58, 34), (255, 246, 220)
        hills = [((142, 160, 170), 0.56, 1.5, 0.2), ((98, 126, 116), 0.67, 2.1, 0.45), ((52, 78, 62), 0.82, 2.7, 1.0)]
    d = np.hypot(x - disc[0] + pan * 0.08, y - disc[1])
    img += np.asarray(glow, np.float32) * np.exp(-(d / 0.2) ** 2)[..., None]
    img = _mix(img, sun, np.clip((disc[2] - d) * height / 1.5, 0, 1))
    for n, (colour, base, rough, near) in enumerate(hills):
        line = _ridge(x[:1] + pan * near * 2.2, 11 + n, base, rough)  # one row is enough for all of them
        img = _mix(img, colour, np.clip((y - line) * height / 1.5, 0, 1))
    # The cabin stands on the nearest hill and moves with it.
    cx, cy = 1.24 - pan * 2.2, 0.775
    roof = np.clip(np.minimum((y - (cy - 0.13) - np.abs(x - cx) * 0.62), (cy - 0.055) - y) * height, 0, 1)
    wall = np.clip(np.minimum(0.095 - np.abs(x - cx), np.minimum(y - (cy - 0.06), cy + 0.09 - y)) * height, 0, 1)
    img = _mix(img, (20, 22, 32) if night else (110, 74, 56), wall)
    img = _mix(img, (9, 11, 18) if night else (70, 46, 40), roof)
    pane = np.clip(np.minimum(0.034 - np.abs(x - cx), 0.03 - np.abs(y - (cy + 0.005))) * height, 0, 1)
    if night:
        light = 1.0
        if index in FLICKER:
            light = 1.0 + 0.28 * np.sin(2 * np.pi * index / 4.0) + 0.1 * np.sin(2 * np.pi * index / 2.6)
        img = _mix(img, np.array((214, 158, 78), np.float32) * light, pane)
        halo = np.exp(-(np.hypot(x - cx, y - cy) / 0.13) ** 2) * (1 - pane)
        img += np.array((72, 46, 16), np.float32) * (light * halo)[..., None]
    else:
        img = _mix(img, (62, 70, 78), pane)
        img = img * (1 + np.array((0.17, 0.11, 0.02), np.float32) * (step - CUT) / (FRAMES - CUT))
        if index >= FRAMES - 12:
            img *= max(0.0, 1 - (index - (FRAMES - 12)) / 11)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def write(path: str) -> None:
    with av.open(path, "w") as box:
        stream = box.add_stream("libx264", rate=FPS, options={"crf": "14", "preset": "fast"})
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        codec.time_base = Fraction(1, FPS)
        for i in range(FRAMES):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(draw(i), format="rgb24")))
        box.mux(stream.encode(None))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"
    write(out)
    print(f"Wrote {out}")
