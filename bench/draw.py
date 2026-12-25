"""Drawing code shared by both benchmark sets. Numpy only: no footage, no downloads.

Nothing here says which clips a set contains. Every size, speed, strength, position and
seed is chosen in the set files.

Pictures are float32 RGB arrays on a 0 to 255 scale until the last step, `render`, which
rounds them to 8 bits. Strengths are given in percent of full brightness unless a unit
says otherwise.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

#: Rows handled at a time.
STRIP = 24

WEAK, MEDIUM, STRONG = "weak", "medium", "strong"


# --------------------------------------------------------------------------------------
# What a set is made of
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fault:
    """A planted fault: what it is, where it is, and how strong it was made."""

    #: Finding kinds that count as the right answer.
    kinds: tuple[str, ...]
    #: First and last affected frame, both included.
    start: int
    end: int
    level: str
    amount: float
    unit: str
    #: x, y, width, height as fractions of the frame. None means the whole frame.
    region: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class Case:
    """One test clip. `make(clean)` draws it; clean=True leaves out the planted part.

    For a harmless clip, clean=True leaves out grain and light effects, so the two can
    be compared. mode "frames" and "loop" give one array, "join" gives a pair.
    """

    name: str
    group: str
    fps: float
    make: Callable[[bool], Any]
    faults: tuple[Fault, ...] = ()
    mode: str = "frames"
    #: x264 quality number when the clip goes through compressed video, else None.
    crf: int | None = None
    #: Rough drawing cost, used only to start long clips first.
    cost: float = 1.0

    @property
    def harmless(self) -> bool:
        return not self.faults


def luma(picture: np.ndarray) -> np.ndarray:
    return np.asarray(picture, np.float32) @ LUMA


# --------------------------------------------------------------------------------------
# Textures and shapes
# --------------------------------------------------------------------------------------


def cloud(
    r: np.random.Generator,
    h: int,
    w: int,
    slope: float = 1.2,
    small: float = 0.8,
    large: float | None = None,
) -> np.ndarray:
    """Random texture that tiles, with zero mean and a spread of 1.

    slope: 0 is plain noise, 2 is soft and cloudy. small and large: the finest and the
    largest detail kept, in pixels.
    """
    spectrum = np.fft.rfft2(r.standard_normal((h, w)))
    k2 = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2
    k2[0, 0] = 1.0
    shape = k2 ** (-slope / 2) * np.exp(-2 * (math.pi * small) ** 2 * k2)
    if large is not None:
        shape *= 1 - np.exp(-2 * (math.pi * large) ** 2 * k2)
    shape[0, 0] = 0.0
    out = np.fft.irfft2(spectrum * shape, s=(h, w))
    return (out / out.std()).astype(np.float32)


def ridge(r: np.random.Generator, w: int, height: float, rough: float = 1.6, small: float = 4) -> np.ndarray:
    """A skyline: one height per column, tiling sideways."""
    k = np.fft.rfftfreq(w)
    k[0] = 1.0
    spectrum = np.fft.rfft(r.standard_normal(w)) * k**-rough * np.exp(-2 * (math.pi * small * k) ** 2)
    spectrum[0] = 0
    line = np.fft.irfft(spectrum, n=w)
    return (line / np.abs(line).max() * height).astype(np.float32)


def gradient(h: int, w: int, *stops: tuple[float, tuple[float, float, float]]) -> np.ndarray:
    """Top-to-bottom colour blend. Each stop is (position from 0 to 1, colour)."""
    at = np.linspace(0, 1, h)
    columns = [np.interp(at, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)]
    return np.repeat(np.stack(columns, -1)[:, None], w, axis=1).astype(np.float32)


def grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.mgrid[0:h, 0:w].astype(np.float32))  # type: ignore[return-value]


def ellipse(
    yy: np.ndarray, xx: np.ndarray, cy: float, cx: float, ry: float, rx: float, soft: float = 1.0
) -> np.ndarray:
    """Coverage from 0 to 1. soft is the width of the edge in pixels."""
    d = (np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) - 1) * min(rx, ry)
    return np.clip(0.5 - d / soft, 0, 1)


def box(
    yy: np.ndarray, xx: np.ndarray, cy: float, cx: float, ry: float, rx: float, corner: float = 0.0, soft: float = 1.0
) -> np.ndarray:
    dx = np.abs(xx - cx) - (rx - corner)
    dy = np.abs(yy - cy) - (ry - corner)
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - corner
    return np.clip(0.5 - d / soft, 0, 1)


def blank(h: int, w: int) -> np.ndarray:
    """A transparent picture. Colour is stored already multiplied by coverage."""
    return np.zeros((h, w, 4), np.float32)


def paint(tex: np.ndarray, cover: np.ndarray, colour: Any) -> np.ndarray:
    """Lay a colour, or a picture, over a texture. Works on RGB and transparent ones."""
    a = np.clip(cover, 0, 1)[..., None].astype(np.float32)
    tex[..., :3] = tex[..., :3] * (1 - a) + np.asarray(colour, np.float32) * a
    if tex.shape[-1] == 4:
        tex[..., 3:] = tex[..., 3:] * (1 - a) + a
    return tex


def mark(
    tex: np.ndarray,
    shape: str,
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    colour: Any,
    corner: float = 0.0,
    soft: float = 1.0,
    strength: float = 1.0,
) -> np.ndarray:
    """Paint one ellipse or box, touching only the part of the texture it covers.

    colour may be a picture of the same size as the texture.
    """
    h, w = tex.shape[:2]
    y0, y1 = max(0, math.floor(cy - ry - soft)), min(h, math.ceil(cy + ry + soft) + 1)
    x0, x1 = max(0, math.floor(cx - rx - soft)), min(w, math.ceil(cx + rx + soft) + 1)
    if y0 >= y1 or x0 >= x1:
        return tex
    yy, xx = np.arange(y0, y1, dtype=np.float32)[:, None], np.arange(x0, x1, dtype=np.float32)[None]
    if shape == "ellipse":
        cover = ellipse(yy, xx, cy, cx, ry, rx, soft)
    else:
        cover = box(yy, xx, cy, cx, ry, rx, corner, soft)
    colour = np.asarray(colour, np.float32)
    paint(tex[y0:y1, x0:x1], cover * strength, colour[y0:y1, x0:x1] if colour.ndim == 3 else colour)
    return tex


def textured(colour: Sequence[float], pattern: np.ndarray, amount: float) -> np.ndarray:
    """A colour with a pattern in it. amount is the spread in percent of the colour."""
    return np.asarray(colour, np.float32) * np.clip(1 + amount / 100 * pattern, 0.05, 2.5)[..., None]


# --------------------------------------------------------------------------------------
# Camera and scene
# --------------------------------------------------------------------------------------


def _near(at: np.ndarray, size: int, wrap: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = np.floor(at)
    part = (at - low).astype(np.float32)
    i = low.astype(np.int64)
    if wrap:
        return i % size, (i + 1) % size, part
    return np.clip(i, 0, size - 1), np.clip(i + 1, 0, size - 1), part


def _mix(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
    """a + (b - a) * k, written into a. Both must be fresh copies."""
    b -= a
    b *= k
    a += b
    return a


def view(
    tex: np.ndarray, h: int, w: int, x: float, y: float, zoom: float = 1.0, angle: float = 0.0, wrap: bool = True
) -> np.ndarray:
    """An h by w window on a texture, centred on (x, y), read between pixels.

    Sideways the texture repeats if wrap is on. Up and down its edge is held.
    """
    th, tw = tex.shape[:2]
    if zoom == 1.0 and angle == 0.0:
        # Nothing but a shift: plain slices are many times faster than index lists.
        left, top = x - (w - 1) / 2, y - (h - 1) / 2
        x0, y0 = math.floor(left), math.floor(top)
        fx, fy = np.float32(left - x0), np.float32(top - y0)
        if wrap:
            x0 %= tw
        fits = x0 >= 0 and x0 + w < tw
        if (fits or (wrap and w < tw)) and y0 >= 0 and y0 + h < th:
            a = tex[y0 : y0 + h + 1, x0 : x0 + w + 1]
            if not fits:
                a = np.concatenate([a, tex[y0 : y0 + h + 1, : x0 + w + 1 - tw]], axis=1)
            if fy > 1e-4:
                a = a[:-1] + (a[1:] - a[:-1]) * fy
            else:
                a = a[:-1]
            return a[:, :-1] + (a[:, 1:] - a[:, :-1]) * fx if fx > 1e-4 else a[:, :-1].copy()
    dx = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / zoom
    dy = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / zoom
    if abs(angle) < 1e-7:
        x0, x1, fx = _near(x + dx, tw, wrap)
        y0, y1, fy = _near(y + dy, th, False)
        if x0[0] <= x1[-1] and x0[-1] - x0[0] < tw and np.all(np.diff(x0) >= 0) and x1[-1] >= x0[-1]:
            first, last = int(x0[0]), int(x1.max()) + 1
            tex, x0, x1 = tex[:, first:last], x0 - first, x1 - first
        top = _mix(tex.take(y0, axis=0), tex.take(y1, axis=0), fy[:, None, None])
        return _mix(top.take(x0, axis=1), top.take(x1, axis=1), fx[None, :, None])
    c, s = math.cos(angle), math.sin(angle)
    x0, x1, fx = _near(x + c * dx[None] - s * dy[:, None], tw, wrap)
    y0, y1, fy = _near(y + s * dx[None] + c * dy[:, None], th, False)
    flat = tex.reshape(-1, tex.shape[-1])
    fx, fy = fx[..., None], fy[..., None]
    y0, y1 = y0 * tw, y1 * tw
    top = _mix(flat.take(y0 + x0, axis=0), flat.take(y0 + x1, axis=0), fx)
    low = _mix(flat.take(y1 + x0, axis=0), flat.take(y1 + x1, axis=0), fx)
    return _mix(top, low, fy)


@dataclass(frozen=True)
class Shot:
    """Where the camera is at one moment, in pixels of the nearest layer."""

    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0
    angle: float = 0.0


@dataclass(frozen=True)
class Camera:
    """A camera path. Speeds are per second. sway is a hand-held shake in pixels."""

    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0
    vx: float = 0.0
    vy: float = 0.0
    vzoom: float = 0.0
    sway: float = 0.0
    roll: float = 0.0
    seed: int = 0
    #: Swing back and forth with this period in seconds, for clips that must loop.
    period: float | None = None
    #: Optional extra path: time in seconds to (x, y) in pixels.
    path: Callable[[float], tuple[float, float]] | None = None

    def at(self, t: float) -> Shot:
        run = t if self.period is None else self.period / (2 * math.pi) * math.sin(2 * math.pi * t / self.period)
        x, y = self.x + self.vx * run, self.y + self.vy * run
        angle = 0.0
        if self.sway or self.roll:
            r = np.random.default_rng((self.seed, 77))
            rates = np.array([0.6, 1.1, 1.9, 3.3, 5.7]) * r.uniform(0.85, 1.15, 5)
            sizes = np.array([1.0, 0.7, 0.45, 0.22, 0.10])
            turn = r.uniform(0, 2 * math.pi, (3, 5))
            wave = (np.sin(2 * math.pi * rates * t + turn) * sizes).sum(1)
            x, y, angle = x + self.sway * wave[0], y + self.sway * 0.8 * wave[1], self.roll * wave[2]
        if self.path is not None:
            px, py = self.path(t)
            x, y = x + px, y + py
        return Shot(x, y, self.zoom + self.vzoom * run, angle)


@dataclass
class Layer:
    """A flat picture at some depth. depth 1 moves with the camera, 0 never moves."""

    tex: np.ndarray
    depth: float = 1.0
    x: float = 0.0
    y: float = 0.0

    @cached_property
    def first_row(self) -> int:
        """The first row that is not fully transparent."""
        if self.tex.shape[-1] == 3:
            return 0
        rows = np.flatnonzero(self.tex[..., 3].max(1) > 0)
        return int(rows[0]) if len(rows) else self.tex.shape[0]


@dataclass
class Sprite:
    """A cut-out that moves by itself. path: time to (x, y, scale, angle)."""

    tex: np.ndarray
    path: Callable[[float], tuple[float, float, float, float]]
    depth: float = 1.0


@dataclass
class Scene:
    h: int
    w: int
    parts: list[Layer | Sprite]
    camera: Camera = field(default_factory=Camera)
    #: Light that belongs to the scene: (picture, time) to picture.
    light: Callable[[np.ndarray, float], np.ndarray] | None = None
    #: True: near layers grow faster than far ones when the camera moves in.
    dolly: bool = True
    #: Motion blur: how long the shutter is open in seconds, and how many samples.
    shutter: float = 0.0
    samples: int = 1

    def draw(self, t: float) -> np.ndarray:
        if self.samples <= 1:
            out = self._draw(t)
        else:
            out = np.zeros((self.h, self.w, 3), np.float32)
            for k in range(self.samples):
                out += self._draw(t + self.shutter * (k / (self.samples - 1) - 0.5))
            out /= self.samples
        return out if self.light is None else self.light(out, t)

    def _zoom(self, shot: Shot, depth: float) -> float:
        return 1 + (shot.zoom - 1) * (depth if self.dolly else 1.0)

    def _draw(self, t: float) -> np.ndarray:
        shot = self.camera.at(t)
        spots = [None if isinstance(part, Layer) else part.path(t) for part in self.parts]
        out = np.empty((self.h, self.w, 3), np.float32)
        # Thin strips stay in the processor cache, which is several times faster.
        for top in range(0, self.h, STRIP):
            self._strip(out[top : top + STRIP], top, shot, spots)
        return out

    def _strip(self, out: np.ndarray, top: int, shot: Shot, spots: list) -> None:
        rows = len(out)
        lean, turn = math.sin(shot.angle), math.cos(shot.angle)
        for part, spot in zip(self.parts, spots, strict=True):
            zoom = self._zoom(shot, part.depth)
            if isinstance(part, Layer):
                x, y = part.x + shot.x * part.depth, part.y + shot.y * part.depth
                first = 0
                if part.tex.shape[-1] == 4:
                    # Skip the rows of the screen where this layer is still empty.
                    edge = (part.first_row - y) * zoom + self.h / 2 - abs(lean) * self.w / 2 - 2
                    first = max(0, math.floor(edge) - top)
                    if first >= rows:
                        continue
                down = (top + (first + rows - 1) / 2 - (self.h - 1) / 2) / zoom
                seen = view(part.tex, rows - first, self.w, x - lean * down, y + turn * down, zoom, shot.angle)
                if seen.shape[-1] == 3:
                    out[:] = seen
                else:
                    out[first:] *= 1 - seen[..., 3:]
                    out[first:] += seen[..., :3]
                continue
            px, py, scale, angle = spot
            sx = self.w / 2 + (px - shot.x * part.depth) * zoom
            sy = self.h / 2 + (py - shot.y * part.depth) * zoom
            size = scale * zoom
            reach = math.hypot(*part.tex.shape[:2]) / 2 * size if angle else None
            rx = reach or part.tex.shape[1] / 2 * size
            ry = reach or part.tex.shape[0] / 2 * size
            x0, x1 = max(0, math.floor(sx - rx)), min(self.w, math.ceil(sx + rx) + 1)
            y0, y1 = max(top, math.floor(sy - ry)), min(top + rows, math.ceil(sy + ry) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            ox, oy = ((x0 + x1 - 1) / 2 - sx) / size, ((y0 + y1 - 1) / 2 - sy) / size
            c, s = math.cos(angle), math.sin(angle)
            u = c * ox - s * oy + (part.tex.shape[1] - 1) / 2
            v = s * ox + c * oy + (part.tex.shape[0] - 1) / 2
            seen = view(part.tex, y1 - y0, x1 - x0, u, v, size, angle, wrap=False)
            place = out[y0 - top : y1 - top, x0:x1]
            place *= 1 - seen[..., 3:]
            place += seen[..., :3]

    def on_screen(self, x: float, y: float, depth: float, t: float) -> tuple[float, float]:
        """Where a point of a layer is on the screen, in pixels. Ignores roll."""
        shot = self.camera.at(t)
        zoom = self._zoom(shot, depth)
        return self.w / 2 + (x - shot.x * depth) * zoom, self.h / 2 + (y - shot.y * depth) * zoom


# --------------------------------------------------------------------------------------
# Grain and the last step to 8 bits
# --------------------------------------------------------------------------------------


class Grain:
    """Film grain or sensor noise. spread is in 8-bit levels, size in pixels."""

    def __init__(self, seed: int, h: int, w: int, spread: float, size: float = 0.6, colour: float = 0.4):
        self.seed, self.h, self.w = seed, h, w
        r = np.random.default_rng((seed, 5))
        self.field = cloud(r, h + 97, w + 131, 0.0, size) * spread
        self.colour = colour

    def add(self, picture: np.ndarray, key: int) -> np.ndarray:
        r = np.random.default_rng((self.seed, 6, key))

        def patch() -> np.ndarray:
            y, x = int(r.integers(0, 98)), int(r.integers(0, 132))
            p = self.field[y : y + self.h, x : x + self.w]
            return p[:: 1 if r.random() < 0.5 else -1, :: 1 if r.random() < 0.5 else -1]

        own, shared = [patch() for _ in range(3)], patch()
        out = picture.copy()
        for top in range(0, self.h, STRIP):
            part = np.s_[top : top + STRIP]
            grey = shared[part] * math.sqrt(1 - self.colour**2)
            for c in range(3):
                out[part][..., c] += own[c][part] * self.colour + grey
        return out


def to_bytes(picture: np.ndarray) -> np.ndarray:
    out = np.empty(picture.shape, np.uint8)
    for top in range(0, len(picture), STRIP):
        part = picture[top : top + STRIP] + 0.5
        out[top : top + STRIP] = np.clip(part, 0, 255, out=part)
    return out


Effect = Callable[[np.ndarray, int], np.ndarray]


def render(
    scene: Scene,
    times: Sequence[float],
    effects: Sequence[Effect] = (),
    grain: Grain | None = None,
    grain_keys: Sequence[int] | None = None,
) -> np.ndarray:
    """Draw a clip. times: the scene time of each output frame; equal times repeat a frame.

    grain_keys: frames with the same key get the same grain. By default a repeated frame
    keeps its grain, as when a finished frame is shown twice. Pass range(len(times)) for
    grain that keeps moving on top of a held picture.
    """
    out = np.empty((len(times), scene.h, scene.w, 3), np.uint8)
    picture, last = None, None
    if grain_keys is None:
        grain_keys = np.cumsum([1] + [int(b != a) for a, b in zip(times, times[1:], strict=False)])
    for i, t in enumerate(times):
        if picture is None or t != last:
            picture, last = scene.draw(t), t
        work = picture
        for effect in effects:
            work = effect(work, i)
        if grain is not None:
            work = grain.add(work, int(grain_keys[i]))
        out[i] = to_bytes(work)
    return out


# --------------------------------------------------------------------------------------
# Timing: holds and rhythms
# --------------------------------------------------------------------------------------


def steady(n: int, fps: float, start: float = 0.0) -> list[float]:
    return [start + i / fps for i in range(n)]


def hold(times: Sequence[float], at: int, extra: int, resume: str = "pause") -> list[float]:
    """Show frame `at` again for `extra` frames. Same length as before.

    resume "pause": motion carries on from where it stopped. "skip": it jumps ahead, as
    if the frames under the hold were lost.
    """
    times = list(times)
    after = times[at + 1 :] if resume == "pause" else times[at + 1 + extra :]
    return (times[: at + 1] + [times[at]] * extra + after)[: len(times)]


def rhythm(n: int, source_fps: float, pattern: Sequence[int]) -> list[float]:
    """Repeat drawings by a pattern: (2,) is on twos, (1, 1, 1, 2) is 24 fps in 30."""
    times: list[float] = []
    k = 0
    while len(times) < n:
        times += [k / source_fps] * pattern[k % len(pattern)]
        k += 1
    return times[:n]


def runs(times: Sequence[Any]) -> list[tuple[int, int]]:
    """(first frame, length) of every run of equal values."""
    out: list[tuple[int, int]] = []
    for i, t in enumerate(times):
        if i and t == times[i - 1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


# --------------------------------------------------------------------------------------
# Planted faults that change the picture
# --------------------------------------------------------------------------------------


def beat(pattern: str, i: int, seed: int = 0) -> float:
    """Brightness at step i, always inside a span of exactly 1 (from -0.5 to 0.5)."""
    if pattern == "alternate":
        return 0.5 if i % 2 else -0.5
    if pattern == "pairs":
        return 0.5 if (i // 2) % 2 else -0.5
    if pattern == "third":
        return -0.5 if i % 3 == 1 else 0.5
    if pattern == "random":
        # Fixed ends so that the span is reached early, then even random steps.
        if i < 2:
            return 0.5 if i else -0.5
        return float(np.random.default_rng((seed, 9, i)).uniform(-0.5, 0.5))
    if pattern.startswith("wave"):
        return 0.5 * math.sin(2 * math.pi * i / float(pattern[4:]))
    raise ValueError(pattern)


class Mask:
    """A soft area. Fixed on the screen, or moving with `move(i)` in pixels."""

    def __init__(
        self,
        h: int,
        w: int,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        shape: str = "ellipse",
        soft: float = 8.0,
        move: Callable[[int], tuple[float, float]] | None = None,
    ):
        self.h, self.w = h, w
        self.cx, self.cy, self.rx, self.ry = cx * w, cy * h, rx * w, ry * h
        self.shape, self.soft, self.move = shape, soft, move

    @cached_property
    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        return grid(self.h, self.w)

    @property
    def yy(self) -> np.ndarray:
        return self._grid[0]

    @property
    def xx(self) -> np.ndarray:
        return self._grid[1]

    def __call__(self, i: int) -> np.ndarray:
        mx, my = self.move(i) if self.move else (0.0, 0.0)
        draw = ellipse if self.shape == "ellipse" else box
        return draw(self.yy, self.xx, self.cy + my, self.cx + mx, self.ry, self.rx, soft=self.soft)

    def region(self, first: int, last: int) -> tuple[float, float, float, float]:
        """The box that holds the area over a range of frames, as fractions."""
        spots = [self.move(i) if self.move else (0.0, 0.0) for i in (first, (first + last) // 2, last)]
        x0 = min(self.cx + m[0] for m in spots) - self.rx
        x1 = max(self.cx + m[0] for m in spots) + self.rx
        y0 = min(self.cy + m[1] for m in spots) - self.ry
        y1 = max(self.cy + m[1] for m in spots) + self.ry
        x0, x1 = max(0.0, x0 / self.w), min(1.0, x1 / self.w)
        y0, y1 = max(0.0, y0 / self.h), min(1.0, y1 / self.h)
        return (round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4))


class Flicker:
    """Brightness going up and down. percent is the full swing, lowest to highest."""

    def __init__(
        self,
        percent: float,
        start: int,
        end: int,
        pattern: str = "alternate",
        mask: Mask | None = None,
        sign: int = 1,
        seed: int = 0,
        tint: Sequence[float] = (1, 1, 1),
    ):
        self.percent, self.start, self.end = percent, start, end
        self.pattern, self.mask, self.sign, self.seed = pattern, mask, sign, seed
        t = np.asarray(tint, np.float32)
        self.tint = t / float(t @ LUMA)

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        if not self.start <= i <= self.end:
            return picture
        amount = self.sign * beat(self.pattern, i - self.start, self.seed) * self.percent / 100 * 255
        if self.mask is None:
            return picture * (1 + amount / max(8.0, float(luma(picture[::4, ::4]).mean())) * self.tint)
        m = self.mask(i)
        core = m >= 0.5
        level = max(8.0, float((picture[core] @ LUMA).mean())) if core.any() else 128.0
        return picture * (1 + amount / level * m[..., None] * self.tint)


class Boil:
    """Texture that is redrawn over and over. Average brightness stays the same.

    percent: typical change from one drawing to the next inside the area. blob: size of
    the detail in pixels. every: frames between two drawings.
    """

    def __init__(self, percent: float, start: int, end: int, mask: Mask, blob: float, seed: int, every: int = 1):
        self.start, self.end, self.mask, self.every, self.seed = start, end, mask, every, seed
        self.percent, self.blob, self.pad = percent, blob, 160

    @cached_property
    def field(self) -> np.ndarray:
        r = np.random.default_rng((self.seed, 21))
        detail = cloud(r, self.mask.h + self.pad, self.mask.w + self.pad, 0.6, self.blob / 2.5, self.blob * 1.2)
        return detail * (self.percent / 100 * 255 / math.sqrt(2))

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        if not self.start <= i <= self.end:
            return picture
        r = np.random.default_rng((self.seed, 22, (i - self.start) // self.every))
        y, x = (int(v) for v in r.integers(0, self.pad + 1, 2))
        patch = self.field[y : y + self.mask.h, x : x + self.mask.w]
        return picture + (patch * self.mask(i))[..., None]


class Wobble:
    """Boiling lines: the drawing itself is bent a little differently each time."""

    def __init__(self, pixels: float, start: int, end: int, mask: Mask, blob: float, seed: int, every: int = 1):
        self.start, self.end, self.mask, self.every, self.seed = start, end, mask, every, seed
        self.pixels, self.blob, self.pad = pixels, blob, 160

    @cached_property
    def field(self) -> np.ndarray:
        r = np.random.default_rng((self.seed, 31))
        h, w, blob = self.mask.h + self.pad, self.mask.w + self.pad, self.blob
        return np.stack([cloud(r, h, w, 1.0, blob / 2.5, blob * 2) * self.pixels for _ in range(2)])

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        if not self.start <= i <= self.end:
            return picture
        r = np.random.default_rng((self.seed, 32, (i - self.start) // self.every))
        y, x = (int(v) for v in r.integers(0, self.pad + 1, 2))
        h, w = self.mask.h, self.mask.w
        m = self.mask(i)
        rows, cols = np.flatnonzero(m.max(1) > 0), np.flatnonzero(m.max(0) > 0)
        if not len(rows) or not len(cols):
            return picture
        area = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        dy, dx = (self.field[k, y : y + h, x : x + w][area] * m[area] for k in (0, 1))
        y0, y1, fy = _near(self.mask.yy[area] + dy, h, False)
        x0, x1, fx = _near(self.mask.xx[area] + dx, w, False)
        fx, fy = fx[..., None], fy[..., None]
        top = picture[y0, x0] * (1 - fx) + picture[y0, x1] * fx
        low = picture[y1, x0] * (1 - fx) + picture[y1, x1] * fx
        out = picture.copy()
        out[area] = top * (1 - fy) + low * fy
        return out


def ramp(start: int, end: int) -> Callable[[int], float]:
    return lambda i: min(1.0, max(0.0, (i - start) / max(1, end - start)))


def step(at: int) -> Callable[[int], float]:
    return lambda i: float(i >= at)


class Grade:
    """A brightness, colour or contrast change that follows curve(i) from 0 to 1.

    mode "light": percent of full brightness, up or down.
    mode "warm" or "magenta": largest change of one channel, with brightness kept.
    mode "contrast": growth of the spread around the average, in percent of itself.
    """

    def __init__(self, percent: float, mode: str, curve: Callable[[int], float]):
        self.percent, self.mode, self.curve = percent, mode, curve
        tint = {"warm": (1.0, 0.0, -1.0), "magenta": (0.6, -1.0, 1.0)}.get(mode)
        if tint is not None:
            t = np.asarray(tint, np.float32)
            t = t - float(t @ LUMA)
            self.tint = t / float(np.abs(t).max())

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        amount = self.curve(i) * self.percent / 100
        if amount == 0:
            return picture
        if self.mode == "contrast":
            mean = picture[::4, ::4].mean((0, 1))
            return mean + (picture - mean) * (1 + amount)
        if self.mode == "light":
            return picture * (1 + amount * 255 / max(8.0, float(luma(picture[::4, ::4]).mean())))
        # Fade the colour change out near black and white, as a real grade does.
        level = luma(picture)[..., None] / 255
        weight = 4 * level * (1 - level)
        weight = weight / max(0.2, float(weight.mean()))
        return picture + amount * 255 * self.tint * weight


# --------------------------------------------------------------------------------------
# Harmless effects
# --------------------------------------------------------------------------------------


class Fade:
    """Blend to a plain colour by curve(i): 0 is the picture, 1 is the colour."""

    def __init__(self, curve: Callable[[int], float], colour: Sequence[float] = (0, 0, 0)):
        self.curve, self.colour = curve, np.asarray(colour, np.float32)

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        k = self.curve(i)
        return picture if k == 0 else picture * (1 - k) + self.colour * k


class Flash:
    """Bursts of light. Each stroke is (frame, strength from 0 to 1, frames to die down).

    Light is strongest at (cx, cy) and falls off with distance; reach is a fraction of
    the frame width. A large reach lights the whole frame.
    """

    def __init__(
        self,
        h: int,
        w: int,
        strokes: Sequence[tuple[int, float, float]],
        cx: float = 0.5,
        cy: float = 0.3,
        reach: float = 1.5,
        colour: Sequence[float] = (255, 255, 255),
    ):
        self.h, self.w, self.cx, self.cy, self.reach = h, w, cx, cy, reach
        self.strokes, self.colour = strokes, np.asarray(colour, np.float32)

    @cached_property
    def glow(self) -> np.ndarray:
        yy, xx = grid(self.h, self.w)
        d2 = ((xx / self.w - self.cx) ** 2 + ((yy / self.h - self.cy) * self.h / self.w) ** 2) / self.reach**2
        return np.exp(-d2)[..., None]

    def __call__(self, picture: np.ndarray, i: int) -> np.ndarray:
        power = sum(p * math.exp(-(i - at) / max(fall, 1e-3)) for at, p, fall in self.strokes if i >= at)
        if power < 0.004:
            return picture
        k = np.minimum(power * self.glow, 0.97)
        # Light adds, and also lifts dark areas in proportion to their own colour.
        return picture + (self.colour - picture) * k * (0.35 + 0.65 * picture / 255)


def moving_pool(
    h: int, w: int, path: Callable[[float], tuple[float, float]], size: float, power: float, colour: Sequence[float]
) -> Callable[[np.ndarray, float], np.ndarray]:
    """A soft pool of light, or of shade when power is negative, that travels."""
    ys, xs = np.arange(h, dtype=np.float32) / h, np.arange(w, dtype=np.float32) / w
    tint = np.asarray(colour, np.float32)

    def light(picture: np.ndarray, t: float) -> np.ndarray:
        cx, cy = path(t)
        gy = np.exp(-(((ys - cy) * h / w / size) ** 2))
        gx = np.exp(-(((xs - cx) / size) ** 2))
        return picture * (1 + power * (gy[:, None] * gx[None])[..., None] * tint)

    return light


class Shimmer:
    """Sparkling water: two patterns slide over each other and glint where they meet."""

    def __init__(
        self, h: int, w: int, top: float, seed: int, power: float = 90, blob: float = 3.0, speed: float = 40.0
    ):
        r = np.random.default_rng((seed, 41))
        self.h, self.w, self.power, self.speed = h, w, power, speed
        self.a, self.b = (cloud(r, h, w + 64, 0.8, blob / 2, blob * 4)[..., None] for _ in range(2))
        y = np.arange(h, dtype=np.float32) / h
        self.cover = np.clip((y - top) / 0.06, 0, 1)[:, None, None]

    def __call__(self, picture: np.ndarray, t: float) -> np.ndarray:
        s = self.speed * t
        a = view(self.a, self.h, self.w, 200 + s, self.h / 2 + 3 * math.sin(2.1 * t))
        b = view(self.b, self.h, self.w, 500 - 0.8 * s, self.h / 2 + 3 * math.cos(1.7 * t))
        glint = np.maximum(a + b - 1.1, 0) ** 1.5
        return picture + np.minimum(glint * self.power, 220) * self.cover * np.array([1.0, 0.98, 0.9], np.float32)


def dissolve(a: np.ndarray, b: np.ndarray, length: int) -> np.ndarray:
    """Clip a, then b, with `length` frames mixed where they overlap."""
    k = (np.arange(1, length + 1, dtype=np.float32) / (length + 1))[:, None, None, None]
    mixed = np.empty((length, *a.shape[1:]), np.uint8)
    for i in range(length):
        mixed[i] = to_bytes(a[len(a) - length + i] * (1 - k[i]) + b[i] * k[i])
    return np.concatenate([a[: len(a) - length], mixed, b[length:]])


# --------------------------------------------------------------------------------------
# Compressed video
# --------------------------------------------------------------------------------------


def write_video(target: Any, frames: np.ndarray, fps: float, crf: int = 20, gop: int = 48) -> None:
    """Save frames as H.264 in MP4. target: a path or an open binary file."""
    from fractions import Fraction

    import av

    with av.open(target, "w", format="mp4") as box_:
        stream = box_.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        coder = stream.codec_context
        coder.height, coder.width = frames.shape[1:3]
        coder.pix_fmt = "yuv420p"
        coder.options = {"crf": str(crf), "g": str(gop), "preset": "veryfast", "threads": "1"}
        for picture in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                box_.mux(packet)
        for packet in stream.encode():
            box_.mux(packet)


def read_video(source: Any) -> np.ndarray:
    import av

    with av.open(source) as box_:
        return np.stack([f.to_ndarray(format="rgb24") for f in box_.decode(video=0)])


def through_video(frames: np.ndarray, fps: float, crf: int, gop: int = 48) -> np.ndarray:
    """Send frames through compressed video in memory and read them back."""
    store = io.BytesIO()
    write_video(store, frames, fps, crf, gop)
    store.seek(0)
    return read_video(store)


# --------------------------------------------------------------------------------------
# Putting a clip together
# --------------------------------------------------------------------------------------

SceneMaker = Callable[[], Scene]


def attached(camera: Camera, depth: float, fps: float, at: int) -> Callable[[int], tuple[float, float]]:
    """Moves a Mask with a layer of the scene. The mask is in place at frame `at`."""
    home = camera.at(at / fps)

    def move(i: int) -> tuple[float, float]:
        shot = camera.at(i / fps)
        return -(shot.x - home.x) * depth, -(shot.y - home.y) * depth

    return move


def _grain(scene: Scene, spec: tuple[int, float, float] | None) -> Grain | None:
    return None if spec is None else Grain(spec[0], scene.h, scene.w, spec[1], spec[2])


def planted(
    name: str,
    group: str,
    scene: SceneMaker,
    fps: float,
    n: int,
    faults: Sequence[Fault],
    bad: Sequence[Effect] = (),
    times: Sequence[float] | None = None,
    clean_times: Sequence[float] | None = None,
    effects: Sequence[Effect] = (),
    grain: tuple[int, float, float] | None = None,
    live_grain: bool = False,
    crf: int | None = None,
    mode: str = "frames",
    cost: float = 1.0,
) -> Case:
    """A clip with a fault. Its clean twin is the same clip with the fault left out.

    bad: effects that are the fault. times: frame times that are the fault.
    """
    normal = list(clean_times) if clean_times is not None else steady(n, fps)

    def make(clean: bool) -> np.ndarray:
        s = scene()
        when = normal if clean or times is None else list(times)
        frames = render(
            s,
            when,
            [*effects, *(() if clean else bad)],
            _grain(s, grain),
            range(len(when)) if live_grain else None,
        )
        return frames if crf is None or mode != "frames" else through_video(frames, fps, crf)

    return Case(name, group, fps, make, tuple(faults), mode, crf, cost * n)


def harmless(
    name: str,
    group: str,
    scene: SceneMaker,
    fps: float,
    n: int,
    effects: Sequence[Effect] = (),
    times: Sequence[float] | None = None,
    grain: tuple[int, float, float] | None = None,
    live_grain: bool = False,
    crf: int | None = None,
    gop: int = 48,
    mode: str = "frames",
    cost: float = 1.0,
) -> Case:
    """A clip without faults. Its clean twin also drops grain, light and compression."""
    when = list(times) if times is not None else steady(n, fps)

    def make(clean: bool) -> np.ndarray:
        s = scene()
        if clean:
            return render(replace(s, light=None), when)
        frames = render(s, when, effects, _grain(s, grain), range(len(when)) if live_grain else None)
        return frames if crf is None or mode != "frames" else through_video(frames, fps, crf, gop)

    return Case(name, group, fps, make, (), mode, crf, cost * n)


def edited(
    name: str,
    group: str,
    scenes: Sequence[tuple[SceneMaker, float, int]],
    fps: float,
    mix: int = 0,
    grain: tuple[int, float, float] | None = None,
    crf: int | None = None,
    cost: float = 1.0,
) -> Case:
    """Shots cut together, or dissolved over `mix` frames. Each shot: (scene, start, frames)."""

    def make(clean: bool) -> np.ndarray:
        parts = []
        built: dict[int, Scene] = {}
        for k, (maker, start, n) in enumerate(scenes):
            if id(maker) not in built:
                built[id(maker)] = maker()
            s = built[id(maker)]
            if clean:
                s = replace(s, light=None)
            noise = None if clean or grain is None else Grain(grain[0] + k, s.h, s.w, *grain[1:])
            parts.append(render(s, steady(n, fps, start), (), noise))
        out = parts[0]
        for part in parts[1:]:
            out = dissolve(out, part, mix) if mix else np.concatenate([out, part])
        return out if crf is None or clean else through_video(out, fps, crf)

    return Case(name, group, fps, make, (), "frames", crf, cost * sum(s[2] for s in scenes))


def joined(
    name: str,
    group: str,
    scene: SceneMaker,
    fps: float,
    first: int,
    second: int,
    faults: Sequence[Fault] = (),
    back: int = 0,
    grades: Sequence[tuple[float, str]] = (),
    grain: tuple[int, float, float] | None = None,
    crf: int = 18,
    twos: bool = False,
    cost: float = 1.0,
) -> Case:
    """Two files that should play as one shot. The second is the continuation of the first.

    back: how many frames the second file repeats. grades: (percent, mode) changes on the
    whole second file. The clean twin joins without either.
    """

    def make(clean: bool) -> tuple[np.ndarray, np.ndarray]:
        s = scene()
        t = rhythm(first + second, fps / 2, (2,)) if twos else steady(first + second, fps)
        begin = first if clean else first - back
        changes = [] if clean else [Grade(p, m, lambda i: 1.0) for p, m in grades]
        a = render(s, t[:first], (), _grain(s, grain))
        noise = None if grain is None else (grain[0] + 1, *grain[1:])
        b = render(s, t[begin : begin + second], changes, _grain(s, noise))
        return a, b

    return Case(name, group, fps, make, tuple(faults), "join", crf, cost * (first + second))
