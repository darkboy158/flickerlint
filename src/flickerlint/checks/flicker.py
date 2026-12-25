"""Flicker: brightness that goes up and down again and again, in the whole frame or in one area."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..settings import Settings
from .shot import ShotView, curve_of
from .swings import fast_runs, turning_points


@dataclass
class Shake:
    """One stretch of ups and downs. Frames count from the start of the clip."""

    where: str  # frame, area, texture
    start: int
    end: int
    swings: int
    size: float  # typical swing, percent of full brightness
    points: list[int] = field(default_factory=list)
    tiles: np.ndarray | None = None  # tiles x 2 (row, column), or None for the whole frame
    even: float = 1.0  # 1 when all of the area brightens and darkens together
    detail: float = 0.0  # change inside tiles, compared with the change of whole tiles
    fixed: float = 1.0  # 1 when every swing has the same shape in the same place
    colour: bool = False


def find_shakes(v: ShotView, fps: float, s: Settings) -> list[Shake]:
    if v.last - v.first < 4:
        return []
    longest = max(2, round(s.flicker_swing_seconds * fps))
    whole = _whole_frame(v, longest, s)
    areas = _areas(v, longest, s)
    redrawn = _redrawn(v, fps, s)
    # Flicker of the whole frame also shows in every area. Say it once.
    for g in whole:
        if g.swings >= 4:
            areas = [a for a in areas if _overlap(a, g) < 0.3]
            redrawn = [a for a in redrawn if _overlap(a, g) < 0.3]
    # An area that pulses evenly is not also reported as a restless texture.
    redrawn = [r for r in redrawn if not any(_overlap(r, a) > 0.5 and _touch(r, a) > 0.3 for a in areas if a.even > 0.9)]
    return whole + areas + redrawn


def _overlap(a: Shake, b: Shake) -> float:
    """Share of the time of ``a`` that ``b`` covers."""
    return (min(a.end, b.end) - max(a.start, b.start)) / max(1, a.end - a.start)


def _touch(a: Shake, b: Shake) -> float:
    """Share of the area of ``a`` that ``b`` covers."""
    other = {tuple(t) for t in b.tiles.tolist()}
    return sum(tuple(t) in other for t in a.tiles.tolist()) / len(a.tiles)


def _whole_frame(v: ShotView, longest: int, s: Settings) -> list[Shake]:
    out = _whole_frame_curve(v, v.bright, v.change, v.shared, longest, s)
    if not any(x.swings >= s.flicker_swings for x in out):
        # Colour can flicker while brightness stands still.
        for c in range(2):
            found = _whole_frame_curve(v, v.colour[:, c], v.tint[..., c], v.shared_tint[..., c], longest, s)
            for x in found:
                x.colour = True
            out += [x for x in found if x.swings >= 4 and not any(_overlap(x, o) > 0.3 for o in out)]
    return out


def _whole_frame_curve(v: ShotView, steps, change, shared, longest: int, s: Settings) -> list[Shake]:
    out = []
    curve = curve_of(steps[:, None])
    # Smaller wiggles are followed too, so that a random flicker with weak and strong beats counts
    # as one stretch. The typical swing must still pass the limit.
    points = turning_points(curve, 0.4 * s.flicker_frame)[0]
    for i, j in fast_runs(points, longest, 1):
        q = points[i:j + 1]
        sizes = np.abs(np.diff(curve[q, 0]))
        size = float(np.percentile(sizes, 75))
        if size < s.flicker_frame:
            continue
        # Most of the picture has to take part. Fire or an explosion lights only some of it.
        t = [k for k in range(q[0], q[-1]) if abs(steps[k]) > 0.3 * size]
        if not t:
            continue
        real, want = change[t], shared[t]
        part = np.abs(want) > 0.2
        joined = (real * want > 0) & (np.abs(real) > 0.3 * np.abs(want)) & (np.abs(real) < 3 * np.abs(want))
        even = float((joined & part).sum() / max(1, part.sum()))
        out.append(Shake("frame", v.first + q[0], v.first + q[-1], len(q) - 1, size,
                         [v.first + k for k in q], None, even))
    return out


def _put_back(v: ShotView, longest: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps of local flicker that passed for motion: which steps, which tiles, and their real change.

    On a smooth background, a patch that goes dark looks just like the picture next to it, so that half
    of its flicker seems to be explained. When it lights up, nothing next to it looks the same. A thing
    that really moves by is explained both when it comes and when it goes.
    """
    # Only where the picture around it stands still, a change on one spot can be read directly. The patch
    # itself can seem to move when it goes dark, so the steps beside that one count as well.
    moves = _box_mean_steps((v.track.moved[v.first + 1:v.last + 1] != 0).any(-1))
    moves = np.pad(moves, ((1, 1), (0, 0), (0, 0)), mode="edge")
    still = np.minimum(moves[1:-1], np.minimum(moves[:-2], moves[2:])) < 0.3
    still = np.repeat(np.repeat(still, 2, 1), 2, 2).reshape(len(still), -1) & ~v.lost[:, None]
    start = v.track.light(v.first, v.first + 1).reshape(1, -1)
    found = []
    for a in range(0, still.shape[1], 700):  # long shots in parts, to save memory
        part = slice(a, a + 700)
        plain = np.diff(np.concatenate([start[:, part], v.level[:, part]]), axis=0)
        strong = np.abs(plain) > 0.5
        clear = strong & ~v.skip[:, part] & (v.change[:, part] * np.sign(plain) > 0.7 * np.abs(plain))
        clear &= ~v.lost[:, None]
        hidden = strong & ~clear & still[:, part]
        if not hidden.any():
            continue
        rows, tiles = np.nonzero(hidden & _between_clear(plain, strong, clear, longest))
        found.append((rows, tiles + a, plain[rows, tiles]))
    if not found:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    return tuple(np.concatenate(x) for x in zip(*found))


def _between_clear(plain: np.ndarray, strong: np.ndarray, clear: np.ndarray, longest: int) -> np.ndarray:
    """Steps whose neighbours the other way, before and after, are near, about as large, and clear."""
    n, tiles = plain.shape
    ok = np.ones(plain.shape, bool)
    for order in (range(n), range(n - 1, -1, -1)):
        # The latest strong step up and down: its size, or zero if it was not clear, and when it was.
        size, when = np.zeros((2, tiles), np.float32), np.full((2, tiles), -10 * n)
        for i, t in enumerate(order):
            x = plain[t]
            other = (x > 0).astype(int)  # row 0 holds steps up, row 1 steps down
            near, at = size[other, np.arange(tiles)], when[other, np.arange(tiles)]
            ok[t] &= (i - at <= longest) & (np.abs(x) > 0.6 * near) & (0.6 * np.abs(x) < near)
            hit = np.nonzero(strong[t])[0]
            size[1 - other[hit], hit] = np.where(clear[t, hit], np.abs(x[hit]), 0)
            when[1 - other[hit], hit] = i
    return ok


def _box_mean_steps(x: np.ndarray) -> np.ndarray:
    """Mean over 5 x 5 blocks around each block, for every step."""
    p = np.pad(x.astype(np.float32), ((0, 0), (3, 2), (3, 2)), mode="edge").cumsum(1).cumsum(2)
    return (p[:, 5:, 5:] - p[:, :-5, 5:] - p[:, 5:, :-5] + p[:, :-5, :-5]) / 25


def _areas(v: ShotView, longest: int, s: Settings) -> list[Shake]:
    back = _put_back(v, longest)
    steps = v.change - v.shared
    steps[v.lost] = 0
    steps[v.skip] = 0
    steps[back[:2]] = back[2] - v.shared[back[:2]]
    curve = curve_of(steps)
    # Six times the expected jitter: grain alone almost never swings that far.
    size = np.maximum(0.55 * s.flicker_area, 6 * v.noise)
    points = turning_points(curve, size)
    count = np.zeros(v.h * v.w, np.int32)
    swing = np.zeros(v.h * v.w, np.float32)
    span = np.zeros((v.h * v.w, 2), np.int32)
    for k, p in enumerate(points):
        runs = fast_runs(p, longest, 4)
        if runs:
            i, j = max(runs, key=lambda r: r[1] - r[0])
            count[k] = j - i
            swing[k] = np.median(np.abs(np.diff(curve[p[i:j + 1], k])))
            span[k] = p[i], p[j]
    out = []
    left = count > 0
    while left.any():
        seed = int(np.argmax(np.where(left, swing * count, -1)))
        group = _grow(v, steps, left, seed, span[seed])
        left[group] = False
        if len(group) < 4:  # under 0.3 percent of the picture, too small to be sure of
            continue
        shake = _describe(v, back, steps, group, longest, s)
        if shake:
            out.append(shake)
    return out


def _grow(v: ShotView, steps, left, seed: int, span) -> np.ndarray:
    """Tiles that touch and brighten and darken together with the seed."""
    a, b = span
    beat = steps[a:b, seed].copy()
    group = np.array([seed])
    for _ in range(3):
        x = steps[a:b]
        like = (x * beat[:, None]).sum(0) / (np.sqrt((x * x).sum(0) * (beat * beat).sum()) + 1e-6)
        ok = (left & (like > 0.7)).reshape(v.h, v.w)
        grown = np.zeros_like(ok)
        grown.ravel()[seed] = True
        while True:
            wide = np.pad(grown, 1)
            wide = wide[1:-1, 1:-1] | wide[:-2, 1:-1] | wide[2:, 1:-1] | wide[1:-1, :-2] | wide[1:-1, 2:]
            wide = (wide & ok) | grown
            if (wide == grown).all():
                break
            grown = wide
        new = np.nonzero(grown.ravel())[0]
        if len(new) == len(group) and (new == group).all():
            break
        group = new
        beat = steps[a:b][:, group].mean(1)
    return group


def _describe(v: ShotView, back, steps, group, longest, s: Settings) -> Shake | None:
    beat = steps[:, group].mean(1)
    curve = curve_of(beat[:, None])
    noise = float(np.median(v.noise[group]))
    points = turning_points(curve, max(0.55 * s.flicker_area, 4 * noise))[0]
    runs = fast_runs(points, longest, 4)
    if not runs:
        return None
    i, j = max(runs, key=lambda r: r[1] - r[0])
    q = points[i:j + 1]
    a, b = q[0], q[-1]
    size = float(np.median(np.abs(np.diff(curve[q, 0]))))
    x = steps[a:b][:, group]
    even = float(np.abs(x.mean(1)).sum() / max(1e-6, np.abs(x).mean(1).sum()))
    # Judged on the strong steps. In 50 or 60 fps files one swing is spread over several of them.
    big = np.abs(x) > max(0.3, 0.5 * float(np.percentile(np.abs(x).mean(1), 90)))
    detail = float(np.median(v.uneven[a:b][:, group][big].astype(np.float32) / np.abs(x[big]))) if big.any() else 9.0
    tiles = np.stack(np.divmod(group, v.w), axis=1)
    return Shake("area", v.first + a, v.first + b, len(q) - 1, size, [v.first + k for k in q], tiles, even, detail,
                 _fixed(v, back, a, b, tiles))


def _fixed(v: ShotView, back: tuple, a: int, b: int, tiles: np.ndarray) -> float:
    """How much of the change in and around the area is one pattern that gets stronger and weaker.

    A faulty patch or a lamp lights the same shape each time. Things that pass by, smoke and light on
    water make another shape in each frame.
    """
    a = max(a, (a + b) // 2 - 120)
    b = min(b, a + 240)  # enough to judge, and quick for long shots
    # Tiles that were left out above are wanted here, or their gaps would look like another shape.
    steps = (v.change[a:b] - v.shared[a:b]) * ~v.lost[a:b, None]
    rows, places, size = (x[(back[0] >= a) & (back[0] < b)] for x in back)
    steps[rows - a, places] = size - v.shared[rows, places]
    (y0, x0), (y1, x1) = np.maximum(tiles.min(0) - 3, 0), tiles.max(0) + 4
    x = steps.reshape(-1, v.h, v.w)[:, y0:y1, x0:x1].reshape(len(steps), -1)
    power = np.linalg.svd(x, compute_uv=False) ** 2
    return float(power[0] / max(1e-6, power.sum()))


def _redrawn(v: ShotView, fps: float, s: Settings) -> list[Shake]:
    """Areas whose detail is made anew all the time, so that every tile jumps on its own.

    A redrawn tile lands on a random brightness each time, so a step up is usually followed by a step
    down: neighbouring steps are opposite by one half on average. Things that move, even smoke and
    debris, change without that memory.
    """
    n = len(v.change)
    span = min(n, max(8, round(0.75 * fps)))
    if n < 8:
        return []
    steps = v.change - v.shared
    steps[v.lost] = 0
    steps[v.skip] = 0
    hits = []
    for a in range(0, n - span + 1, max(1, span // 4)):
        x = steps[a:a + span]
        energy = np.sqrt((x * x).mean(1))
        # Models often redraw only every second or fourth frame. The quiet steps are left out.
        active = energy > 0.35 * np.percentile(energy, 90)
        y = x[active]
        if len(y) < 8:
            continue
        power = (y * y).sum(0)
        size = np.sqrt(power / len(y))
        # Coarse film grain also starts anew each frame, but most of it is finer than a tile.
        grain = np.median(v.rough[a:a + span][active].astype(np.float32), axis=0)
        strong = (size > max(0.5 * s.flicker_area, 0.8)) & (size > 0.8 * grain) & (np.abs(y).max(0) < 3 * size)
        # Judged over 5 x 5 tiles, because one tile alone has too few steps to be sure.
        back = _box_mean((-(y[1:] * y[:-1]).sum(0)).reshape(v.h, v.w), 2) / (_box_mean(power.reshape(v.h, v.w), 2) + 1e-6)
        dense = strong.reshape(v.h, v.w) & (back > 0.28) & (_box_mean(strong.reshape(v.h, v.w), 2) > 0.5)
        for tiles in _pieces(dense):
            if len(tiles) >= 24:  # about two percent of the picture
                hits.append((a, a + span, tiles, float(np.median(size[tiles])), int(active.sum())))
    out = []
    while hits:
        best = max(hits, key=lambda h: len(h[2]) * h[3])
        area = set(best[2].tolist())
        same = [h for h in hits if len(area.intersection(h[2].tolist())) > 0.3 * min(len(area), len(h[2]))]
        a, b = min(h[0] for h in same), max(h[1] for h in same)
        ids = {id(h) for h in same}
        hits = [h for h in hits if id(h) not in ids]
        # Windows reach past the ends. Trim to where the area is really restless.
        force = np.sqrt((steps[a:b][:, best[2]] ** 2).mean(1))
        loud = np.nonzero(force > 0.5 * np.percentile(force, 80))[0]
        tiles = np.stack(np.divmod(best[2], v.w), axis=1)
        out.append(Shake("texture", v.first + a + int(loud[0]), v.first + a + int(loud[-1]) + 1, len(loud),
                         best[3], [], tiles, 0.0, 1.0))
    return out


def _box_mean(mask: np.ndarray, r: int) -> np.ndarray:
    p = np.pad(np.asarray(mask, np.float32), r, mode="edge")
    n = 2 * r + 1
    return np.lib.stride_tricks.sliding_window_view(p, (n, n)).mean((2, 3))


def _pieces(mask: np.ndarray) -> list[np.ndarray]:
    """Connected areas, as flat tile numbers."""
    h, w = mask.shape
    left = mask.ravel().copy()
    out = []
    for start in np.nonzero(left)[0]:
        if not left[start]:
            continue
        left[start] = False
        stack, piece = [int(start)], []
        while stack:
            k = stack.pop()
            piece.append(k)
            y, x = divmod(k, w)
            for m in ((k - w) if y else -1, (k + w) if y < h - 1 else -1, k - 1 if x else -1, k + 1 if x < w - 1 else -1):
                if m >= 0 and left[m]:
                    left[m] = False
                    stack.append(m)
        out.append(np.array(sorted(piece)))
    return out
