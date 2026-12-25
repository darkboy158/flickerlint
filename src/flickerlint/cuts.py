"""Finds cuts, dissolves, fades and flashes, so that nothing is measured across them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .measure import Track, in_parts


@dataclass
class Edit:
    """One edit. For a cut, ``start`` is the first frame of the new shot and equals ``end``."""

    kind: str  # cut, dissolve, fade
    start: int
    end: int
    message: str


@dataclass
class Edits:
    #: First and last frame of each shot.
    shots: list[tuple[int, int]] = field(default_factory=list)
    edits: list[Edit] = field(default_factory=list)
    #: True for steps that must not be measured: the step into a frame that belongs to an edit.
    blocked: np.ndarray | None = None
    #: Share of picture detail that found no match, one number per step.
    lost: np.ndarray | None = None


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    """Average change of brightness and colour together, in percent."""
    return float(np.abs(a - b).sum(-1).mean())


def _explained(track: Track) -> np.ndarray:
    """Share of the change in each step that following the motion takes away."""
    def part(rows: slice) -> np.ndarray:
        plain = track.plain[rows].astype(np.float32)
        change, uneven = track.change[rows].astype(np.float32), track.uneven[rows].astype(np.float32)
        left = np.sqrt(change * change + uneven * uneven).sum((1, 2))
        return 1 - left / (plain.sum((1, 2)) + 0.05 * plain[0].size)

    return in_parts(len(track), part)


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    """1 when two pictures have light and dark in the same places, whatever their exposure."""
    a, b = a[..., 0] - a[..., 0].mean(), b[..., 0] - b[..., 0].mean()
    # The constant makes near-empty frames count as unlike everything, which is what a fade needs.
    return float((a * b).sum() / ((np.linalg.norm(a) + 3) * (np.linalg.norm(b) + 3)))


def lost_detail(track: Track) -> np.ndarray:
    def part(rows: slice) -> np.ndarray:
        t = track.texture[rows].astype(np.float32)
        t = t.reshape(len(t), t.shape[1] // 2, 2, t.shape[2] // 2, 2).mean((2, 4)).clip(0, 6)
        return (track.miss[rows].astype(np.float32) * t).sum((1, 2)) / (t.sum((1, 2)) + 1)

    return in_parts(len(track), part)


def find_edits(track: Track, fps: float) -> Edits:
    n = len(track)
    out = Edits(blocked=np.zeros(n, bool), lost=lost_detail(track))
    small = track.level(0, n)
    size = np.zeros(n, np.float32)
    share = np.zeros(n, np.float32)
    for t in range(1, n):
        d = np.abs(small[t] - small[t - 1]).sum(-1)
        # Areas that are black in both frames say nothing about a cut, so they do not count.
        filled = np.maximum(small[t][..., 0], small[t - 1][..., 0]) > 3
        size[t], share[t] = d.mean(), (d > 3).sum() / max(filled.sum(), d.size / 4)

    slow = _dissolves(small, _explained(track), size, fps)
    cuts = []
    reach = max(2, round(0.25 * fps))  # a flash or a stray picture is over within a quarter second
    t = 1
    while t < n:
        near = [size[i] for i in range(max(1, t - 6), min(n, t + 7)) if i != t]
        usual = float(np.median(near)) if near else 0.0
        beside = max(size[t - 1] if t > 1 else 0.0, size[t + 1] if t + 1 < n else 0.0)
        # A cut changes most of the picture at once, far more than the frames around it, and the
        # old detail is gone. A fast pan also loses the detail, but over several frames in a row.
        sudden = size[t] > 2.5 and size[t] > 2.5 * usual + 1 and share[t] > 0.5
        gone = out.lost[t] > 0.55
        if sudden and any(e.start < t <= e.end for e in slow):
            sudden = False
        if sudden:
            back = next((k for k in range(1, reach + 1)
                         if t + k < n and _gap(small[t + k], small[t - 1]) < 0.35 * size[t]), None)
            if back is not None:
                t += back + 1  # the picture comes back, so this is a flash and not a cut
                continue
            # Seen from the other side: the way back out of a stray picture is no cut either.
            again = any(_gap(small[t], small[t - 1 - k]) < 0.35 * size[t] for k in range(1, min(reach, t - 1) + 1))
            if gone and size[t] > 1.4 * beside and not again:
                cuts.append(t)
        t += 1

    for t in cuts:
        out.edits.append(Edit("cut", t, t, "Cut to a new shot."))
        out.blocked[t] = True
    for e in slow:
        out.edits.append(e)
        out.blocked[e.start + 1:e.end + 1] = True
    borders = {0, n, *cuts}
    for e, after in zip(slow, [*slow[1:], None]):
        if e.kind == "dissolve":
            borders.add((e.start + e.end) // 2 + 1)
        # Around an empty picture, a new shot starts only if there is a picture on the other side.
        elif " to " in e.message and after is not None and " from " in after.message:
            continue  # the fade that follows sets the border
        elif " to " in e.message and e.end < n - 1 and small[e.end + 1:, ..., 0].std((1, 2)).max() > 2:
            borders.add(e.end + 1)
        elif " from " in e.message and e.start > 0 and small[:e.start, ..., 0].std((1, 2)).max() > 2:
            borders.add(max(e.start, 1))
    borders = sorted(borders)
    out.shots = [(a, b - 1) for a, b in zip(borders, borders[1:]) if b > a]
    out.edits.sort(key=lambda e: e.start)
    return out


def _nearest_motion(alike: float) -> float:
    """How close motion can come to looking like a dissolve, as a share of the whole change.

    Halfway through a move, a soft picture is almost the average of its start and its end. The closest
    case is one smooth wave, and then the distance follows from how far it moved, which shows in how
    alike start and end still are. All other pictures stay further away. A real dissolve comes closer.
    """
    return float(np.tan(np.arccos(np.clip(alike, 0, 1)) / 4) / 2)


def _contrast_dip(a: np.ndarray, mid: np.ndarray, b: np.ndarray, mix: float, alike: float) -> float:
    """Lost contrast in the middle frame: 1 is what a mix of both pictures loses, 0 is nothing lost."""
    va, vm, vb = (float(x[..., 0].var()) for x in (a, mid, b))
    straight = (1 - mix) * va + mix * vb
    mixed = (1 - mix) ** 2 * va + mix ** 2 * vb + 2 * mix * (1 - mix) * alike * np.sqrt(va * vb)
    return (straight - vm) / max(straight - mixed, 0.05)


def _dissolves(small: np.ndarray, moved: np.ndarray, size: np.ndarray, fps: float) -> list[Edit]:
    """Slow transitions, found by their nature: every frame is a mix of the picture before and after.

    ``moved`` is the share of each step that motion explains. What is called a dissolve here is not
    checked for faults, so in doubt it is not called one.
    """
    n = len(small)
    flat = small.reshape(n, -1)
    marked = np.zeros(n, np.int8)  # 1 dissolve, 2 fade
    for k in sorted({3, 6, 12, max(3, round(fps / 4)), max(4, round(fps / 2))}):
        for t in range(k, n - k, 1 if k < 6 else 2):
            a, b = flat[t - k], flat[t + k]
            way = b - a
            gap = np.abs(way).mean() * 3
            if gap < 6 or size[t - k + 1:t + k + 1].max() > 0.6 * gap:
                continue
            mix = float((flat[t] - a) @ way / (way @ way))
            if not 0.25 < mix < 0.75 or np.median(moved[t - k + 1:t + k + 1]) > 0.6:
                continue
            if (np.abs(way.reshape(small.shape[1:])).sum(-1) > 3).mean() < 0.5:
                continue  # only a caption or one panel fades
            left = np.abs(flat[t] - a - mix * way).mean() * 3 / gap
            alike = _likeness(small[t - k], small[t + k])
            if alike > 0.75:
                continue  # the same picture getting brighter or darker is drift or moving light
            # Closer to the mix than motion can come is proof. Up to about twice that distance the
            # contrast has to agree: two pictures on top of each other look flatter than either one,
            # by an amount that can be worked out. A picture that only moves keeps its contrast.
            near = left / (_nearest_motion(alike) * 4 * mix * (1 - mix))
            if near > 0.75:
                dip = _contrast_dip(small[t - k], small[t], small[t + k], mix, alike)
                if near > 1.6 or not 0.7 < dip < 1.6 or alike > 0.65 or np.median(moved[t - k + 1:t + k + 1]) > 0.5:
                    continue
            empty = min(small[t - k][..., 0].std(), small[t + k][..., 0].std()) < 1.0
            marked[t - k + 1:t + k] = np.maximum(marked[t - k + 1:t + k], 2 if empty else 1)
    # Out to black and straight back in is two fades that meet at the emptiest frame.
    spread = small[..., 0].std((1, 2))
    for t in range(1, n - 1):
        if marked[t - 1] > 0 and spread[t] < 1 and spread[t] <= spread[max(0, t - 6):t + 7].min():
            before, after = spread[max(0, t - 12):t], spread[t + 1:t + 13]
            if before.max() > 2 and after.max() > 2:
                marked[t] = -1
    out = []
    t = 0
    while t < n:
        if marked[t] <= 0:
            t += 1
            continue
        a = t
        while t < n and marked[t] > 0:
            t += 1
        b = t - 1
        # The search window marks a little too much or too little. Move both ends to where the change
        # stands out from the ordinary motion around it.
        inside = float(np.percentile(size[a:b + 1], 80))
        around = np.concatenate([size[max(1, a - 24):max(1, a - 6)], size[b + 7:b + 25]])
        floor = min(float(np.median(around)) if len(around) else 0.0, inside)
        edge = floor + 0.3 * (inside - floor)
        # When the camera moves about as fast as the pictures mix, the speed says nothing about the
        # ends. Then the range stays as it was found, so that no clean frame is left out.
        room = max(4, (b - a) // 2) if floor < 0.8 * inside else 0
        for _ in range(room):
            if a > 1 and marked[a - 1] >= 0 and size[a - 1] > edge:
                a -= 1
            if b < n - 1 and marked[b] >= 0 and size[b + 1] > edge:
                b += 1
        while room and b - a > 2 and size[a] < edge:
            a += 1
        while room and b - a > 2 and size[b] < edge:
            b -= 1
        a = max(a - 1, out[-1].end if out else 0)  # the last untouched frame
        if marked[a:b + 1].max() == 2:
            to = small[b][..., 0].std() < small[a][..., 0].std()
            plain = small[b if to else a][..., 0].mean()
            name = "black" if plain < 20 else "white" if plain > 80 else "a plain colour"
            text = f"Fade {'to' if to else 'from'} {name}."
            out.append(Edit("fade", a, b, text))
        else:
            out.append(Edit("dissolve", a, b, "Dissolve from one picture to another."))
    return out
