"""Steps: where one clip meets the next, where a loop starts over, and sudden steps inside a shot."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..cuts import Edits, lost_detail
from ..measure import Track, in_parts
from ..settings import Settings
from .drift import _colour_name
from .shot import ShotView

#: Frames looked at on each side of a join.
SIDE = 16


@dataclass
class Step:
    what: str  # brightness, colour, repeat, jump, picture
    at: int  # first frame after the step
    amount: float
    limit: float
    toward: str = ""
    details: dict = field(default_factory=dict)


def _takes_part(change: np.ndarray, shared: np.ndarray) -> float:
    """Share of the picture that follows the exposure change of the whole frame."""
    part = np.abs(shared) > 0.3 * np.abs(shared).max() + 1e-6
    ok = (change * shared > 0) & (np.abs(change) > 0.4 * np.abs(shared)) & (np.abs(change) < 2.5 * np.abs(shared))
    return float((ok & part).sum() / max(1, part.sum()))


def find_steps_inside(v: ShotView, fps: float, s: Settings) -> list[Step]:
    """Sudden steps of the whole frame that stay, as if two takes were joined."""
    n = len(v.bright)
    out = []
    side = max(4, round(0.25 * fps))
    colour = np.hypot(v.colour[:, 0], v.colour[:, 1])
    for t in range(4, n - 4):
        if v.lost[max(0, t - 2):t + 3].any():
            continue
        near = np.r_[max(0, t - 12):t, t + 1:min(n, t + 13)]
        for what, line, size, limit in (
            ("brightness", v.bright[:, None], np.abs(v.bright), s.join_brightness),
            ("colour", v.colour, colour, s.join_colour),
        ):
            if size[t] < limit or size[t] < 5 * np.median(size[near]) or size[t] < 2.5 * size[near].max():
                continue
            # It has to stay. A flash or a flicker comes back.
            curve = np.cumsum(line, axis=0)
            before = curve[max(0, t - side):t].mean(0)
            after = curve[t:t + side].mean(0)
            if float((after - before) @ line[t]) < 0.75 * float(line[t] @ line[t]):
                continue
            if what == "brightness":
                part = _takes_part(v.change[t], v.shared[t])
                toward = "brighter" if v.bright[t] > 0 else "darker"
            else:
                c = int(np.argmax(np.abs(v.colour[t])))
                part = _takes_part(v.tint[t, :, c], v.shared_tint[t, :, c])
                toward = _colour_name(*v.colour[t])
            if part < 0.6 or not _stays(v, t, side, what, line[t]):
                continue
            out.append(Step(what, v.first + t + 1, float(size[t]), limit, toward))
            break
    return out


def _stays(v: ShotView, t: int, side: int, what: str, step: np.ndarray) -> bool:
    """Compares the pictures themselves before and after. Added-up steps can miss that a change went back."""
    a, b = (v.first + x for x in (max(0, t + 1 - side), t + 1))
    before, after = v.track.level(a, b), v.track.level(b, min(v.last + 1, b + side))
    shift = np.median(after.mean(0) - before.mean(0), axis=(0, 1))
    shift = shift[:1] if what == "brightness" else shift[1:]
    return float(shift @ step) > 0.25 * float(step @ step)


def find_replays(track: Track, blocked: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Places where the picture jumps back and the same frames play again: first frame, how many.

    Only a visible jump back counts, of 3 frames up to one second. A replay in very slow motion, or one
    that strong compression has changed, is not found.
    """
    n = len(track)
    light = track.light(0, n).reshape(n, -1)
    size = np.concatenate([[0], in_parts(n - 1, lambda r: np.abs(
        light[r.start + 1:r.stop + 1] - light[r.start:r.stop]).mean(1))])
    side = max(4, round(0.5 * fps))
    longest = max(4, round(fps))

    def apart(a: int, b: int) -> float:
        return float(np.abs(light[a] - light[b]).mean())

    out: list[tuple[int, int]] = []
    t = 4
    while t < n - 2:
        usual = float(np.median(np.r_[size[max(1, t - side):t], size[t + 1:t + 1 + side]]))
        best, found = 0.5, 0
        if usual > 0.02 and size[t] > 1.6 * usual:
            for k in range(3, min(t, longest) + 1):
                m = min(k, 8, n - t)
                if m < 3 or blocked[t - k + 1:t + m].any():
                    continue
                same = [apart(t + i, t - k + i) for i in range(m)]
                # Every frame has to match its first showing far better than the frames beside that one.
                beside = [min(apart(t + i, t - k + i + 1), apart(t + i, t - k + i - 1) if t - k + i else np.inf)
                          for i in range(m - 1)]
                worst = max(same) / max(float(np.median(beside)), 1e-6)
                if max(same) < 0.6 * size[t] and worst < best:
                    best, found = worst, k
        if found:
            out.append((t, found))
        t += found or 1
    return out


def _cells(image: np.ndarray) -> np.ndarray:
    luma = image.astype(np.float32) @ (np.array([0.2126, 0.7152, 0.0722], np.float32) / 2.55)
    h, w = luma.shape
    return luma.reshape(h // 4, 4, w // 4, 4).mean((1, 3))


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The same three numbers as holds.frame_change, for any two frames."""
    d = np.abs(a - b)
    h, w = d.shape
    p = np.sort(d.reshape(h // 2, 2, w // 2, 2).mean((1, 3)).ravel())
    n = len(p)
    return np.array([p[n // 2], p[n - n // 10], p[-max(4, n // 100):].mean()])


def check_seam(tail: list[np.ndarray], head: list[np.ndarray], fps: float, s: Settings) -> tuple[list[Step], list[str]]:
    """Compares the last frames before a join with the first frames after it. ``at`` counts from the join."""
    track = Track()
    for i, image in enumerate([*tail, *head]):
        track.add(image, i / fps)
    track.finish()
    k, n = len(tail), len(track)
    edits = Edits(blocked=np.zeros(n, bool), lost=lost_detail(track))
    v = ShotView(track, edits, 0, n - 1)
    j = k - 1  # the step across the join
    others = np.array([t for t in range(n - 1) if t != j])
    out: list[Step] = []
    notes: list[str] = []

    a, b = [_cells(x) for x in tail], [_cells(x) for x in head]
    moves = np.array([_distance(p, q) for p, q in [*zip(a, a[1:]), *zip(b, b[1:])]])
    usual = np.percentile(moves, 70, axis=0) if len(moves) else np.zeros(3)
    # Repeats that belong to a rhythm, such as animation on twos, are allowed at the join too.
    still = moves[:, 2] < 0.16 * usual[2] if len(moves) else np.zeros(0, bool)
    on_twos = float(still.mean()) > 0.3 if len(still) else False
    repeat = 0
    if usual[2] < 1.0:
        notes.append("Both sides of the join stand nearly still, so repeated frames cannot be told apart there.")
    else:
        gaps = np.array([_distance(a[-i], b[0]) for i in range(1, len(a) + 1)])
        best = int(np.argmin(gaps[:, 2]))
        limits = np.maximum(np.array([0.35, 0.35, 0.2]) * usual, 0.3)
        if (gaps[best] < limits).all() and not (on_twos and best == 0):
            repeat = best + 1
            # The frames after it must repeat as well, or it is only a chance likeness.
            follow = [(_distance(a[-repeat + i], b[i]) < limits * 1.5).all() for i in range(1, min(repeat, len(b)))]
            if follow and np.mean(follow) < 0.6:
                repeat = 0
    if repeat:
        out.append(Step("repeat", 0, repeat, 0.0))

    lost = float(edits.lost[k])
    if lost > 0.6 and not repeat:
        out.append(Step("picture", 0, 100 * lost, 60.0))
        return out, notes

    if not repeat:
        jump, limit = _motion_jump(track, k)
        if jump > limit:
            out.append(Step("jump", 0, jump, limit))

    # The view leaves out steps with lost detail. At the join the numbers are still wanted.
    normal = float(np.median(np.abs(v.bright[others]))) if len(others) else 0.0
    light = v.bright[j] if abs(v.bright[j]) > abs(v.middle[j]) else v.middle[j]
    limit = max(s.join_brightness, 4 * normal)
    if abs(light) > limit:
        out.append(Step("brightness", 0, float(abs(light)), limit, "brighter" if light > 0 else "darker"))
    shift = np.hypot(v.colour[:, 0], v.colour[:, 1])
    limit = max(s.join_colour, 4 * float(np.median(shift[others]))) if len(others) else s.join_colour
    if shift[j] > limit:
        out.append(Step("colour", 0, float(shift[j]), limit, _colour_name(*v.colour[j])))
    return out, notes


def _motion_jump(track: Track, k: int) -> tuple[float, float]:
    """How far the picture jumps at the join beyond its motion, in percent of the picture width."""
    moved = track.moved.astype(np.float32)
    n = len(track)
    h, w = moved.shape[1:3]
    texture = track.texture[k].astype(np.float32).reshape(h, 2, w, 2).mean((1, 3))
    rich = texture > max(1.5, float(np.percentile(texture, 40)))
    if rich.sum() < 6:
        return 0.0, 1.0
    middle = np.array([np.median(moved[t][rich], axis=0) for t in range(1, n)])  # one vector per step
    j = k - 1
    # Repeated frames of a rhythm have no motion and say nothing about the speed.
    before, after = (x[np.hypot(*x.T) > 0.02] if (np.hypot(*x.T) > 0.02).sum() >= 2 else x
                     for x in (middle[max(0, j - 3):j], middle[j + 1:j + 4]))
    if not len(before) or not len(after):
        return 0.0, 1.0
    # Any motion between the speed before and the speed after is fine, also when a loop swings back.
    a, way = before.mean(0), after.mean(0) - before.mean(0)
    share = np.clip((middle[j] - a) @ way / (way @ way + 1e-6), 0, 1)
    jump = float(np.hypot(*(middle[j] - a - share * way)))
    change = np.hypot(*np.diff(np.delete(middle, j, axis=0), axis=0).T) if len(middle) > 3 else np.zeros(1)
    width = w * 16
    # Hand-held cameras change speed all the time, so the limit follows the clip.
    limit = max(1.2, 2.5 * float(np.percentile(change, 80)))
    return 100 * jump / width, 100 * limit / width
