"""Held frames: the picture stands still for a moment although the shot is moving.

Repeats that follow a steady rhythm are not a fault. Animation is often drawn on twos or threes, and
24 pictures a second inside a 30 or 60 fps file repeat some of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..measure import Track, in_parts

#: How long a drawing stays on screen, on average, in known rhythms.
_RHYTHMS = (1.0, 2.0, 3.0, 4.0, 5 / 4, 5 / 2, 3 / 2, 6 / 5, 12 / 5, 15 / 8, 15 / 4, 25 / 16, 25 / 24)


@dataclass
class Hold:
    start: int  # the frame that stays
    end: int  # last frame that repeats it
    extra: int  # repeats beyond what the rhythm calls for
    #: stop: motion stops and goes on. rhythm: a break in twos or threes. edge: at a cut.
    #: sweep: only a line or a small object was crossing the picture before and after.
    #: ease: motion slows to a rest and speeds up again. half: only on one side, or not quite clearly.
    reason: str
    before: float = 0.0
    after: float = 0.0
    catch_up: float = 0.0  # the first step after it, compared with the usual one
    jump: float = 0.0  # the same for the distance moved, which keeps growing with speed
    whole: bool = True  # False if only a part of the picture was moving


@dataclass
class Holds:
    holds: list[Hold] = field(default_factory=list)
    rhythm: float = 1.0  # frames per picture
    steady: float = 1.0  # share of the shot that keeps the rhythm
    still: bool = False
    slow: bool = False  # it moves, but only a little from frame to frame
    unclear: bool = False  # too slow or too uneven to tell a repeated frame
    repeated: np.ndarray | None = None  # True for steps that repeat the frame before


def frame_change(track: Track, first: int, last: int) -> np.ndarray:
    """Per step, how much the picture changed: half of it, its busy tenth, its busiest hundredth.

    A small moving part in a still picture keeps the last one high, so it is not taken for a freeze.
    A line that wipes across a moving picture lifts only the last one, so it does not hide motion.
    """
    def part(rows: slice) -> np.ndarray:
        p = track.plain[first + 1:last + 1][rows].astype(np.float32)
        p = np.sort(p.reshape(len(p), -1), axis=1)
        n = p.shape[1]
        return np.stack([p[:, n // 2], p[:, n - n // 10], p[:, -max(4, n // 100):].mean(1)], axis=1)

    return in_parts(last - first, part)


def find_holds(track: Track, first: int, last: int, fps: float) -> Holds:
    n = last - first
    out = Holds(repeated=np.zeros(n, bool))
    if n < 4:
        return out
    change = frame_change(track, first, last)
    size = change[:, 2]
    half = max(4, round(0.75 * fps))
    # Ordinary change around each step. A high percentile still sees it on threes or fours.
    usual = np.array([np.percentile(change[max(0, t - half):t + half + 1], 80, axis=0) for t in range(n)])
    pace, light = _pace(track, first, last)
    # A long stop fills that stretch, and then nothing in it is smaller than usual.
    stood = _stands(track, first, last, pace, fps)
    if usual[:, 2].max() < 1.0:
        # Grain alone gives less than this, and so does slow motion.
        if not _creeps(track, first, last, fps, stood):
            out.still = True
            out.repeated = size < 0.05
            return out
        out.slow = True
        out.repeated = (change < 0.15 * usual + 0.004).all(1)
        fresh = change[~out.repeated, 1]
        # Slow motion changes the picture by about the same small amount each time. Without that, a
        # quiet frame proves nothing.
        if len(fresh) < 4 or fresh.min() < 0.02 or np.percentile(fresh, 10) < 0.5 * np.median(fresh):
            out.unclear = True
            return out
    else:
        out.repeated = _repeats(change, usual)

    for a, b in stood:
        out.repeated[a:b] = True

    starts = [0, *[t + 1 for t in range(n) if not out.repeated[t]]]  # frames that show something new
    stay = np.diff([*starts, n + 1])
    out.rhythm, fits = _rhythm(stay)
    out.steady = float(fits.mean()) if len(fits) else 1.0
    most = math.ceil(out.rhythm - 1e-6)
    half_usual = 0.5 * float(np.median(size[~out.repeated])) if not out.repeated.all() else 1.0
    inner = stay[1:-1]
    # Pictures that keep changing speed (graphics that pop up and rest) have no rhythm to break.
    lively = float((inner <= most).mean()) if len(inner) else 0.0
    for i, long in enumerate(stay):
        extra = int(long) - most
        # 24 in 30 and its kin repeat at uneven places by nature, so one extra repeat is no proof.
        if extra < (1 if out.rhythm == round(out.rhythm) else 2):
            continue
        a, b = starts[i], starts[i] + int(long) - 1
        hold = Hold(first + a, first + b, extra, "stop")
        reach = max(4, round(0.4 * fps))
        rows_a, rows_b = slice(max(0, a - reach), a), slice(b, min(n, b + reach))  # never into the next shot
        inside = float(size[a:b].max())
        edge = i == 0 or i == len(stay) - 1
        # Between two moves, a long stop is clear enough even if the moves are slow.
        long_stop = any(p < b and a < q for p, q in stood)
        least = half_usual if out.slow or long_stop else 1.0
        if edge:
            rows = rows_b if i == 0 else rows_a
            fresh = change[rows][~out.repeated[rows]]
            # At a cut, only a camera move that starts or stops dead is odd. A still shot into which
            # something moves is not.
            if long >= max(4, 2 * most + 1) and len(fresh) >= 4 and _moving(size[rows], out.repeated[rows], most, least):
                near = fresh[0] if i == 0 else fresh[-1]
                plain = inside < 0.1 and np.median(fresh[:, 0]) > 0.3 and near[0] > 0.6 * np.median(fresh[:, 0])
                if plain or _stops_dead(change, pace, a, b, rows, out.repeated, fps):
                    hold.reason = "edge"
                    out.holds.append(hold)
            continue
        if lively < 0.7 or not (_moving(size[rows_a], out.repeated[rows_a], most, least)
                                and _moving(size[rows_b], out.repeated[rows_b], most, least)):
            continue
        moves_a, moves_b = size[rows_a][~out.repeated[rows_a]], size[rows_b][~out.repeated[rows_b]]
        hold.before, hold.after = float(np.median(moves_a)), float(np.median(moves_b))
        # A long stop that has slow steps at its ends may be a rest, so it can only be a review.
        one_sided = inside > 0.35 * min(hold.before, hold.after)
        # Full speed right up to the pause and right after it: then nothing came to a rest.
        cut_off = _cut_off(pace, out.repeated, a, b, rows_a, rows_b)
        if cut_off:
            one_sided = False
        # The same with a frame or two on both sides that only finish the picture. A quick turn of the
        # camera can look like that too, so it is only worth a look.
        maybe = not cut_off and _between_moves(pace, out.repeated, a, b, rows_a, rows_b)
        if one_sided and not long_stop and not maybe:
            continue
        # Where the light changes more than the picture moves, a pulse that turns round looks like a stop.
        # Then the motion alone has to stand still.
        rows = np.r_[rows_a, rows_b][~out.repeated[np.r_[rows_a, rows_b]]]
        if np.median(light[rows]) > np.median(pace[rows]) and pace[a:b].max() > 0.35 * np.median(pace[rows]):
            continue
        # A camera that slows down, rests or turns round, and speeds up again also stands still for a
        # moment. A freeze cuts off motion that was not about to stop.
        into = _eases(pace[rows_a][~out.repeated[rows_a]], pace[a:b], fps)
        away = _eases(pace[rows_b][~out.repeated[rows_b]][::-1], pace[a:b][::-1], fps)
        if cut_off:
            into = away = 0
        # A long stop that cuts off the motion on one side stays worth a look.
        if not cut_off and into + away < 4 and (_dies_down(moves_a) or _dies_down(moves_b[::-1])):
            speeds = [pace[rows][~out.repeated[rows]] for rows in (rows_a, rows_b)]
            dead = [ease == 0 and v[k] > 0.8 * np.median(v) for ease, v, k in ((into, speeds[0], -1), (away, speeds[1], 0))]
            one_sided = maybe or long_stop and any(dead)
            if not one_sided:
                continue
        # Graphics often animate one part, rest, then animate another. A frozen shot goes on where
        # it stopped, with the same parts moving.
        if _same_place(track, first, rows_a, rows_b, out.repeated) < 0.35:
            continue
        if out.rhythm >= 1.9:
            hold.reason = "rhythm"
        # A wipe uncovers each part of a still picture once. In real motion the same places keep
        # changing, in a third of the frames or more. In wipes it is about a tenth.
        elif max(_lasting(track, first, rows_a), _lasting(track, first, rows_b)) < 0.2:
            hold.reason = "sweep"
        if into + away == 4:
            hold.reason = "ease"
        # Compression needs a few frames to catch up after a freeze, which looks like easing away. So
        # only motion that also slows down before the pause counts in its favour.
        elif (one_sided or into and into + away >= 2) and hold.reason == "stop":
            hold.reason = "half"
        elif hold.reason == "stop" and extra >= 3 and not away:
            # Compression repairs a frozen picture bit by bit, which moves far less than the shot does.
            # Such steps still belong to the freeze.
            move = np.median(change[rows_b][~out.repeated[rows_b]], axis=0)
            while hold.end < last - 1 and (change[hold.end - first] < 0.35 * move).all():
                hold.end += 1
                hold.extra += 1
        hold.catch_up = float(size[min(hold.end - first, n - 1)] / max(hold.after, 1e-6))
        hold.whole = bool(np.median(change[rows, 0]) >= 0.04)
        hold.jump = float(pace[b] / max(np.median(pace[rows_b][~out.repeated[rows_b]]), 1e-6))
        out.holds.append(hold)
    return out


def _stands(track: Track, first: int, last: int, pace: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Runs of steps, about a second or longer, in which the picture stays on the same spot.

    Slow motion also has small steps, but they add up: after half a second the picture is somewhere
    else. In a stop it is where it was, apart from grain and compression.
    """
    n = last - first
    gap = max(4, round(0.5 * fps))
    if n < 2 * gap:
        return []
    level = track.light(first, last + 1).reshape(n + 1, -1)

    def apart(k: int) -> np.ndarray:
        def part(rows: slice) -> np.ndarray:
            d = level[rows.start + k:rows.stop + k] - level[rows]
            return np.abs(d - np.median(d, axis=1, keepdims=True)).mean(1)
        return in_parts(n + 1 - k, part)

    step, far = apart(1), apart(gap)
    near = np.array([np.median(step[t:t + gap]) for t in range(len(far))])
    same = far < 2 * near + 0.03
    out = []
    t = 0
    while t < len(same):
        if not same[t]:
            t += 1
            continue
        end = t
        while end < len(same) and same[end]:
            end += 1
        a, b = t, end - 1 + gap  # steps a to b - 1
        t = end
        # The motion next to it says how small the steps have to be.
        inside = float(np.median(pace[a:b]))
        beside = np.r_[pace[max(0, a - gap):a], pace[b:b + gap]]
        if not len(beside) or inside > 0.25 * np.percentile(beside, 60):
            continue
        limit = max(3 * inside, 0.25 * float(np.percentile(beside, 60)))
        while a < b and pace[a] > limit:
            a += 1
        while b > a and pace[b - 1] > limit:
            b -= 1
        while a > 0 and pace[a - 1] <= limit:
            a -= 1
        while b < n and pace[b] <= limit:
            b += 1
        if b - a >= 0.8 * fps:
            out.append((a, b))
    return out


def _stops_dead(change: np.ndarray, pace: np.ndarray, a: int, b: int, rows: slice, repeated: np.ndarray,
                fps: float) -> bool:
    """True if a move of the whole picture is cut off by half a second or more of standing still.

    This also works on smooth pictures, where half of the tiles hardly change in a move.
    """
    if b - a < 0.45 * fps:
        return False
    moves, whole = pace[rows][~repeated[rows]], float(np.median(change[rows][~repeated[rows], 0]))
    if whole < 0.04 or whole < 5 * np.median(change[a:b, 0]) or np.median(pace[a:b]) > 0.1 * np.median(moves):
        return False
    rest = pace[a:b]
    if rows.start >= b:
        moves, rest = moves[::-1], rest[::-1]
    return bool(moves[-1] > 0.6 * np.median(moves)) and _eases(moves, rest, fps) == 0


def _repeats(change: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """Steps that show the same picture again, judged against the ordinary change around them."""
    size = change[:, 2]
    # Compression leaves small traces in repeated frames, live grain a little more. A part of the
    # picture that never moves says nothing and is left out.
    calm = (change < np.array([0.35, 0.35, 0.16]) * usual) | (usual < 0.3)
    # Strong compression keeps repairing a few spots in a repeated frame. That is fine as long as all
    # the rest, which was moving, stands dead still.
    dead = (change[:, :2] < 0.12 * usual[:, :2]).all(1) & (usual[:, 1] > 0.3) & (size < 0.25 * usual[:, 2])
    return (calm.all(1) & (size < 0.16 * usual[:, 2])) | dead | (size < 0.03)


def _creeps(track: Track, first: int, last: int, fps: float, stood: list[tuple[int, int]]) -> bool:
    """True for slow motion: after a second the picture has changed much more than after one frame.

    Grain makes any two frames of a still shot equally different, however far apart they are.
    """
    level = track.light(first, last + 1)
    level = level - np.median(level, axis=(1, 2), keepdims=True)  # a change of exposure is not motion

    def busy_tenth(gap: int) -> float:
        d = np.abs(level[gap:] - level[:-gap]).reshape(len(level) - gap, -1)
        moving = ~stops[:len(d)]
        return float(np.median(np.percentile(d[moving] if moving.any() else d, 90, axis=1)))

    stops = np.zeros(len(level), bool)  # a long stop says nothing about the motion around it
    for a, b in stood:
        stops[a:b] = True
    far = busy_tenth(min(last - first, max(2, round(fps))))
    return far > 0.6 and far > 2 * busy_tenth(1)


def _dies_down(moves: np.ndarray) -> bool:
    """True if motion was already running out: at this rate the next step would be near zero."""
    if len(moves) < 3:
        return False
    usual = float(np.median(moves))
    return moves[-1] < 0.6 * usual and 2 * moves[-1] - moves[-2] < 0.2 * usual


def _pace(track: Track, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """How fast the picture moves in each step, on a scale that grows evenly with the speed, and how
    much the light of the whole picture changes.

    The change of fine detail is not such a scale: it is already full after a pixel or two. The mean
    of a whole tile keeps growing, so it shows how a move slows down.
    """
    step = np.diff(track.light(first, last + 1), axis=0)
    light = np.median(step, axis=(1, 2))
    step = step - light[:, None, None]
    return np.sqrt((step * step).mean((1, 2))), np.abs(light)


def _eases(outside: np.ndarray, inside: np.ndarray, fps: float) -> int:
    """2 if the motion runs out by itself toward a pause, 0 if the pause cuts it off, 1 in between.

    ``outside`` are the moving steps in order toward the pause, ``inside`` the steps of the pause from
    this side on. The speed itself does not matter, only its shape: a move that eases out would be
    near zero where the pause starts, if it went on slowing down the same way. A frozen one would not.
    """
    # Grain and compression move a little even while the picture stands still. That part is taken off.
    rest = float(inside.min())
    outside, inside = (np.sqrt(np.maximum(x * x - rest * rest, 0)) for x in (outside, inside))
    row = list(outside)
    if len(row) < 3:
        return 0
    # The last slow steps of an easing move count as repeated, so they are put back into the move. After
    # a freeze, the first repeat may hold a trace of compression, far smaller than the step before it.
    middle = inside[len(inside) // 4:len(inside) - len(inside) // 4]
    k = 0
    while k < len(inside) and inside[k] > max(0.25 * row[-1], 1.5 * float(np.median(middle))):
        row.append(inside[k])
        k += 1
    then = float(inside[k]) if k < len(inside) else 0.0
    # Compressed video often moves in pairs of steps, so single steps say little. The shape is read from
    # the last three tenths of a second, a tenth at a time.
    row = row[::-1]
    g = max(2, round(0.1 * fps))
    near, far, farther = (row[i * g:(i + 1) * g] for i in range(3))
    if len(far) < 1 or np.mean(near) <= 0 or np.mean(far) < 1.15 * np.mean(near):
        return 0  # not slowing down
    if len(farther) and np.mean(farther) < 0.9 * np.mean(far):
        return 0  # up and down, as with a hand-held camera
    # A straight line through the last two tenths, carried on to the first step of the pause.
    slope = (np.mean(far) - np.mean(near)) / ((len(near) + len(far)) / 2)
    ahead = np.mean(near) - slope * (len(near) + 1) / 2
    missing = (ahead - then) / np.mean(near)
    return 2 if missing <= 0.35 else 1 if missing <= 0.65 else 0


def _cut_off(pace: np.ndarray, repeated: np.ndarray, a: int, b: int, before: slice, after: slice) -> bool:
    """True if the picture stands dead still between two moves that both run at full speed.

    Compression may finish a frozen picture over one or two more frames. Those steps are smaller than the
    move, so they look as if it was slowing down. A camera that comes to rest needs longer than that.
    """
    moves_a, moves_b = pace[before][~repeated[before]], pace[after][~repeated[after]]
    if len(moves_a) < 5 or len(moves_b) < 3:
        return False
    # The move as it was before those steps, near the pause.
    usual = float(np.median(moves_a[:-2][-5:]))
    still = 0.08 * min(usual, float(np.median(moves_b)))
    core = a
    while core < b and pace[core] > still:
        core += 1
    if b - core < 3 or pace[core:b].max() > still:
        return False
    # Steps back from the still part: up to two that only finish the picture, then the move itself.
    t = core - 1
    while t >= before.start and core - 1 - t < 2 and pace[t] < 0.6 * usual:
        t -= 1
    return bool(t >= before.start and pace[t] >= 0.6 * usual and pace[b] > 0.8 * np.median(moves_b))


def _between_moves(pace: np.ndarray, repeated: np.ndarray, a: int, b: int, before: slice, after: slice) -> bool:
    """True if the picture stands dead still between two moves at full speed, give or take two frames.

    Strong compression spreads the last step before a freeze, and the first one after it, over one or two
    more frames.
    """
    moves_a, moves_b = pace[before][~repeated[before]], pace[after][~repeated[after]]
    if len(moves_a) < 5 or len(moves_b) < 5:
        return False
    # The speed of both moves without those steps, near the pause.
    fast_a, fast_b = float(np.median(moves_a[:-2][-5:])), float(np.median(moves_b[2:][:5]))
    still = 0.08 * min(fast_a, fast_b)
    core = a
    while core < b and pace[core] > still:
        core += 1
    end = core
    while end < b and pace[end] <= still:
        end += 1
    if end - core < 2:
        return False
    t = core - 1
    while t >= before.start and core - 1 - t < 2 and pace[t] < 0.6 * fast_a:
        t -= 1
    u = end
    while u < after.stop and u - end < 2 and pace[u] < 0.6 * fast_b:
        u += 1
    return bool(t >= before.start and u < after.stop and pace[t] >= 0.6 * fast_a and pace[u] >= 0.6 * fast_b)


def _same_place(track: Track, first: int, before: slice, after: slice, repeated: np.ndarray) -> float:
    """Share of the changing area that is the same before and after."""
    def share(a: np.ndarray, b: np.ndarray) -> float:
        a, b = a / (a.sum() + 1e-6), b / (b.sum() + 1e-6)
        return float(np.minimum(a, b).sum())

    def steps(rows: slice) -> np.ndarray:
        p = track.plain[first + 1 + rows.start:first + 1 + rows.stop].astype(np.float32)
        return p[~repeated[rows]]

    a, b = steps(before), steps(after)
    # An object that crosses the picture moves on to other places. So also compare where it stopped
    # with where it goes on, give or take one tile.
    near = share(_widen(a[-2:].mean(0)), _widen(b[:2].mean(0)))
    return max(share(a.mean(0), b.mean(0)), near)


def _widen(p: np.ndarray) -> np.ndarray:
    """Each tile takes the largest value among itself and its neighbours."""
    q = np.pad(p, 1)
    return np.max([q[y:y + p.shape[0], x:x + p.shape[1]] for y in range(3) for x in range(3)], axis=0)


def _lasting(track: Track, first: int, rows: slice) -> float:
    """In the parts that change at all, the share of frames in which they do."""
    p = track.plain[first + 1 + rows.start:first + 1 + rows.stop].astype(np.float32)
    busy = p > 0.25 * max(1.0, float(np.percentile(p, 95)))
    return float(busy.sum() / (len(p) * max(1, busy.any(0).sum())))


def _moving(size: np.ndarray, repeated: np.ndarray, most: int, least: float) -> bool:
    """True if this side of a hold is moving at its usual rhythm."""
    if len(size) < 3 or repeated.all():
        return False
    fresh = float((~repeated).mean())
    return fresh >= 0.6 / most and float(np.median(size[~repeated])) >= least


def _rhythm(stay: np.ndarray) -> tuple[float, np.ndarray]:
    """The rhythm that fits most pictures, and which pictures keep it.

    In a steady rhythm of r frames per picture, any j pictures in a row last j * r frames, rounded
    up or down.
    """
    inner = stay[1:-1].astype(int)  # the first and last picture may be cut off
    if len(inner) < 4:
        return 1.0, np.ones(len(inner), bool)
    total = np.concatenate([[0], np.cumsum(inner)])
    best, best_score, best_fit = 1.0, -1.0, np.ones(len(inner), bool)
    for r in _RHYTHMS:
        # A few single repeats are not a rhythm yet.
        if 1 < r < 1.2 and (inner == 2).sum() < 3:
            continue
        fit = np.ones(len(inner), bool)
        for j in (1, 2, 3, 4, 5, 8):
            if j > len(inner):
                break
            sums = total[j:] - total[:-j]
            ok = (sums >= math.floor(j * r + 1e-6)) & (sums <= math.ceil(j * r - 1e-6))
            if j == 1:
                fit &= ok
            # A longer row that does not fit has a break inside. Blame it only on its middle.
            else:
                bad = np.nonzero(~ok)[0] + j // 2
                fit[bad] = False
        score = float(fit.mean())
        if score > best_score + 0.03:
            best, best_score, best_fit = r, score, fit
    if best_score < 0.5:
        return 1.0, inner == 1
    return best, best_fit
