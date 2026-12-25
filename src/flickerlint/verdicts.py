"""Turns measurements into findings with a level, a plain sentence and frames that show it."""

from __future__ import annotations

import numpy as np

from .checks.drift import find_drift
from .checks.flash import find_flashes
from .checks.flicker import Shake, find_shakes
from .checks.holds import Holds, find_holds
from .checks.joins import Step, find_steps_inside
from .checks.shot import ShotView
from .cuts import find_edits
from .measure import Track
from .model import FAIL, NOTE, REVIEW, Finding, Lookalike, Report, Shot
from .settings import Settings

BRIGHT = "% of full brightness"
#: Areas and repeated frames listed one by one in a shot. The rest is counted in the last one.
MOST = 6


class Judge:
    """Runs every check on one measured clip and fills the report."""

    def __init__(self, track: Track, report: Report, settings: Settings):
        self.track, self.report, self.s = track, report, settings
        self.fps = report.fps
        self.times = track.times

    # -- small helpers ----------------------------------------------------------------------------

    def _finding(self, kind, level, start, end, measured, limit, unit, message, shot, evidence, region=None, **details):
        n = len(self.track)
        frames = list(dict.fromkeys(int(min(max(i, 0), n - 1)) for i in evidence))
        self.report.findings.append(Finding(
            kind=kind, level=level, start_frame=int(start), end_frame=int(end),
            start_time=float(self.times[start]), end_time=float(self.times[end]),
            measured=round(float(measured), 2), limit=round(float(limit), 2), unit=unit, message=message, shot=shot,
            region=region, evidence_frames=frames, details=details))

    def _seen(self, kind, start, end, message):
        self.report.lookalikes.append(Lookalike(kind, int(start), int(end), float(self.times[start]),
                                                float(self.times[end]), message))

    def _region(self, tiles: np.ndarray) -> tuple[float, float, float, float]:
        h, w = self.track.change.shape[1:]
        (y0, x0), (y1, x1) = tiles.min(0), tiles.max(0) + 1
        return tuple(round(float(v), 4) for v in (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h))

    def _on_keyframes(self, frames: list[int]) -> bool:
        """True if these jumps fall on the file's keyframes, far more often than by chance."""
        keys = self.track.keys
        share = float(keys[1:].mean()) if len(keys) > 1 else 0.0
        if len(frames) < 2 or not 0 < share < 0.34:
            return False
        return float(np.mean([bool(keys[f]) for f in frames])) > 0.7

    # -- the whole clip ---------------------------------------------------------------------------

    def run(self) -> None:
        track, fps, s = self.track, self.fps, self.s
        n = len(track)
        edits = find_edits(track, fps)
        for a, b in s.ignore:
            hit = np.nonzero((self.times >= a - 1e-6) & (self.times <= b + 1e-6))[0]
            if len(hit):
                # The step out of the marked part belongs to it as well.
                edits.blocked[hit[0]:min(n, hit[-1] + 2)] = True
                self._seen("marked", hit[0], hit[-1], "You marked this part as intended, so it was not measured.")
        for e in edits.edits:
            self._seen("cut" if e.kind == "cut" else "fade", e.start, e.end, e.message)
        mixed = [f"{self.times[e.start]:.1f} to {self.times[e.end]:.1f} s" for e in edits.edits if e.kind != "cut"]
        if mixed:
            more = f" and {len(mixed) - 8} more" if len(mixed) > 8 else ""
            self.report.not_measured.append(f"Anything during a dissolve or fade: {', '.join(mixed[:8])}{more}.")
        for i, (a, b) in enumerate(edits.shots):
            end = float(self.times[b + 1]) if b + 1 < n else self.report.duration
            self.report.shots.append(Shot(i, a, b, float(self.times[a]), end))
            self._shot(i, a, b, edits)
        self._clipping(edits)
        self._lost_motion(edits)
        self._too_short(edits)
        self.report.lookalikes.sort(key=lambda x: (x.start_frame, x.end_frame))
        order = {FAIL: 0, REVIEW: 1, NOTE: 2}
        self.report.findings.sort(key=lambda f: (order[f.level], f.start_frame))

    def _shot(self, index: int, first: int, last: int, edits) -> None:
        if last - first < 4:
            return
        track, fps, s = self.track, self.fps, self.s
        v = ShotView(track, edits, first, last)
        busy = self._flicker(index, v, edits)
        self._holds(index, first, last, edits, busy)
        steps = [x for x in find_steps_inside(v, fps, s) if not any(a - 1 <= x.at <= b + 1 for a, b in busy)]
        for step in steps:
            self._step_inside(index, step)
        self._drift(index, v, [x.at for x in steps])

    # -- flicker ----------------------------------------------------------------------------------

    def _flicker(self, index: int, v: ShotView, edits) -> list[tuple[int, int]]:
        """Reports flicker and returns the stretches where the whole frame is unsteady."""
        s, fps = self.s, self.fps
        shakes = find_shakes(v, fps, s)
        busy = []
        for x in (x for x in shakes if x.where == "frame"):
            if x.swings < s.flicker_swings:
                continue
            busy.append((x.start, x.end))
            self._frame_flicker(index, x)
        flashes = [f for f in find_flashes(self.track, v.first, v.last, edits.blocked, fps, s)
                   if not any(a <= f.end and f.start <= b for a, b in busy)]
        # Flashes close to each other are one event, such as lightning.
        groups: list[list] = []
        for f in flashes:
            if groups and f.start - groups[-1][-1].end <= round(0.5 * fps):
                groups[-1].append(f)
            else:
                groups.append([f])
        for group in groups:
            a, b, size = group[0].start, group[-1].end, max(f.size for f in group)
            busy.append((a, b + 1))
            word = "darker" if group[0].darker else "brighter"
            times = "once" if len(group) == 1 else f"{len(group)} times"
            self._finding("flicker", REVIEW, a, b, size, s.single_flash, BRIGHT,
                          f"The whole picture gets {word} and comes back {times}. This can be a flash or lightning, "
                          "or a faulty frame.", index, (a - 1, a, b, b + 1), flashes=len(group))
        self._area_flicker(index, v, [x for x in shakes if x.where == "area"])
        for x in (x for x in shakes if x.where == "texture"):
            a, b = x.start, x.end
            # In a whip pan nothing matches well, and everything would look redrawn.
            if self._speed(x) > 0.02:
                continue
            self._finding("flicker", REVIEW, a, b, x.size, max(0.5 * s.flicker_area, 0.8), BRIGHT,
                          "Fine detail in this area changes at random from frame to frame instead of moving along. "
                          "Generated texture often does this, but so do water, leaves and screens.",
                          index, (a, a + 1, a + 2, a + 3), self._region(x.tiles), pattern="texture")
        return busy

    def _rate(self, x: Shake) -> float:
        seconds = float(self.times[x.end] - self.times[x.start])
        return x.swings / 2 / seconds if seconds > 0 else 0.0

    def _peaks(self, x: Shake) -> list[int]:
        """The strongest neighbouring turning points, with the frame before."""
        if len(x.points) < 3:
            return [x.start, x.end]
        k = len(x.points) // 2 - 1
        return x.points[k:k + 4]

    def _frame_flicker(self, index: int, x: Shake) -> None:
        what = "changes colour back and forth" if x.colour else "gets brighter and darker"
        text = f"The whole picture {what} {x.swings // 2} times, about {self._rate(x):.0f} times a second."
        # Codecs spend more on keyframes, which can make the picture pulse.
        if self._on_keyframes([p + 1 for p in x.points[:-1]]) or self._on_keyframes(x.points[1:-1]):
            text += " The jumps fall on the file's keyframes, so compression may be the cause."
        # An exposure fault moves all tones together. Firelight or a screen reaches only some of them.
        level = FAIL if x.even >= 0.6 else REVIEW
        if level == REVIEW:
            text += " Parts of the picture do not follow, so it can also be light from a fire or a screen."
        self._finding("flicker", level, x.start, x.end, x.size, self.s.flicker_frame, BRIGHT, text, index,
                      self._peaks(x), swings=x.swings, per_second=round(self._rate(x), 2),
                      pattern="colour" if x.colour else "brightness")

    def _area_flicker(self, index: int, v: ShotView, areas: list[Shake]) -> None:
        s = self.s
        listed = []
        for x in sorted(areas, key=lambda x: -x.size * len(x.tiles)):
            if x.swings < s.flicker_swings or x.size < s.flicker_area:
                continue
            # Real flicker lights a whole area at once, in the same shape each time, and leaves its
            # detail alone: all three are close to perfect. With fire, debris, water or a fast
            # camera at least one of them is far off.
            if x.even >= 0.9 and x.detail <= 0.4 and x.fixed >= 0.85:
                listed.append((FAIL, x))
                continue
            if any(self._beside(x, y) for _, y in listed):
                continue
            # A small area is mostly soft edge, which looks like changed detail. Then the other two
            # have to be nearly perfect, for longer.
            if x.even >= 0.95 and x.detail <= 0.8 and x.fixed >= 0.95 and x.swings >= s.flicker_swings + 2:
                listed.append((FAIL, x))
            elif x.even >= 0.85 and x.detail <= 0.6 and x.fixed >= 0.6 and self._followed(x):
                listed.append((REVIEW, x))
        listed.sort(key=lambda r: (r[0] != FAIL, -r[1].size * len(r[1].tiles)))
        for level, x in listed[:MOST]:
            more = max(0, len(listed) - MOST)
            text = (f"This area gets brighter and darker {x.swings // 2} times, about {self._rate(x):.0f} times "
                    "a second, while the picture around it does not.")
            if level == REVIEW:
                text += " It is not quite even, so it can also be fire, water or a screen."
            self._finding("flicker", level, x.start, x.end, x.size, s.flicker_area, BRIGHT, text, index,
                          self._peaks(x), self._region(x.tiles), swings=x.swings,
                          per_second=round(self._rate(x), 2), pattern="area", evenness=round(x.even, 2),
                          same_shape=round(x.fixed, 2),
                          **({"more_areas_not_listed": more} if more else {}))

    def _blocks(self, x: Shake) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.track.miss.shape[1:]
        return np.minimum(x.tiles[:, 0] // 2, h - 1), np.minimum(x.tiles[:, 1] // 2, w - 1)

    def _followed(self, x: Shake) -> bool:
        """True if motion in the area was matched well, so that what is left is a real change."""
        y, x_ = self._blocks(x)
        miss = self.track.miss[x.start + 1:x.end + 1][:, y, x_].astype(np.float32)
        return bool(np.median(miss) < 0.5 and np.percentile(miss, 80) < 0.75)

    def _speed(self, x: Shake) -> float:
        """Typical motion in the area, as a share of the picture width per frame."""
        y, x_ = self._blocks(x)
        moved = self.track.moved[x.start + 1:x.end + 1][:, y, x_].astype(np.float32)
        return float(np.median(np.hypot(moved[..., 0], moved[..., 1]))) / (self.track.moved.shape[2] * 16)

    @staticmethod
    def _beside(x: Shake, y: Shake) -> bool:
        """True if x is only the rim of the stronger area y."""
        (a0, b0), (a1, b1) = x.tiles.min(0), x.tiles.max(0)
        (c0, d0), (c1, d1) = y.tiles.min(0) - 2, y.tiles.max(0) + 2
        return bool(a0 <= c1 and c0 <= a1 and b0 <= d1 and d0 <= b1 and x.start < y.end and y.start < x.end)

    # -- held frames ------------------------------------------------------------------------------

    def _holds(self, index: int, first: int, last: int, edits, busy) -> None:
        # Fades and marked parts are left out, so each stretch between them is judged on its own.
        a = first
        stretches = []
        for t in range(first + 1, last + 2):
            if t == last + 1 or edits.blocked[t]:
                if t - 1 - a >= 4:
                    stretches.append((a, t - 1))
                a = t
        for a, b in stretches:
            h = find_holds(self.track, a, b, self.fps)
            # Flicker that skips a frame looks like motion that stops. It is reported already.
            h.holds = [x for x in h.holds if not any(p < x.end and x.start < q for p, q in busy)]
            self._hold_stretch(index, a, b, h, a == first, b == last)

    def _hold_stretch(self, index, first, last, h: Holds, at_start: bool, at_end: bool) -> None:
        s = self.s
        if h.still:
            self._seen("still", first, last, "Nothing moves in most of this shot, so repeated frames are not a fault.")
            return
        if h.unclear:
            self.report.not_measured.append(f"Held frames between {self.times[first]:.1f} and {self.times[last]:.1f} s, "
                                            "because the motion there is too slow to tell a repeated frame.")
            return
        if h.rhythm > 1 and h.steady >= 0.6:
            self._seen("cadence", first, last, self._rhythm_name(h.rhythm))
        singles = [x for x in h.holds if x.reason != "edge" and x.extra < s.hold_frames]
        if len(singles) > MOST:
            # Too many to list one by one. The clip was probably converted between frame rates.
            a, b = singles[0], singles[-1]
            self._finding("hold", REVIEW, a.start, b.end, len(singles), s.hold_frames, "repeated frames",
                          f"{len(singles)} single frames repeat inside motion, spread over this stretch. The clip was "
                          "probably converted from another frame rate.", index, (a.start - 1, a.start, a.end, a.end + 1),
                          repeats=[x.end for x in singles])
        for x in h.holds:
            single = x.extra < s.hold_frames
            if x.reason == "edge":
                if (x.start == first and not at_start) or (x.end == last and not at_end):
                    continue  # next to a fade, standing still is normal
                where = "start" if x.start == first else "end"
                self._finding("hold", REVIEW, x.start, x.end, x.extra, s.hold_frames, "repeated frames",
                              f"The picture stands still for {x.extra + 1} frames at the {where} of the shot, while the "
                              "rest of the shot is moving.", index, (x.start - 1, x.start, x.end, x.end + 1))
                continue
            if single and len(singles) > MOST:
                continue
            count = f"{x.extra} frame{'s repeat' if x.extra > 1 else ' repeats'}"
            if x.reason == "rhythm":
                level = REVIEW  # animators hold drawings longer on purpose
                text = f"The rhythm of the animation breaks: {count} beyond it. This can be a pose held on purpose."
            elif x.reason == "sweep":
                level = REVIEW
                text = f"The picture stands still between two movements: {count}. After a wipe this is normal."
            else:
                level = REVIEW if single or h.slow else FAIL
                text = f"The motion stops and goes on: {count}."
                if h.slow:
                    text += " In motion this slow, compression can do that too."
            self._finding("hold", level, x.start, x.end, x.extra, s.hold_frames, "repeated frames", text, index,
                          (x.start - 1, x.start, x.end, x.end + 1), reason=x.reason)

    @staticmethod
    def _rhythm_name(r: float) -> str:
        whole = {2: "twos", 3: "threes", 4: "fours"}
        if r == round(r):
            return f"Every picture stays for {int(r)} frames. Animation on {whole[int(r)]} looks like this."
        return ("Some pictures repeat in a regular pattern. A lower frame rate inside a higher one, such as 24 in 30 "
                "or 60, looks like this.")

    # -- steps, drift, notes ----------------------------------------------------------------------

    def _step_inside(self, index: int, x: Step) -> None:
        text = (f"The whole picture gets {x.toward} from one frame to the next and stays that way." if x.what ==
                "brightness" else f"The colour of the whole picture jumps toward {x.toward} and stays that way.")
        text += " This can be two takes joined together."
        if bool(self.track.keys[x.at]) and self.track.keys[1:].mean() < 0.34:
            text += " It falls on a keyframe of the file, so compression may be the cause."
        self._finding("join", REVIEW, x.at - 1, x.at, x.amount, x.limit, BRIGHT, text, index,
                      (x.at - 2, x.at - 1, x.at, x.at + 1), what=x.what)

    def _drift(self, index: int, v: ShotView, steps: list[int]) -> None:
        found, measured = find_drift(self.track, v, self.fps, self.s, steps)
        if not measured:
            a, b = self.times[v.first], self.times[v.last]
            why = "parts of it are fades or marked" if v.blocked.mean() > 0.1 else "the picture moves too fast to follow"
            self.report.not_measured.append(f"Slow drift between {a:.1f} and {b:.1f} s, because {why}.")
        for d in found:
            a, b = v.first, v.last
            fail = self.s.max_drift is not None and d.what != "contrast"
            if d.what == "contrast":
                unit = "% change of contrast"
                text = f"The contrast slowly gets {d.toward} over the shot."
            elif d.what == "colour":
                unit = BRIGHT
                text = f"The colour slowly shifts toward {d.toward} over the shot."
            else:
                unit = BRIGHT
                text = f"The picture slowly gets {d.toward} over the shot."
            if not fail:
                text += " This can be meant, for example a moving light."
            self._finding("drift", FAIL if fail else REVIEW, a, b, abs(d.amount), d.limit, unit, text, index,
                          (a, (2 * a + b) // 3, (a + 2 * b) // 3, b), what=d.what)

    def _clipping(self, edits) -> None:
        for i, (a, b) in enumerate(edits.shots):
            free = np.nonzero(~edits.blocked[a:b + 1])[0]
            if len(free) < 4:
                continue
            white = 100 * self.track.clip[a:b + 1, 0][free]
            share = float(np.median(white))
            if share > self.s.clipped_area:
                peak = a + int(free[np.argmax(white)])
                self._finding("clipping", NOTE, a, b, share, self.s.clipped_area, "% of the frame",
                              "This much of the picture is pure white with no detail left. White graphics or a bright "
                              "sky can be meant this way.", i, (peak,))

    def _lost_motion(self, edits) -> None:
        """Says where motion was too fast to follow."""
        lost = (edits.lost > 0.6) & ~edits.blocked
        stretches = []
        for t in np.nonzero(lost)[0]:
            if stretches and t - stretches[-1][1] <= 3:
                stretches[-1][1] = int(t)
            else:
                stretches.append([int(t), int(t)])
        stretches = [(a, b) for a, b in stretches if lost[a:b + 1].sum() >= 3]
        if stretches:
            spans = [f"{self.times[a]:.1f} to {self.times[b]:.1f} s" for a, b in stretches]
            text = ", ".join(spans[:4]) + (f" and {len(spans) - 4} more" if len(spans) > 4 else "")
            self.report.not_measured.append(f"Flicker during very fast motion or change: {text}.")


    def _too_short(self, edits) -> None:
        """Says which shots were too short for some of the checks."""
        frames = [b - a + 1 for a, b in edits.shots]
        tiny = sum(n < 8 for n in frames)
        if tiny:
            what = f"The clip has only {frames[0]} frames" if len(frames) == 1 else f"{tiny} shot(s) have under 8 frames"
            self.report.not_measured.append(f"Flicker, held frames and drift need more frames. {what}.")
        brief = sum(n >= 8 and n - 1 < max(8, self.fps) for n in frames)
        if brief:
            what = "the clip" if len(frames) == 1 else f"{brief} shot(s)"
            self.report.not_measured.append(f"Slow drift in {what} shorter than one second.")


def judge(track: Track, report: Report, settings: Settings) -> None:
    Judge(track, report, settings).run()
