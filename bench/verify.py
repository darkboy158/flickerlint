"""Check the benchmark's own clips by measuring them.

    python -m bench.verify --set dev|holdout [--details]

Each clip is drawn twice: as it is, and as a clean twin. For a clip with a fault, the
twin is the same clip without the fault. For a harmless clip, the twin has no grain, no
light effects and no compression. The finished 8-bit frames of the two are compared, so
this does not trust the numbers written in the set files.

A planted fault must be there, in the stated frames, at the stated strength (within 30
percent), and nowhere else. A harmless clip must have no hidden repeats, no brightness
that goes up and down, and no slow change, apart from what its group is about. Clips with
cuts or dissolves are checked for hidden repeats only.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from typing import Any

import numpy as np

from .draw import Case, Fault, luma, runs
from .run import in_parallel

TOLERANCE = 0.30
#: Groups that are about brightness going up and down.
BLINKING = {"one flash", "lightning", "water shimmer"}
#: Groups that are about slow change of the picture as a whole.
CHANGING = {"fade", "moving light"} | BLINKING
REPEATING = {"animation on twos", "animation on threes", "24 fps inside 30", "24 fps inside 60",
             "still shot, no grain", "still shot with grain"}  # fmt: skip


def tiles(frame: np.ndarray, size: int = 12) -> np.ndarray:
    """Average brightness of small squares, in percent. Hides grain and fine noise."""
    grey = luma(frame)
    h, w = grey.shape[0] // size * size, grey.shape[1] // size * size
    return grey[:h, :w].reshape(h // size, size, w // size, size).mean((1, 3)) / 2.55


def change(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(tiles(a) - tiles(b)).mean())


def area(clip: np.ndarray, region: tuple | None) -> np.ndarray:
    """The middle part of an area, where a soft-edged fault has its full strength."""
    if region is None:
        return clip
    h, w = clip.shape[1:3]
    x, y, dx, dy = region
    rows = slice(int((y + dy * 0.28) * h), int((y + dy * 0.72) * h))
    columns = slice(int((x + dx * 0.28) * w), int((x + dx * 0.72) * w))
    return clip[:, rows, columns]


def brightness(clip: np.ndarray) -> np.ndarray:
    return np.array([luma(f).mean() for f in clip]) / 2.55


def close(value: float, stated: float) -> bool:
    return abs(value - stated) <= TOLERANCE * stated


def grade_size(bad: np.ndarray, good: np.ndarray, fault: Fault) -> float:
    """How far a frame's brightness, colour or contrast is from its clean twin."""
    if "contrast" in fault.unit:
        return abs(float(bad.std()) / float(good.std()) - 1) * 100
    shift = (bad.astype(np.float32).mean((0, 1)) - good.astype(np.float32).mean((0, 1))) / 2.55
    return max(abs(float(luma(shift))), float(np.abs(shift).max()))


def check_flicker(case: Case, fault: Fault, bad: np.ndarray, good: np.ndarray) -> tuple[bool, str]:
    a, b = area(bad, fault.region), area(good, fault.region)
    inside = slice(fault.start, fault.end + 1)
    if "redraw" in fault.unit or "bending" in fault.unit:
        extra = np.stack([luma(x) - luma(y) for x, y in zip(a, b, strict=True)]) / 2.55
        steps = np.sqrt((np.diff(extra[inside], axis=0) ** 2).mean((1, 2)))
        size = float(np.sqrt((steps[steps > 0.5 * steps.max()] ** 2).mean()))
        outside = np.delete(extra, np.r_[inside], axis=0)
        rest = float(np.abs(outside).mean()) if len(outside) else 0.0
        mean = np.ptp(extra[inside].mean((1, 2)))
        good_size = close(size, fault.amount) if "redraw" in fault.unit else size > 1.0
        return good_size and rest < 0.6 and mean < 0.5 * size, f"redraw change {size:.2f}, brightness swing {mean:.2f}"
    d = brightness(a) - brightness(b)
    swing = float(np.ptp(d[inside]))
    moves = np.diff(d[inside])
    moves = moves[np.abs(moves) > 0.25 * swing]
    turns = int((np.diff(np.sign(moves)) != 0).sum())
    rest = float(np.abs(np.delete(d, np.r_[inside])).max(initial=0.0))
    ok = close(swing, fault.amount) and turns >= 3 and rest < (0.35 if case.crf is None else 0.6)
    text = f"swing {swing:.2f}, {turns} turns, outside {rest:.2f}"
    if "opposite" in case.group:
        whole = float(np.ptp((brightness(bad) - brightness(good))[inside]))
        return ok and whole < 0.25 * swing, f"{text}, whole frame {whole:.2f}"
    return ok, text


def check_hold(case: Case, fault: Fault, bad: np.ndarray, good: np.ndarray) -> tuple[bool, str]:
    moves = np.array([np.inf] + [change(a, b) for a, b in zip(bad, bad[1:], strict=False)])
    normal = np.array([np.inf] + [change(a, b) for a, b in zip(good, good[1:], strict=False)])
    usual = float(np.median(normal[normal > 0.05])) if (normal > 0.05).any() else 0.0
    held = moves < 0.3 * usual
    if "broken" in case.group:
        spans = runs(np.cumsum(~held).tolist())
        base = int(np.median([n for _, n in spans]))
        odd = [s for s in spans[:-1] if s[1] != base]
        ok = bool(odd) and odd[0][0] == fault.start and odd[-1][0] + odd[-1][1] - 1 == fault.end
        return ok, f"runs of {base}, odd ones (frame, length) {odd}"
    frozen = np.flatnonzero(held[fault.start : fault.end + 2]) + fault.start
    want = np.arange(fault.start + 1, fault.end + 1)
    ok = usual > 0.05 and np.array_equal(frozen, want)
    before, after = moves[max(1, fault.start - 5) : fault.start + 1], moves[fault.end + 1 : fault.end + 6]
    ok = ok and float(np.median(np.r_[before, after])) > 0.4 * usual
    return ok, f"held {len(frozen)} of {len(want)}, motion {usual:.2f}, held change {moves[want].max():.2f}"


def check_seam(case: Case, fault: Fault, bad: Any, good: Any) -> tuple[bool, str]:
    """Joins and loops: `end` is the last frame before the seam, `start` the first after."""
    if case.mode == "loop":
        end, start = bad[-1], bad[0]
        usual = float(np.median([change(a, b) for a, b in zip(bad, bad[1:], strict=False)]))
        clean = change(good[-1], good[0])
        if fault.unit != "frames":
            size = grade_size(end, good[-1], fault)
            return close(size, fault.amount), f"end differs by {size:.2f}"
        seam = change(end, start)
        ok = seam < 0.3 * clean if fault.amount == 1 else seam > 2 * max(usual, clean)
        return ok, f"step at the loop {seam:.2f}, usual {usual:.2f}, clean loop {clean:.2f}"
    (a, b), (_, clean_b) = bad, good
    if fault.unit != "frames":
        size = grade_size(b[0], clean_b[0], fault)
        return close(size, fault.amount), f"step {size:.2f}"
    match = [change(old, b[0]) for old in a[-10:]]
    back = len(match) - int(np.argmin(match))
    return back == fault.amount, f"first frame matches {back} frames before the end, difference {min(match):.2f}"


def check_change(case: Case, fault: Fault, bad: np.ndarray, good: np.ndarray) -> tuple[bool, str]:
    before = grade_size(bad[fault.start], good[fault.start], fault)
    after = grade_size(bad[fault.end], good[fault.end], fault)
    return close(after, fault.amount) and before < 0.12 * fault.amount + 0.15, f"from {before:.2f} to {after:.2f}"


def turning(d: np.ndarray) -> np.ndarray:
    """How far each value sticks out, up or down, from both of its neighbours."""
    left, right = d[1:-1] - d[:-2], d[1:-1] - d[2:]
    return np.where(left * right > 0, np.minimum(np.abs(left), np.abs(right)), 0)


def check_harmless(case: Case, clip: Any, twin: Any) -> tuple[bool, str]:
    if case.mode == "join":
        seam = change(clip[0][-1], clip[1][0])
        usual = max(change(a, b) for a, b in zip(clip[0], clip[0][1:], strict=False))
        light = abs(float(brightness(clip[0][-1:])[0] - brightness(clip[1][:1])[0]))
        return seam < 1.5 * usual + 0.25 and light < 0.6, f"step {seam:.2f}, usual {usual:.2f}, brightness {light:.2f}"
    text = []
    ok = True
    same = [int(np.array_equal(a, b)) for a, b in zip(twin, twin[1:], strict=False)]
    spans = [n for _, n in runs(np.cumsum([1] + [1 - s for s in same]).tolist())]
    if case.group in REPEATING:
        text.append(f"runs {spans[:6]}")
        # A regular rhythm: the pattern repeats. The clip may start or end inside a run.
        body = spans[1:-1]
        ok &= len(spans) == 1 or any(all(x == y for x, y in zip(body, body[p:], strict=False)) for p in range(1, 6))
    elif len(spans) == 1:
        text.append("still camera")
    else:
        # Nothing may stop in the middle. Before and after a passing object it may.
        inner = spans if case.group != "passing object" else spans[1:-1]
        text.append(f"longest repeat {max(inner)}")
        ok &= max(inner) == 1
    extra = np.stack([tiles(a, 24) - tiles(b, 24) for a, b in zip(clip, twin, strict=True)])
    if case.group not in ("cut", "quick cuts", "dissolve"):
        # A fade scales the moving picture itself, so only its whole-frame curve says something.
        bumps = turning(brightness(clip))[:, None, None] if case.group == "fade" else turning(extra)
        # Coarse grain moves even the average of a tile.
        # Very strong compression pulses a little at its keyframes.
        limit = 2.0 if case.group == "still shot with grain" else 1.5 if (case.crf or 0) > 28 else 1.0
        events = int((bumps.max((1, 2)) > limit).sum())
        text.append(f"up-and-down events {events}, largest {bumps.max():.2f}")
        if case.group not in BLINKING:
            ok &= events <= (2 if case.group == "fade" else 0)
        whole = np.array([f.mean() for f in extra])
        text.append(f"slow change {np.ptp(whole):.2f}")
        if case.group not in CHANGING:
            ok &= np.ptp(whole) < 0.6
        # The drawing itself must not pulse either, but large things that enter and leave do count.
        own = turning(brightness(twin))
        text.append(f"own pulse {own.max():.2f}")
        ok &= own.max() < (1.2 if case.group in ("passing object", "fast pan") else 0.5)
    if case.mode == "loop":
        seam, usual = change(clip[-1], clip[0]), max(change(a, b) for a, b in zip(clip, clip[1:], strict=False))
        text.append(f"step at the loop {seam:.2f}, largest inside {usual:.2f}")
        ok &= seam < 1.3 * usual + 0.1
    return bool(ok), ", ".join(text)


def check_case(job: tuple[str, int]) -> tuple[int, bool, list[str]]:
    set_name, index = job
    case = import_module(f"bench.{set_name}").cases()[index]
    clip, twin = case.make(False), case.make(True)
    if case.harmless:
        ok, text = check_harmless(case, clip, twin)
        return index, ok, [text]
    good, texts = True, []
    for fault in case.faults:
        if case.mode != "frames":
            check = check_seam
        elif fault.kinds == ("flicker",):
            check = check_flicker
        elif fault.kinds == ("hold",):
            check = check_hold
        else:
            check = check_change
        ok, text = check(case, fault, clip, twin)
        good &= bool(ok)
        texts.append(f"stated {fault.amount} {fault.unit}: {text}")
    return index, good, texts


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.verify", description="Measure the benchmark's own clips.")
    parser.add_argument("--set", choices=("dev", "holdout"), required=True)
    parser.add_argument("--details", action="store_true", help="show the measured values of every clip")
    parser.add_argument("--only", metavar="TEXT")
    args = parser.parse_args()
    cases = import_module(f"bench.{args.set}").cases()
    chosen = [i for i, c in enumerate(cases) if not args.only or args.only.lower() in f"{c.group} / {c.name}".lower()]
    results = sorted(in_parallel(check_case, [(args.set, i) for i in sorted(chosen, key=lambda i: -cases[i].cost)]))
    for index, ok, texts in results:
        if args.details:
            for text in texts:
                print(f"{'ok   ' if ok else 'CHECK'} [{index}] {cases[index].group} / {cases[index].name}: {text}")
    wrong = sum(not ok for _, ok, _ in results)
    print(f"{len(results)} clips measured, {len(results) - wrong} as described, {wrong} not.")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
