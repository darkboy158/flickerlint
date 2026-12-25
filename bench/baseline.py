"""A simple rule to compare against. It is not a copy of any named tool.

It does what a short script usually does:

1. Take the average brightness of each frame. If it moves by more than SWING percent of
   full brightness inside any 5 frames, call that flicker.
2. Count frames that are the same as the frame before. If more than SHARE percent of the
   frames are, call every run of them a hold.

To make the comparison fair, the three limits are the ones that score best on the
development set, found with `python -m bench.baseline`. For joins and loops the rule is
given the 12 frames on each side, and a brightness swing there counts as a join fault.
It has no rule for slow drift, so it always misses drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SWING = 2.0
SHARE = 1.0
#: Largest average difference, in 8-bit levels, for two frames to count as the same.
SAME = 0.05

WINDOW = 5
SIDE = 12


@dataclass(frozen=True)
class Simple:
    kind: str
    start_frame: int
    end_frame: int
    level: str = "fail"
    region: None = None


def measure(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average brightness in percent, and the difference to the frame before in levels."""
    grey = np.stack([f[::2, ::2].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) for f in frames])
    change = np.abs(np.diff(grey, axis=0)).mean((1, 2))
    return grey.mean((1, 2)) / 2.55, np.concatenate([[np.inf], change])


def _spans(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def judge(
    bright: np.ndarray, change: np.ndarray, swing: float = SWING, share: float = SHARE, same: float = SAME
) -> list[Simple]:
    n = len(bright)
    moved = np.zeros(n, bool)
    for i in range(max(1, n - WINDOW + 1)):
        part = bright[i : i + WINDOW]
        if part.max() - part.min() > swing:
            moved[i : i + WINDOW] = True
    out = [Simple("flicker", a, b) for a, b in _spans(moved)]
    repeats = change < same
    if n > 1 and repeats.sum() / (n - 1) * 100 > share:
        out += [Simple("hold", a - 1, b) for a, b in _spans(repeats)]
    return out


def around(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The frames on both sides of a join."""
    return np.concatenate([a[-SIDE:], b[:SIDE]])


def check_frames(frames: np.ndarray) -> list[Simple]:
    return judge(*measure(frames))


def at_join(found: list[Simple]) -> list[Simple]:
    return [Simple("join" if f.kind == "flicker" else f.kind, f.start_frame, f.end_frame) for f in found]


def _measure_case(index: int) -> tuple[int, np.ndarray, np.ndarray]:
    from .dev import cases

    case = cases()[index]
    clip = case.make(False)
    if case.mode == "join":
        clip = around(*clip)
    elif case.mode == "loop":
        clip = around(clip, clip)
    return index, *measure(clip)


def main() -> None:
    """Try many limits on the development set and print the best ones."""
    from .dev import cases
    from .run import hits, in_parallel

    every = cases()
    values = in_parallel(_measure_case, range(len(every)))
    best = []
    for swing in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        for share in (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 52.0):
            for same in (0.05, 0.1, 0.3, 0.6, 1.0):
                found = total = alarms = clean = 0
                for index, bright, change in values:
                    case = every[index]
                    seen = judge(bright, change, swing, share, same)
                    seen = seen if case.mode == "frames" else at_join(seen)
                    if case.harmless:
                        clean, alarms = clean + 1, alarms + bool(seen)
                    else:
                        total += len(case.faults)
                        found += sum(bool(hits(case, fault, seen)) for fault in case.faults)
                best.append((found / total - alarms / clean, found, total, alarms, clean, swing, share, same))
    best.sort(reverse=True)
    print("found rate minus false alarm rate, best first")
    for score, found, total, alarms, clean, swing, share, same in best[:8]:
        print(f"{score:.3f}  found {found}/{total}  false alarms {alarms}/{clean}  {swing=} {share=} {same=}")


if __name__ == "__main__":
    main()
