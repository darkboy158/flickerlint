"""Public checking functions."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import av
import numpy as np

from .checks.joins import SIDE, Step, check_seam
from .checks.notes import banded_share
from .measure import Track
from .model import FAIL, NOTE, REVIEW, Finding, Report, Shot
from .settings import Settings
from .verdicts import BRIGHT, judge
from .video import Peek, ReadError, Source, open_source, shrink, small_size

VERSION = "0.1.0"


def check(path, settings: Settings | None = None) -> Report:
    """Checks one video file, or one folder of numbered images."""
    s = settings or Settings()
    source = open_source(path, s.image_fps)
    bands = _Bands()
    source.peek = Peek(bands.wanted, bands.look)
    track = Track()
    for f in source.frames(s.working_size):
        track.add(f.image, f.time, f.keyframe)
    if not len(track):
        raise ReadError(f"{Path(path).name} has no frame that could be decoded.")
    if len(track) == 1:
        raise ReadError(f"{Path(path).name} has only one frame, so there is nothing to compare.")
    report = _finish(track, str(path), source.width, source.height, source.fps, s, source.media, source.warnings, bands)
    _reading_problems(report, source, track, s)
    return report


def check_frames(frames: Iterable[np.ndarray], fps: float, settings: Settings | None = None,
                 source: str = "frames") -> Report:
    """Checks RGB frames from memory: any iterable, or one array, of height x width x 3, uint8."""
    s = settings or Settings()
    if isinstance(fps, bool) or not isinstance(fps, (int, float, np.number)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("The frame rate must be a number above zero.")
    fps = float(fps)
    track, bands = Track(), _Bands()
    shape = None
    for i, frame in enumerate(frames):
        a = np.asarray(frame)
        if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
            raise ValueError("Frames must be arrays of height x width x 3 with whole numbers from 0 to 255 (uint8).")
        if shape is None:
            shape = a.shape
            if min(shape[:2]) < 16:
                raise ValueError("Frames must be at least 16 pixels wide and high.")
            size = small_size(shape[1], shape[0], s.working_size)
        elif a.shape != shape:
            raise ValueError(f"Frame {i} has another size than the first frame.")
        picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")
        if bands.wanted(i / fps):
            bands.look(picture.reformat(format="gray").to_ndarray())
        track.add(shrink(picture, *size), i / fps)
    if len(track) < 2:
        raise ValueError("At least two frames are needed to compare anything.")
    return _finish(track, str(source), shape[1], shape[0], fps, s, {"kind": "frames", "bit_depth": 8}, [], bands)


def check_join(path_a, path_b, settings: Settings | None = None) -> Report:
    """Compares the end of one clip with the start of the next, as if they were played one after the other.

    Frames of the first clip keep their numbers. Frames of the second clip count on after them.
    ``details`` of a finding gives ``frame_a`` and ``frame_b``, each in the numbering of its own file.
    """
    s = settings or Settings()
    a, b = open_source(path_a, s.image_fps), open_source(path_b, s.image_fps)
    tail, count_a = _ends(a, s, last=True)
    head, count_b = _ends(b, s, last=False, size=tail[-1].shape)
    report = _seam(f"{path_a} + {path_b}", a, b, tail, head, count_a, s, loop=False)
    # Only the start of the second file was read, so the length comes from what is known.
    report.media["frames_a"] = count_a
    if a.cut_short:
        _cut_short(report, a, count_a - 1)
    if abs(a.fps - b.fps) > 0.02 * a.fps:
        report.not_measured.append(f"The frame rates differ: {a.fps:.3g} and {b.fps:.3g} fps. Speed was compared "
                                   "frame by frame, so a jump in motion may be reported or missed.")
    if a.width * b.height != b.width * a.height and abs(a.width / a.height - b.width / b.height) > 0.02:
        report.not_measured.append(f"The picture shapes differ: {a.width}x{a.height} and {b.width}x{b.height}. The "
                                   "second clip was stretched to fit for this comparison.")
    for key, name in (("color_matrix", "colour matrix"), ("color_range", "brightness range"), ("hdr", "HDR type")):
        x, y = a.media.get(key), b.media.get(key)
        if x != y:
            report.not_measured.append(f"The files carry different tags for the {name}: {x or 'none'} and "
                                       f"{y or 'none'}. Each file was read by its own tag, and a player that ignores "
                                       "them will show another step.")
    return report


def check_loop(path, settings: Settings | None = None) -> Report:
    """Compares the last frames of a clip with its first ones, as if it started over.

    The first frame, shown again, gets the number after the last one. ``details`` of a finding gives
    ``frame_a`` (the last frame) and ``frame_b`` (the first, 0) in the numbering of the file.
    """
    s = settings or Settings()
    source = open_source(path, s.image_fps)
    head: list[np.ndarray] = []
    tail, count = _ends(source, s, last=True, first_too=head)
    if count < 8:
        raise ReadError(f"{Path(path).name} is too short to check as a loop.")
    k = min(SIDE, count // 2)
    report = _seam(str(path), source, source, tail[-k:], head[:k], count, s, loop=True)
    report.media["frames_a"] = count
    if source.cut_short:
        _cut_short(report, source, count - 1)
    return report


# -- inside -----------------------------------------------------------------------------------------


class _Bands:
    """Looks for banding on one full-size frame per second, at most 60 of them."""

    def __init__(self) -> None:
        self.next = 0.0
        self.shares: list[float] = []

    def wanted(self, time: float) -> bool:
        return time >= self.next and len(self.shares) < 60

    def look(self, luma: np.ndarray) -> None:
        self.shares.append(banded_share(luma))
        self.next += 1.0


def _finish(track: Track, name: str, width: int, height: int, fps: float, s: Settings, media: dict[str, Any],
            warnings: list[str], bands: _Bands) -> Report:
    track.finish()
    n = len(track)
    if not fps or not math.isfinite(fps):
        fps = (n - 1) / float(track.times[-1]) if track.times[-1] > 0 else 24.0
    report = Report(source=name, version=VERSION, width=width, height=height, fps=fps, frames=n,
                    duration=float(track.times[-1]) + 1 / fps, settings=s.to_dict(), media=dict(media))
    report.not_measured += warnings
    judge(track, report, s)
    if media.get("assumed_fps"):
        report.not_measured.append(f"Real time. Images carry no frame rate, so {fps:g} fps was assumed.")
    if media.get("variable_frame_rate"):
        report.not_measured.append("Pauses that come from uneven frame times. This file has a variable frame rate, "
                                   "and only repeated frames were counted.")
    if media.get("hdr"):
        report.not_measured.append(f"True HDR brightness. The file is {media['hdr']}, and the limits are made for "
                                   "standard video.")
    share = max(bands.shares, default=0.0)
    if share > 2.0:
        at = min(n - 1, int(np.searchsorted(track.times, float(np.argmax(bands.shares)) - 1e-6)))
        depth = media.get("bit_depth")
        report.findings.append(Finding(
            "banding", NOTE, at, at, float(track.times[at]), float(track.times[at]), round(share, 1), 2.0,
            "% of the frame", "Soft gradients show visible steps here."
            + (f" The file has {depth} bits per colour." if depth else ""),
            shot=next((x.index for x in report.shots if x.start_frame <= at <= x.end_frame), 0), evidence_frames=[at]))
    return report


def _cut_short(report: Report, source: Source, at: int) -> None:
    promised, read, unit = source.promised
    time = float(at / report.fps)
    report.findings.append(Finding(
        "incomplete", REVIEW, at, at, time, time, read, promised, unit,
        source.cut_short + " The file is probably cut off, and nothing after that point was checked.",
        shot=max((x.index for x in report.shots), default=0), evidence_frames=[at]))


def _reading_problems(report: Report, source: Source, track: Track, s: Settings) -> None:
    """Findings that come from the file itself, not from the pictures."""
    if source.cut_short:
        _cut_short(report, source, len(track) - 1)
    for i, seconds in source.pauses:
        a, b = float(track.times[i]), float(track.times[i + 1])
        if any(x <= a and b <= y for x, y in s.ignore):
            continue
        report.findings.append(Finding(
            "hold", REVIEW, i, i + 1, a, b, round(seconds, 2), 0.25, "seconds",
            f"Frame {i} stays on screen for {seconds:.1f} s. The times stored in the file jump here, while its other "
            f"frames are {1 / report.fps:.2f} s apart.",
            shot=next((x.index for x in report.shots if x.start_frame <= i <= x.end_frame), 0),
            evidence_frames=[i, i + 1], details={"reason": "time"}))
    report.sort()


def _ends(source: Source, s: Settings, last: bool, size: tuple | None = None,
          first_too: list | None = None) -> tuple[list[np.ndarray], int]:
    """The last (or first) small frames of a clip, and how many frames were read."""
    keep: deque[np.ndarray] | list[np.ndarray] = deque(maxlen=SIDE) if last else []
    count = 0
    frames = source.frames(s.working_size)
    for f in frames:
        count += 1
        if first_too is not None and len(first_too) < SIDE:
            first_too.append(f.image)
        keep.append(f.image)
        if not last and count >= SIDE:
            frames.close()
            break
    name = Path(source.name).name
    if not count:
        raise ReadError(f"{name} has no frame that could be decoded.")
    if count < 2:
        raise ReadError(f"{name} has only one frame, so there is nothing to compare.")
    out = list(keep)
    if size is not None and out[0].shape != size:
        out = [shrink(av.VideoFrame.from_ndarray(x, format="rgb24"), size[1], size[0]) for x in out]
    return out, count


def _seam(name: str, a: Source, b: Source, tail, head, count: int, s: Settings, loop: bool) -> Report:
    fps = a.fps or 24.0
    frames = count if loop else count + len(head)
    report = Report(source=name, version=VERSION, width=a.width, height=a.height, fps=fps, frames=frames,
                    duration=frames / fps, settings=s.to_dict(), media=dict(a.media))
    report.shots.append(Shot(0, 0, frames - 1, 0.0, report.duration))
    report.not_measured += list(dict.fromkeys([*a.warnings, *b.warnings]))
    steps, notes = check_seam(tail, head, fps, s)
    report.not_measured += notes
    report.not_measured.append("Everything away from the "
                               + ("point where the loop starts over." if loop else "join. Check each clip by itself too."))
    where = "where the loop starts over" if loop else "at the join"
    for x in steps:
        level, measured, limit, unit, text, details = _seam_words(x, where, s)
        first, after = count - 1, count
        report.findings.append(Finding(
            "join", level, first, after, first / fps, after / fps, round(measured, 2), round(limit, 2), unit, text,
            evidence_frames=[first - 1, first, after, after + 1],
            details={"what": x.what, "frame_a": count - 1, "frame_b": 0, **details}))
    report.findings.sort(key=lambda f: f.level != FAIL)
    return report


def _seam_words(x: Step, where: str, s: Settings):
    if x.what == "repeat":
        many = int(x.amount)
        text = (f"The last frame shows twice {where}. Leave one of them out." if many == 1 else
                f"{many} frames play twice {where}. Cut them from one side.")
        return FAIL, many, 0, "repeated frames", text, {}
    if x.what == "picture":
        return (REVIEW, x.amount, x.limit, "% of the detail changes",
                f"The picture {where} is a different one. That is fine for a cut, but not for one continued shot.", {})
    if x.what == "jump":
        return (REVIEW, x.amount, x.limit, "% of the picture width",
                f"The motion jumps {where}: this one step does not fit the motion before and after it.", {})
    if x.what == "colour":
        return FAIL, x.amount, x.limit, BRIGHT, f"The colour jumps toward {x.toward} {where}.", {}
    return FAIL, x.amount, x.limit, BRIGHT, f"The picture gets {x.toward} in one step {where}.", {}
