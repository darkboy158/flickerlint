"""Turns a Report into something people and programs can read: HTML, JSON and plain text."""

from __future__ import annotations

import base64
import html
import json
import math
import re
from fractions import Fraction
from typing import Any, Mapping

import av
import numpy as np

from .model import FAIL, NOTE, REVIEW, Finding, Lookalike, Report

#: Findings that get pictures in the HTML report. The rest are listed as text.
MAX_PICTURED = 12
#: Frames shown for one finding, not counting the difference picture.
MAX_FRAMES = 4
#: Small frames along the timeline.
STRIP = 10

MEANING = {
    "PASS": "No limit was crossed in the parts measured. That does not mean the video is good.",
    "REVIEW": "Nothing failed, but a person should look. It may be a fault or it may be intended.",
    "FAIL": "At least one limit was crossed. Look at the findings before you use this clip.",
}
KIND_NAMES = {
    "flicker": "Flicker", "hold": "Held frames", "drift": "Drift", "join": "Join",
    "clipping": "Clipping", "banding": "Banding", "incomplete": "Not fully checked",
}
LEVEL_NAMES = {FAIL: "Fail", REVIEW: "Review", NOTE: "Note"}
LOOKALIKE_NAMES = {
    "cut": "Cut", "fade": "Fade", "flash": "Flash", "cadence": "Frame rhythm", "still": "Standing still",
    "marked": "Marked as intended",
}
NEVER_MEASURED = ("Never checked: hands, faces, identity, text in the picture, sound, uneven camera motion, and "
                  "whether the video matches its prompt.")

_LEVEL_ORDER = {FAIL: 0, REVIEW: 1, NOTE: 2}


# ---------------------------------------------------------------- words and numbers

def display_name(source: str) -> str:
    """File name without its folder, so a shared report does not show private paths."""
    one_line = re.sub(r"[\t\r\n]+", " ", str(source))
    parts = [re.split(r"[\\/]", p.rstrip("\\/"))[-1] for p in one_line.split(" + ")]
    return _clean(" + ".join(p for p in parts if p) or "frames")


def _clean(text: Any) -> str:
    """Drop control characters and the marks that can reverse the reading direction of a name."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", str(text))


def timecode(seconds: float) -> str:
    """0:02.500, or 1:02:03.500 from one hour."""
    ms = max(0, round(float(seconds) * 1000)) if math.isfinite(seconds) else 0
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}.{ms:03d}" if h else f"{m}:{s:02d}.{ms:03d}"


def number(value: Any) -> str:
    """A number with about three useful digits."""
    v = float(value)
    if not math.isfinite(v):
        return "unknown"
    if v == int(v) and abs(v) < 1e6:
        return str(int(v))
    digits = max(0, 2 - math.floor(math.log10(abs(v)))) if v else 0
    text = f"{v:.{min(digits, 6)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def quantity(value: float, unit: str) -> str:
    unit = _clean(unit).strip()
    if value == 1 and unit.endswith("frames"):
        unit = unit[:-1]
    return f"{number(value)}{'' if not unit or unit[0] == '%' else ' '}{unit}"


def span(start: float, end: float) -> str:
    a, b = timecode(start), timecode(end)
    return a if a == b else f"{a} to {b}"


def frame_span(start: int, end: int) -> str:
    return f"frame {start}" if start == end else f"frames {start} to {end}"


def measured_words(f: Finding) -> str:
    """The measured value against its limit, as a sentence. Empty when the message already says it all."""
    if f.kind == "incomplete" or f.details.get("what") == "replay":
        return ""
    text = f"Measured {quantity(f.measured, f.unit)}. "
    if not math.isfinite(float(f.limit)):
        return text + "No limit is set."
    text += f"The limit is {quantity(f.limit, f.unit)}"
    ratio = float(f.measured) / float(f.limit) if f.limit else 0
    return text + (f", so this is {number(ratio)} times the limit." if ratio >= 1.05 else ".")


def summary_line(report: Report) -> str:
    counts = [(sum(f.level == level for f in report.findings), one, many) for level, one, many in
              ((FAIL, "fail", "fails"), (REVIEW, "to review", "to review"), (NOTE, "note", "notes"))]
    said = [f"{n} {one if n == 1 else many}" for n, one, many in counts if n]
    return ", ".join(said) if said else "No findings"


def numbered(report: Report) -> list[tuple[int, Finding]]:
    """Findings with the number every output uses for them. The number is the place in the report, from 1."""
    return list(enumerate(report.findings, 1))


def by_importance(report: Report) -> list[tuple[int, Finding]]:
    return sorted(numbered(report), key=lambda nf: (_LEVEL_ORDER.get(nf[1].level, 3), nf[0]))


def frames_to_read(report: Report) -> list[int]:
    """Frame numbers ``write_html`` can use. Give these to ``read_frames``."""
    want = {i for _, f in by_importance(report)[:MAX_PICTURED] for i in evidence(report, f)}
    if report.frames > 0:
        want |= {min(report.frames - 1, int((k + 0.5) * report.frames / STRIP)) for k in range(STRIP)}
    return sorted(want)


def evidence(report: Report, f: Finding, most: int = MAX_FRAMES) -> list[int]:
    """The finding's proof frames in order, without repeats and thinned out evenly when there are many."""
    frames = list(dict.fromkeys(int(i) for i in f.evidence_frames))
    if f.kind == "flicker" and len(frames) > 1 and all(f.start_frame <= i <= f.end_frame for i in frames):
        # The engine gives peaks only. Show a steady frame on each side too, if the shot has one.
        shot = next((s for s in report.shots if s.start_frame <= f.start_frame <= s.end_frame), None)
        first, last = (shot.start_frame, shot.end_frame) if shot else (0, report.frames - 1)
        sides = [i for i in (f.start_frame - 1, f.end_frame + 1) if first <= i <= last]
        middle = max(0, (len(frames) - most + len(sides)) // 2)
        frames = sorted({*sides, *frames[middle:middle + most - len(sides)]})
    if len(frames) > most:
        frames = [frames[round(k * (len(frames) - 1) / (most - 1))] for k in range(most)]
    return frames


def role(f: Finding, frame: int) -> str:
    """What a proof frame shows: before, during or after the finding, or a side of a join."""
    if f.kind == "join":
        first = frame <= f.start_frame
        if "frame_b" in f.details:  # two clips, or a clip that starts over
            return "End" if first else "Start"
        return "Before" if first else "After"
    if frame < f.start_frame:
        return "Before"
    return "After" if frame > f.end_frame else "During"


def frame_name(f: Finding, frame: int) -> str:
    """The frame's number, in the numbering of its own file when two clips are compared."""
    if f.kind == "join" and "frame_b" in f.details and frame >= f.end_frame:
        frame += int(f.details["frame_b"]) - f.end_frame
    return f"frame {frame}"


def frame_words(f: Finding, frame: int) -> str:
    """A frame's name inside a sentence. Two files both have a frame 0, so the side is said as well."""
    return (f"{role(f, frame).lower()} " if "frame_b" in f.details else "") + frame_name(f, frame)


def compared_pair(report: Report, f: Finding, available: Mapping[int, Any]) -> tuple[int, int] | None:
    """The two frames whose difference shows the finding best."""
    frames = [i for i in evidence(report, f) if i in available]
    if len(frames) < 2:
        return None
    if f.kind == "drift":
        return frames[0], frames[-1]
    if f.kind == "join" and f.start_frame in frames and f.end_frame in frames and f.start_frame != f.end_frame:
        return f.start_frame, f.end_frame
    during = [i for i in frames if role(f, i) == "During"]
    if f.kind == "hold" and len(during) > 1:
        return during[0], during[-1]
    # The two neighbours that differ most: for flicker that is a bright frame and a dark one. Pairs that lie
    # further apart in time are skipped, because they would mostly show movement.
    pairs = list(zip(frames, frames[1:]))
    pairs = [p for p in pairs if role(f, p[1]) != "After"] or pairs
    closest = min(b - a for a, b in pairs)
    pairs = [p for p in pairs if p[1] - p[0] <= 3 * closest]
    if any(available[i] is None or np.shape(available[i]) != np.shape(available[frames[0]]) for i in frames):
        return pairs[0]
    return max(pairs, key=lambda p: float(np.mean(np.abs(_part(available[p[0]], f) - _part(available[p[1]], f)))))


def _part(image: np.ndarray, f: Finding) -> np.ndarray:
    """The finding's own area, thinned out, as numbers that can be subtracted."""
    h, w = image.shape[:2]
    x, y, rw, rh = f.region or (0, 0, 1, 1)
    part = image[int(y * h):max(int(y * h) + 1, int((y + rh) * h)), int(x * w):max(int(x * w) + 1, int((x + rw) * w))]
    return part[::2, ::2].astype(np.float32)


def render_text(report: Report, most: int = 20) -> str:
    """A short plain-text report, for terminals, nodes and AI agents."""
    lines = [f"{report.verdict}  {display_name(report.source)}", MEANING[report.verdict], _facts(report), ""]
    shown = by_importance(report)[:most]
    for n, f in shown:
        lines.append(f"{n}. {LEVEL_NAMES.get(f.level, f.level).upper()} {KIND_NAMES.get(f.kind, f.kind).lower()}, "
                     f"{span(f.start_time, f.end_time)}, {frame_span(f.start_frame, f.end_frame)}")
        lines.append(f"   {_clean(f.message)} {measured_words(f)}".rstrip())
    if len(report.findings) > most:
        lines.append(f"   ... and {len(report.findings) - most} more.")
    if not report.findings:
        lines.append("No findings.")
    if report.lookalikes:
        lines += ["", "Seen, but not a fault:"]
        lines += [f"- {LOOKALIKE_NAMES.get(x.kind, x.kind)}, {span(x.start_time, x.end_time)}: {_clean(x.message)}"
                  for x in report.lookalikes[:most]]
        if len(report.lookalikes) > most:
            lines.append(f"- ... and {len(report.lookalikes) - most} more.")
    lines += ["", "Not measured:"] + [f"- {_clean(x)}" for x in report.not_measured] + [f"- {NEVER_MEASURED}"]
    return "\n".join(lines) + "\n"


def _facts(report: Report) -> str:
    facts = [f"{report.width} x {report.height}"] if report.width else []
    facts += [f"{number(report.fps)} fps", f"{number(report.duration)} s", f"{report.frames} frames"]
    if report.shots:
        facts.append(f"{len(report.shots)} shot{'s' if len(report.shots) != 1 else ''}")
    return ", ".join(facts)


# ---------------------------------------------------------------- pictures

def difference(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
    """How far two frames differ, made bright enough to see. Black means no change.

    Returns the picture and how many times it was boosted.
    """
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.float32)
    top = float(np.percentile(d.max(axis=2), 99.5)) if d.size else 0.0
    # Frames that are nearly the same get little boost. More would only show the noise of compression.
    gain = 4 if _nearly_same(d) else 32
    while gain > 1 and top * gain > 230:
        gain //= 2
    return np.clip(d * gain, 0, 255).astype(np.uint8), gain


def _nearly_same(d: np.ndarray) -> bool:
    """Less than a quarter of one step in 255, on average."""
    return not d.size or float(d.mean()) < 0.25


def boost_words(gain: int) -> str:
    return f"{gain} times brighter" if gain > 1 else "not made brighter"


def difference_words(both: str, picture: np.ndarray, gain: int) -> str:
    """What the difference picture shows. ``both`` names the two frames."""
    if not picture.any():
        return f"{both.capitalize()} are identical, so the difference is black."
    if _nearly_same(picture / gain):
        return (f"{both.capitalize()} are almost identical. The little that is left is shown {gain} times "
                "brighter.")
    shown = f"made {gain} times brighter" if gain > 1 else "strong enough to show as it is"
    return (f"The difference between {both} is {shown}. Black means no change. Movement also shows up, mostly "
            "along edges.")


def resize(rgb: np.ndarray, width: int, enlarge: bool = False) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w == width or (w < width and not enlarge):
        return rgb
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    size = (max(2, width), max(2, round(h * width / w)))
    how = "AREA" if w > width else "BICUBIC"
    return frame.reformat(width=size[0], height=size[1], format="rgb24", interpolation=how).to_ndarray()


def jpeg(rgb: np.ndarray, quality: int = 4) -> bytes:
    """JPEG bytes through PyAV, so no extra image package is needed. Quality runs from 2 (best) to 31."""
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    # JPEG always means full-range BT.601. FFmpeg's default would be limited range and shift every colour.
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
        format="yuvj444p", dst_colorspace="ITU601", dst_color_range="JPEG")
    frame.pts = 0
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height, codec.pix_fmt = w, h, "yuvj444p"
    codec.time_base = Fraction(1, 25)
    codec.thread_count = 1  # starting threads takes longer than one small picture
    codec.options = {"qmin": str(quality), "qmax": str(quality)}
    return b"".join(bytes(p) for p in [*codec.encode(frame), *codec.encode(None)])


def crop_box(region, width: int, height: int, room: float = 0.6) -> tuple[int, int, int, int] | None:
    """Pixel box around a small region with some room on each side. None when a close-up adds nothing."""
    if not region:
        return None
    x, y, w, h = (min(1.0, max(0.0, float(v))) for v in region)
    if w <= 0 or h <= 0 or w * h > 0.3:
        return None
    # Never closer than a fifth of the frame: below that there is only blur to see.
    cw, ch = min(1.0, max(w * (1 + room), 0.2)), min(1.0, max(h * (1 + room), 0.2))
    side = max(cw, ch)  # keeps the shape of the frame
    cx, cy = x + w / 2, y + h / 2
    left, top = min(max(0.0, cx - side / 2), 1 - side), min(max(0.0, cy - side / 2), 1 - side)
    x0, y0 = int(left * width), int(top * height)
    return x0, y0, max(x0 + 2, min(width, round((left + side) * width))), max(
        y0 + 2, min(height, round((top + side) * height)))


# ---------------------------------------------------------------- files

def _plain(value: Any) -> Any:
    """Values JSON can hold: numpy numbers become numbers, and nan or infinity becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)


def to_json(report: Report) -> str:
    data = {**report.to_dict(), "source": display_name(report.source)}  # no private folders in a shared file
    return json.dumps(_plain(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_json(report: Report, path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(to_json(report))


def write_html(report: Report, path, frames: Mapping[int, np.ndarray] | None = None) -> None:
    """Write one self-contained HTML file. ``frames`` maps frame numbers to RGB uint8 pictures."""
    page = render_html(report, frames)
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(page)


# ---------------------------------------------------------------- HTML

def _e(text: Any) -> str:
    return html.escape(_clean(text), quote=True)


def _data(rgb: np.ndarray, quality: int = 4) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(rgb, quality)).decode("ascii")


def _pack(items: list[tuple[float, float, float]], pixels: float, most: int = 4) -> list[int]:
    """Put marks on as few lines as possible without overlaps. Items are start %, end %, label pixels.

    Marks that do not fit share one more line, where their labels are hidden. They are marked with -1.
    """
    lines: list[float] = []
    out = []
    for start, end, label in items:
        end = max(end, start + 100 * 4 / pixels) + 100 * label / pixels
        for i, taken in enumerate(lines):
            if start >= taken:
                break
        else:
            i = len(lines)
            if i == most:
                out.append(-1)
                continue
            lines.append(0.0)
        lines[i] = end + 100 * 4 / pixels
        out.append(i)
    return out


def _lane(name: str, marks: list[dict[str, Any]], duration: float) -> str:
    """One row of the timeline. A mark has start, end, label, css, and href for findings."""
    if not marks:
        return ""
    marks = sorted(marks, key=lambda m: m["start"])
    items, placed = [], []
    for m in marks:
        a = min(100.0, max(0.0, 100 * m["start"] / duration))
        b = min(100.0, max(a, 100 * m["end"] / duration))
        label = 8 + 7.5 * len(m["label"])
        inside = (b - a) * 3 >= label  # fits on a 300 pixel wide phone timeline too
        side = "in" if inside else ("right" if b * 3 + label <= 300 else "left")
        reach = label if side == "right" else 0
        start = a if side != "left" else max(0.0, a - label / 3)
        items.append((start, b, reach))
        placed.append((a, b, side))
    wide, slim = _pack(items, 860), _pack(items, 300)
    rw, rs = (max(x) + 1 + (-1 in x) for x in (wide, slim))
    out = []
    for m, (a, b, side), w, s in zip(marks, placed, wide, slim):
        css = f"mark {m['css']} {side}" + (" crowd-w" if w < 0 else "") + (" crowd-s" if s < 0 else "")
        style = f"left:{a:.2f}%;width:{b - a:.2f}%;--w:{w if w >= 0 else rw - 1};--s:{s if s >= 0 else rs - 1}"
        inner = f'<i></i><b aria-hidden="true">{_e(m["label"])}</b><span class="vh">{_e(m["words"])}</span>'
        body = f'<a href="{m["href"]}" title="{_e(m["words"])}">{inner}</a>' if m.get("href") else (
            f'<span title="{_e(m["words"])}">{inner}</span>')
        out.append(f'<li class="{css}" style="{style}">{body}</li>')
    return f'<div class="row"><h3>{_e(name)}</h3><ol class="lane" style="--rw:{rw};--rs:{rs}">{"".join(out)}</ol></div>'


def _ticks(duration: float) -> str:
    step = next((s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)
                 if duration / s <= 5.01), duration / 4)
    out = []
    for k in range(int(duration / step + 1e-6) + 1):
        t = k * step
        text = timecode(t)
        text = text[:-4] if step >= 1 else text.rstrip("0")
        at = 100 * t / duration
        css = ' class="first"' if k == 0 else (' class="last"' if at > 94 else "")
        out.append(f'<li{css} style="left:{at:.2f}%">{text}</li>')
    return f'<div class="row axis" aria-hidden="true"><h3>Time</h3><ol class="lane">{"".join(out)}</ol></div>'


def _timeline(report: Report, frames: Mapping[int, np.ndarray]) -> str:
    duration = report.duration or max(
        [x.end_time for x in (*report.shots, *report.findings, *report.lookalikes)], default=0.0)
    if duration <= 0:
        return ""
    rows = []
    spots = [min(report.frames - 1, int((k + 0.5) * report.frames / STRIP)) for k in range(STRIP)]
    if report.frames >= STRIP and all(i in frames for i in spots):
        cells = "".join(f'<img src="{_data(resize(frames[i], 160), 6)}" alt="">' for i in spots)
        rows.append(f'<div class="row strip" aria-hidden="true"><h3>Clip</h3><div>{cells}</div></div>')
    if report.shots:
        cells = "".join(
            f'<li style="left:{100 * s.start_time / duration:.2f}%;width:'
            f'{100 * max(0.0, s.end_time - s.start_time) / duration:.2f}%"><span class="vh">Shot </span>'
            f'<b>{s.index + 1 if report.shots[0].index == 0 else s.index}</b>'
            f'<span class="vh">, {span(s.start_time, s.end_time)}</span></li>' for s in report.shots)
        rows.append(f'<div class="row shots"><h3>Shots</h3><ol class="lane">{cells}</ol></div>')
    for kind in dict.fromkeys([*KIND_NAMES, *(f.kind for f in report.findings)]):
        rows.append(_lane(KIND_NAMES.get(kind, kind), [
            {"start": f.start_time, "end": f.end_time, "label": str(n), "css": f.level, "href": f"#finding-{n}",
             "words": f"Finding {n}, {LEVEL_NAMES.get(f.level, f.level)}, {span(f.start_time, f.end_time)}"}
            for n, f in numbered(report) if f.kind == kind], duration))
    rows.append(_lane("Not a fault", [
        {"start": x.start_time, "end": x.end_time, "label": LOOKALIKE_NAMES.get(x.kind, x.kind), "css": "fine",
         "words": f"{LOOKALIKE_NAMES.get(x.kind, x.kind)}, {span(x.start_time, x.end_time)}"}
        for x in report.lookalikes], duration))
    rows.append(_ticks(duration))
    levels = [v for v in (FAIL, REVIEW, NOTE) if any(f.level == v for f in report.findings)]
    key = "".join(f'<li class="{v}"><i></i>{LEVEL_NAMES[v]}</li>' for v in levels)
    key += '<li class="fine"><i></i>Not a fault</li>' if report.lookalikes else ""
    return ('<section aria-labelledby="h-time"><h2 id="h-time">Timeline</h2><div class="timeline">'
            + "".join(rows) + "</div>" + (f'<ul class="key" aria-label="Key">{key}</ul>' if key else "") + "</section>")


def _figure(rgb: np.ndarray, width: int, title: str, detail: str, alt: str) -> str:
    return (f'<figure><img src="{_data(resize(rgb, width))}" alt="{_e(alt)}">'
            f'<figcaption><b>{_e(title)}</b> <span>{_e(detail)}</span></figcaption></figure>')


def _pictures(n: int, f: Finding, frames: Mapping[int, np.ndarray], report: Report) -> tuple[str, str]:
    """The proof for one finding: where it is in the frame, and the frames with a compare view."""
    shown = [i for i in evidence(report, f) if i in frames]
    if not shown:
        return "", '<p class="quiet">No pictures were given for this finding.</p>'
    height, width = frames[shown[0]].shape[:2]
    crop = crop_box(f.region, width, height)
    where = ""
    if crop:
        x, y, w, h = (100 * float(v) for v in f.region)
        middle = next((i for i in shown if role(f, i) == "During"), shown[0])
        where = (f'<div class="where"><img src="{_data(resize(frames[middle], 320))}" alt="Whole picture, {frame_name(f, middle)}, with '
                 f'the area outlined"><i style="left:{x:.2f}%;top:{y:.2f}%;width:{w:.2f}%;height:{h:.2f}%"></i></div>'
                 '<p class="quiet">The pictures show the outlined area.</p>')

    def view(i: int) -> np.ndarray:
        return frames[i] if crop is None else frames[i][crop[1]:crop[3], crop[0]:crop[2]]

    kind = "Close-up" if crop else "Whole frame"
    film = "".join(_figure(view(i), 320, role(f, i), frame_name(f, i), f"{kind}, {role(f, i).lower()}, {frame_name(f, i)}")
                   for i in shown)
    out = f'<div class="film" style="--n:{max(3, len(shown))}">{film}</div>'
    pair = compared_pair(report, f, frames)
    if not pair or view(pair[0]).shape != view(pair[1]).shape:
        return where, out
    a, b = pair
    picture, gain = difference(view(a), view(b))
    one, two = (frame_words(f, i) for i in pair)
    both = f"{one} and {two}"
    views = [(one.capitalize(), view(a), f"{kind}, {one}"), (two.capitalize(), view(b), f"{kind}, {two}"),
             ("Difference", picture, f"Difference between {both}"
              + (f", {boost_words(gain)}" if picture.any() else ": all black, they are identical"))]
    # Radio buttons and CSS only. Arrow keys switch the picture in place, which shows small changes best.
    # It never switches on its own: automatic flashing can harm people with photosensitive epilepsy.
    radios = "".join(
        f'<input type="radio" name="view-{n}" id="view-{n}-{k}" class="vh"{" checked" if k == 2 else ""}>'
        f'<label for="view-{n}-{k}">{label}</label>' for k, (label, _, _) in enumerate(views))
    images = "".join(f'<img src="{_data(resize(v, 640))}" alt="{_e(alt)}">' for _, v, alt in views)
    words = difference_words(both, picture, gain)
    return where, out + (f'<fieldset class="compare"><legend>Compare {both}</legend>{radios}'
                         f'<div class="views">{images}</div><p class="quiet">{words} Switch between the two frames '
                         "to see the change in place. The arrow keys work too.</p></fieldset>")


def _meter(f: Finding) -> str:
    measured, limit = float(f.measured), float(f.limit)
    if not (math.isfinite(measured) and math.isfinite(limit)) or measured < 0 or limit <= 0:
        return ""
    top = max(measured, limit) * 1.02
    return (f'<div class="meter" aria-hidden="true"><i style="width:{100 * measured / top:.1f}%"></i>'
            f'<u style="left:{100 * limit / top:.1f}%"></u></div>')


def _finding(n: int, f: Finding, frames: Mapping[int, np.ndarray], report: Report, pictured: bool) -> str:
    shots = f", shot {f.shot + 1 if report.shots and report.shots[0].index == 0 else f.shot}" if len(
        report.shots) > 1 else ""
    where, pictures = _pictures(n, f, frames, report) if pictured else (
        "", f'<p class="quiet">Pictures are shown for the first {MAX_PICTURED} findings only.</p>')
    level = f.level if f.level in LEVEL_NAMES else NOTE
    words = measured_words(f)
    measure = f'<div class="measure">{_meter(f)}<p>{_e(words)}</p></div>' if words else ""
    return (f'<article id="finding-{n}" class="{level}" tabindex="-1" aria-labelledby="h-{n}">'
            f'<header><p class="level">{LEVEL_NAMES[level]}</p>'
            f'<h3 id="h-{n}"><span>{n}</span> {_e(KIND_NAMES.get(f.kind, f.kind))}</h3>'
            f'<p class="when"><b>{span(f.start_time, f.end_time)}</b><br>'
            f'{_e(frame_span(f.start_frame, f.end_frame).capitalize() + shots)}</p>{where}</header>'
            f'<div class="body"><p class="message">{_e(f.message)}</p>'
            f'{measure}{pictures}</div></article>')


def _lookalikes(items: list[Lookalike]) -> str:
    if not items:
        return "<p>No cuts, fades, flashes, frame rhythms or still shots were found.</p>"
    return "<ul class='fine-list'>" + "".join(
        f"<li><b>{_e(LOOKALIKE_NAMES.get(x.kind, x.kind))}</b><span>{span(x.start_time, x.end_time)}, "
        f"{frame_span(x.start_frame, x.end_frame)}</span><p>{_e(x.message)}</p></li>" for x in items) + "</ul>"


def _pairs(data: Mapping[str, Any]) -> str:
    def words(v: Any) -> str:
        v = _plain(v)
        if v is None:
            return "not set"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, (int, float)):
            return number(v)
        return "none" if v in ([], {}, "") else json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
    return "".join(f"<div><dt>{_e(str(k).replace('_', ' '))}</dt><dd>{_e(words(v))}</dd></div>"
                   for k, v in data.items())


def render_html(report: Report, frames: Mapping[int, np.ndarray] | None = None) -> str:
    frames = {int(k): v for k, v in (frames or {}).items()}
    name, verdict = display_name(report.source), report.verdict
    order = by_importance(report)
    pictured = {n for n, _ in order[:MAX_PICTURED]}
    findings = "".join(_finding(n, f, frames, report, n in pictured) for n, f in order)
    missed = "".join(f"<li>{_e(x)}</li>" for x in (*report.not_measured, NEVER_MEASURED))
    media = _pairs(report.media)
    # The page may load nothing and run nothing, whatever ends up in a name or message.
    policy = "default-src 'none'; img-src data:; style-src 'unsafe-inline'"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<title>{verdict}: {_e(name)} - flickerlint</title>
<style>{_STYLE}</style>
</head>
<body class="{verdict.lower()}">
<a class="skip" href="#h-find">Skip to the findings</a>
<header class="top"><div class="page">
<h1><span class="verdict">{verdict}</span><span class="vh">: </span><bdi>{_e(name)}</bdi></h1>
<p class="meaning">{MEANING[verdict]}</p>
<p class="facts">{_e(_facts(report))}</p>
</div></header>
<main class="page">
{_timeline(report, frames)}
<section aria-labelledby="h-find"><h2 id="h-find" tabindex="-1">Findings <span>{_e(summary_line(report))}</span></h2>
{findings or '<p>No limit was crossed in the parts measured.</p>'}
</section>
<section class="split" aria-labelledby="h-fine"><h2 id="h-fine">Seen, but not a fault</h2>
<div>{_lookalikes(report.lookalikes)}</div></section>
<section class="split" aria-labelledby="h-not"><h2 id="h-not">Not measured</h2>
<ul>{missed}</ul></section>
<section class="split" aria-labelledby="h-set"><h2 id="h-set">Settings</h2>
<div><details><summary>Limits used for this check</summary><dl>{_pairs(report.settings)}</dl></details>
{f'<details><summary>About the file</summary><dl>{media}</dl></details>' if media else ''}</div></section>
</main>
<footer class="page"><p>Made by flickerlint {_e(report.version)}. Frames are counted from 0.</p></footer>
</body>
</html>
"""


# Greys are strictly neutral so that the page does not tint how the pictures look.
_STYLE = """
:root{color-scheme:light dark;--bg:#f1f1f1;--ink:#161616;--soft:#565656;--line:#c9c9c9;--mat:#dcdcdc;
--fail:#b4231c;--review:#8a5700;--note:#505050;--fine:#6b6b6b;--band:#1c6b3a;--on:#fff}
body.review{--band:#f0b323;--on:#161616}body.fail{--band:#b4231c}
@media(prefers-color-scheme:dark){:root{--bg:#181818;--ink:#ededed;--soft:#adadad;--line:#3d3d3d;--mat:#262626;
--fail:#ff7a6e;--review:#f0b323;--note:#b4b4b4;--fine:#9a9a9a}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:1rem/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
overflow-wrap:anywhere}
.page{max-width:70rem;margin:0 auto;padding:0 clamp(1rem,4vw,2.5rem)}
h1,h2,h3,h4,p,ol,ul,dl,dd,figure{margin:0;padding:0}ol,ul{list-style:none}
a{color:inherit}
:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
article:focus,h2:focus{outline:0}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.skip{position:absolute;left:-999px}.skip:focus{left:1rem;top:1rem;background:var(--bg);color:var(--ink);padding:.5rem 1rem;z-index:2}
.top{background:var(--band);color:var(--on);padding:clamp(1.25rem,3vw,2rem) 0}
h1{font-size:clamp(1.25rem,3vw,1.75rem);line-height:1.2;font-weight:650}
h1 bdi{display:block}
.verdict{display:block;font-size:clamp(4.75rem,15vw,9rem);line-height:.8;font-weight:800;letter-spacing:-.05em;
margin:.05em 0 .16em -.05em}
.meaning{font-size:1.125rem;max-width:42rem;margin-top:.375rem}
.facts{font-size:.9375rem;margin-top:.5rem;font-variant-numeric:tabular-nums}
section{padding:2.25rem 0;border-bottom:1px solid var(--line)}section:last-child{border:0}
h2{font-size:1.375rem;line-height:1.25;font-weight:700;margin-bottom:1rem}
h2 span{font-weight:400;color:var(--soft);margin-left:.35em}
.quiet{color:var(--soft);font-size:.875rem;margin-top:.625rem}

.row{display:grid;grid-template-columns:7.5rem 1fr;align-items:start;margin-bottom:.375rem}
.row h3{font-size:.875rem;font-weight:400;line-height:1.75rem;color:var(--soft)}
.strip div{display:grid;grid-template-columns:repeat(10,1fr);height:4rem}
.strip img{width:100%;height:4rem;object-fit:cover;display:block}
.lane{position:relative;height:calc(var(--rw,1)*1.75rem);background:var(--mat)}
.shots .lane{background:none}
.shots li{position:absolute;top:0;height:1.75rem;border-left:2px solid var(--bg);background:var(--line);
font-size:.875rem;line-height:1.75rem;padding-left:.375rem;overflow:hidden}
.mark{position:absolute;top:calc(var(--w)*1.75rem);height:1.75rem}
.mark>*{display:block;position:relative;height:100%;text-decoration:none;color:var(--ink)}
.mark i,.key i{display:block;height:1.125rem;min-width:4px;background:var(--c);position:relative;top:.3125rem}
.mark b{position:absolute;top:0;line-height:1.75rem;font-size:.875rem;font-weight:700;padding:0 4px;white-space:nowrap;min-width:1.5rem}
.right b{left:max(100%,4px)}.left b{right:100%;text-align:right}
.in b{left:.25rem;top:.3125rem;line-height:1.125rem;background:var(--bg);min-width:0;margin-top:2px;line-height:.875rem}
.mark a:hover b{text-decoration:underline}
li.fail{--c:var(--fail)}li.review{--c:var(--review)}li.note{--c:var(--note)}li.fine{--c:var(--fine)}
.review i{background:repeating-linear-gradient(135deg,var(--c) 0 4px,var(--mat) 4px 7px);border:1px solid var(--c)}
.note i,.fine i{background:none;border:2px solid var(--c)}
.fine i{border-width:0 0 2px;height:.625rem;border-left:2px solid var(--c)}
.fine b{font-weight:400;color:var(--soft)}.fine.in b{top:-.0625rem;background:none}
.axis .lane{background:none;height:1.25rem;border-top:1px solid var(--soft)}
.axis li{position:absolute;white-space:nowrap;font-size:.8125rem;color:var(--soft);transform:translateX(-50%);font-variant-numeric:tabular-nums;
line-height:1.25rem}
.axis .first{transform:none}.axis .last{transform:translateX(-100%);left:100%!important}
.key{display:flex;flex-wrap:wrap;gap:.25rem 1.5rem;margin:.75rem 0 0 7.5rem;font-size:.875rem;color:var(--soft)}
.key li{display:flex;gap:.5rem;align-items:center}.key i{top:0;width:1.5rem;height:.875rem}

article{display:grid;grid-template-columns:11rem 1fr;gap:0 2rem;padding:1.75rem 0;border-top:1px solid var(--line);scroll-margin-top:.5rem}
h2+article{border-top:0;padding-top:.5rem}
article.fail{--c:var(--fail)}article.review{--c:var(--review)}article.note{--c:var(--note)}
.level{color:var(--c);font-weight:700}
article h3{font-size:1.375rem;line-height:1.2;font-weight:700}
.when{font-size:.9375rem;color:var(--soft);margin-top:.5rem;font-variant-numeric:tabular-nums}.when b{color:var(--ink)}
.body{min-width:0}
.message{font-size:1.125rem;line-height:1.45;max-width:44rem}
.measure{margin:.75rem 0 1.125rem;max-width:44rem}
.meter{position:relative;height:.5rem;background:var(--mat);margin-bottom:.375rem}
.meter i{display:block;height:100%;background:var(--c)}
.meter u{position:absolute;top:-.25rem;bottom:-.25rem;width:3px;margin-left:-1px;background:var(--ink);box-shadow:0 0 0 1px var(--bg)}
.film{display:grid;grid-template-columns:repeat(var(--n),1fr);gap:.375rem}
img{display:block;width:100%;height:auto;background:var(--mat)}
figcaption{background:#000;color:#fff;font-size:.8125rem;line-height:1.35;padding:.25rem .5rem;font-variant-numeric:tabular-nums}
figcaption b{margin-right:.25em}figcaption span{color:#d0d0d0}
.where{position:relative;margin-top:1rem}.where i{position:absolute;outline:2px solid #fff;box-shadow:0 0 0 4px #000}
.compare{border:0;margin:1.25rem 0 0;padding:0;min-width:0;display:grid;grid-template-columns:repeat(3,auto) 1fr;column-gap:0}
legend{padding:0;font-weight:650;margin-bottom:.375rem}
.compare label{padding:.5rem 1rem;min-height:2.75rem;display:flex;align-items:center;cursor:pointer;background:var(--mat);
border-right:2px solid var(--bg);font-size:.9375rem;font-variant-numeric:tabular-nums}
.compare input:checked+label{background:var(--ink);color:var(--bg);font-weight:650}
.compare input:focus-visible+label{outline:3px solid var(--ink);outline-offset:2px;z-index:1}
.views{grid-column:1/-1;max-width:40rem}.views img{display:none}
input:nth-of-type(1):checked~.views img:nth-child(1),input:nth-of-type(2):checked~.views img:nth-child(2),
input:nth-of-type(3):checked~.views img:nth-child(3){display:block}
.compare p{grid-column:1/-1;max-width:40rem}

.split{display:grid;grid-template-columns:11rem 1fr;gap:.75rem 2rem}
.split h2{margin:0;font-size:1.125rem}.split>*{min-width:0}
.split ul{list-style:disc;padding-left:1.125rem}.split li+li{margin-top:.375rem}
.split .fine-list{list-style:none;padding:0}
.fine-list li{display:grid;grid-template-columns:9rem 1fr;gap:0 1.5rem}.split .fine-list li+li{margin-top:1rem}
.fine-list b{font-weight:650;grid-row:span 2}.fine-list span{font-size:.9375rem;color:var(--soft);font-variant-numeric:tabular-nums}
.fine-list p{grid-column:2}
summary{cursor:pointer;padding:.375rem 0;font-weight:650;min-height:2.25rem}
dl{columns:2;column-gap:2.5rem;padding:.25rem 0 1rem;font-size:.9375rem}
dl div{display:flex;justify-content:space-between;gap:1rem;border-bottom:1px solid var(--line);padding:.25rem 0;break-inside:avoid}
dt{color:var(--soft)}dd{text-align:right;font-variant-numeric:tabular-nums}
footer{padding-top:1.25rem!important;padding-bottom:3rem!important;color:var(--soft);font-size:.875rem}

@media(max-width:44rem){
.row,article,.split{grid-template-columns:1fr}
.row{margin-bottom:.5rem}.row h3{line-height:1.5rem}
.strip div{grid-template-columns:repeat(5,1fr);height:3rem}.strip img{height:3rem}.strip img:nth-child(odd){display:none}
.lane{height:calc(var(--rs,1)*1.75rem)}.mark{top:calc(var(--s)*1.75rem)}
.key{margin-left:0}
article header{margin-bottom:.75rem}
.film{grid-template-columns:1fr 1fr}
section{padding:1.75rem 0}
.fine-list li{display:block}
dl{columns:1}.compare{grid-template-columns:1fr 1fr 1fr}.compare label{padding:.5rem;justify-content:center;text-align:center}
.where{max-width:14rem}
.crowd-s b{display:none}}
@media(min-width:44.01rem){.crowd-w b{display:none}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media(forced-colors:active){.mark i,.meter,.key i{border:1px solid CanvasText}.meter i{background:Highlight;forced-color-adjust:none}}
@media print{article,figure,.row,.compare{break-inside:avoid}body{--bg:#fff}
.top{-webkit-print-color-adjust:exact;print-color-adjust:exact}.mark i,.meter i{print-color-adjust:exact}}
"""
