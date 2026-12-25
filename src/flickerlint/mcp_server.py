"""MCP server, so an AI agent can check clips and look at the evidence.

Start it with ``flickerlint mcp``. It needs the extra package: see the README.
The three tools only read. They open the paths they are given and write nothing.
"""

from __future__ import annotations

import base64
import os
import re
import sys
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import av

from . import engine, report as out
from .model import Finding, Report
from .settings import Settings
from .video import IMAGE_FPS, IMAGE_TYPES, ReadError, _ONLY_VIDEO_FILES, read_frames

try:  # Version 2 of the MCP package. Version 1 has no MCPServer.
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp_types import CallToolResult, ImageContent, TextContent, ToolAnnotations
    from pydantic import Field
except ImportError:
    MCPServer = None

MISSING = (
    'The MCP server needs one more package: pip install "flickerlint[mcp] @ git+https://github.com/darkboy158/flickerlint"\n'
    "It needs Python 3.11 or later and version 2.4 or later of the mcp package."
)
INSTRUCTIONS = (
    "flickerlint measures faults over time in a video file: flicker, held or repeated frames, brightness and "
    "colour drift, and bad joins. Use it on a clip that was just generated, extended, interpolated or upscaled, "
    "because these faults do not show in single frames. PASS means no limit was crossed in the parts measured. "
    "It does not mean the video is good: hands, faces, text, sound and prompt match are never checked."
)
MAX_LISTED = 20
IMAGE_WIDTH = 512
#: A check cannot be stopped half way, so a long video would block the next request.
MAX_MINUTES = 5


@dataclass
class Item:
    number: int
    kind: str
    level: str
    start: str
    end: str
    start_frame: int
    end_frame: int
    measured: str
    limit: str
    message: str
    #: x, y, width, height as fractions of the frame, or None for the whole frame.
    region: list[float] | None


@dataclass
class Result:
    verdict: str
    meaning: str
    file: str
    width: int
    height: int
    fps: float
    frames: int
    seconds: float
    shots: int
    findings: list[Item]
    findings_not_listed: int
    seen_but_not_a_fault: list[str]
    not_measured: list[str]


# One check at a time: decoding already uses every core, and it keeps memory low.
_lock = threading.Lock()
_done: OrderedDict[str, tuple[tuple, Report]] = OrderedDict()


def _state(path: Path) -> tuple:
    """Changes when the file, or an image in the folder, changes."""
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    return tuple((f.name, s.st_size, s.st_mtime_ns) for f in files for s in [f.stat()])


def _minutes(path: Path) -> float:
    """Length that the file states, or 0 if it states none or cannot be opened (the check explains that)."""
    if path.is_dir():
        return sum(f.suffix.lower() in IMAGE_TYPES for f in path.iterdir()) / IMAGE_FPS / 60
    try:
        with av.open(str(path), container_options=_ONLY_VIDEO_FILES) as box:
            return (box.duration or 0) / av.time_base / 60
    except (av.FFmpegError, OSError, ValueError):
        return 0.0


def _leaves_computer(path: str) -> bool:
    """True for \\\\server\\share in all its spellings, such as \\\\?\\UNC\\server and \\??\\UNC\\server."""
    if os.name == "nt":  # No list of spellings is complete, so nothing that starts with a slash is opened.
        return re.match(r"\s*[\\/]", path) is not None
    return re.match(r"\s*[\\/]{2}", path) is not None


def _local(path: str) -> Path:
    # Opening \\server\share can make Windows send login data to that server, so not even exists() may run.
    p = Path(path)
    if not _leaves_computer(path):
        p = p.expanduser()
    if _leaves_computer(path) or _leaves_computer(str(p)):
        raise ToolError("Network paths are not opened. Copy the file to this computer and give its full local path"
                        + (", starting with the drive letter." if os.name == "nt" else "."))
    if not p.exists():
        raise ToolError(f"There is no file or folder at {path}. Give the full path of a local file.")
    if p.is_file():
        with open(p, "rb") as f:
            head = f.read(512).lstrip(b"\xef\xbb\xbf \t\r\n").lower()
        # A playlist would make FFmpeg open other files or addresses that nobody gave us.
        if head.startswith((b"#extm3u", b"ffconcat", b"[playlist]", b"<mpd", b"<?xml", b"v=0")):
            raise ToolError(f"{p.name} is a playlist or text file, not a video. Give the video file itself.")
    if (length := _minutes(p)) > MAX_MINUTES:
        raise ToolError(f"{p.name} is {length:.0f} minutes long. This server checks clips up to {MAX_MINUTES} minutes. "
                        "Cut it into shots, or use the command line: flickerlint check.")
    return p


def _run(what, *args, **more):
    try:
        return what(*args, **more)
    except (ReadError, ValueError) as problem:  # both carry one plain sentence
        raise ToolError(str(problem)) from None


def _structured(report: Report) -> dict:
    listed = out.by_importance(report)[:MAX_LISTED]
    return asdict(Result(
        verdict=report.verdict, meaning=out.MEANING[report.verdict], file=out.display_name(report.source),
        width=report.width, height=report.height, fps=round(report.fps, 3), frames=report.frames,
        seconds=round(report.duration, 3), shots=len(report.shots),
        findings=[Item(
            number=n, kind=f.kind, level=f.level, start=out.timecode(f.start_time), end=out.timecode(f.end_time),
            start_frame=f.start_frame, end_frame=f.end_frame, measured=out.quantity(f.measured, f.unit),
            limit=out.quantity(f.limit, f.unit), message=f.message,
            region=[round(float(v), 3) for v in f.region] if f.region else None) for n, f in listed],
        findings_not_listed=len(report.findings) - len(listed),
        seen_but_not_a_fault=[f"{x.kind}, {out.span(x.start_time, x.end_time)}: {x.message}"
                              for x in report.lookalikes[:MAX_LISTED]],
        not_measured=[*report.not_measured, out.NEVER_MEASURED]))


def _answer(report: Report, hint: str = "", extra: list | None = None) -> CallToolResult:
    text = out.render_text(report, MAX_LISTED) + (f"\n{hint}\n" if hint else "")
    return CallToolResult(content=[TextContent(type="text", text=text), *(extra or [])],
                          structured_content=_structured(report))


def _picture(rgb, enlarge: bool = False) -> ImageContent:
    small = out.resize(rgb, IMAGE_WIDTH, enlarge)
    return ImageContent(type="image", data=base64.b64encode(out.jpeg(small)).decode("ascii"), mime_type="image/jpeg")


def _pictures(report: Report, f: Finding, frames: dict) -> list:
    """Labelled pictures: where it is, the frames in order, and the boosted difference."""
    shown = [i for i in out.evidence(report, f) if i in frames]
    if not shown:
        return [TextContent(type="text", text="The frames of this finding could not be read.")]
    height, width = frames[shown[0]].shape[:2]
    crop = out.crop_box(f.region, width, height)
    parts = []

    def add(label, rgb):
        parts.extend([TextContent(type="text", text=label), _picture(rgb, enlarge=crop is not None)])

    def view(i):
        return frames[i] if crop is None else frames[i][crop[1]:crop[3], crop[0]:crop[2]]

    if crop:
        middle = next((i for i in shown if out.role(f, i) == "During"), shown[0])
        add(f"Whole picture, {out.frame_name(f, middle)}. The next pictures are close-ups of x {crop[0] / width:.0%} to "
            f"{crop[2] / width:.0%}, y {crop[1] / height:.0%} to {crop[3] / height:.0%}.", frames[middle])
    for i in shown:
        add(f"{out.role(f, i)}: {out.frame_name(f, i)}", view(i))
    pair = out.compared_pair(report, f, frames)
    if pair and view(pair[0]).shape == view(pair[1]).shape:
        picture, gain = out.difference(view(pair[0]), view(pair[1]))
        both = " and ".join(out.frame_words(f, i) for i in pair)
        add("Difference. " + out.difference_words(both, picture, gain), picture)
    return parts


def check_clip(
    path: Annotated[str, Field(description="Full path of one local video file, or of a folder of numbered images.")],
    ignore: Annotated[list[list[float]] | None, Field(
        description="Time ranges in seconds that are meant to flash or stop, for example [[2.0, 2.5]].")] = None,
    max_drift: Annotated[float | None, Field(
        gt=0, description="Fail if brightness, contrast or colour drifts by more than this percent of full brightness "
                          "within a shot. Without it, drift is only marked for review.")] = None,
) -> Annotated[CallToolResult, Result]:
    """Measure a video for faults over time: flicker, held or repeated frames, brightness and colour drift.

    Use this after generating, extending, interpolating or upscaling a clip, and before saying it is done. Looking
    at still frames does not show these faults.

    Verdict: FAIL means a limit was crossed. REVIEW means it could be a fault or intended, so look at it or ask
    the person. PASS only means that no limit was crossed in the parts measured. It is not the same as "good
    video": do not report it that way, and read not_measured. Cuts, fades and single flashes are listed
    separately because they are normally intended. Then call show_finding with a finding's number to see it.
    """
    p = _local(path)
    settings = _run(Settings, ignore=ignore or [], max_drift=max_drift)
    with _lock:
        report = _run(engine.check, str(p), settings)
        _done[str(p)] = (_state(p), report)
        _done.move_to_end(str(p))
        while len(_done) > 32:
            _done.popitem(last=False)
    return _answer(report, "Call show_finding with this path and a finding's number to see its frames."
                   if report.findings else "")


def show_finding(
    path: Annotated[str, Field(description="The same path that was given to check_clip.")],
    number: Annotated[int, Field(ge=1, description="The finding's number in the check_clip answer.")],
) -> CallToolResult:
    """Show the frames before, during and after one finding of check_clip, and a brightened difference picture.

    Use this for each FAIL or REVIEW finding before you decide what to do, to tell a real fault from something
    intended, such as a lamp, water or a held pose. The numbers belong to the last check_clip call for this path.
    The measured values are more reliable than how the stills look: small flicker is hard to see in them.
    """
    p = _local(path)
    with _lock:
        state = _state(p)
        known = _done.get(str(p))
        if known and known[0] == state:
            report = known[1]
        else:
            report = _run(engine.check, str(p), Settings())
            _done[str(p)] = (state, report)
        if number > len(report.findings):
            total = len(report.findings)
            raise ToolError(f"There is no finding {number}. This clip has {total} finding{'s' if total != 1 else ''}.")
        f = report.findings[number - 1]
        frames = _run(read_frames, str(p), out.evidence(report, f))
    text = (f"Finding {number}: {f.kind}, {f.level}, {out.span(f.start_time, f.end_time)}, "
            f"{out.frame_span(f.start_frame, f.end_frame)}.\n{f.message} {out.measured_words(f)}".rstrip())
    return CallToolResult(content=[TextContent(type="text", text=text), *_pictures(report, f, frames)])


def compare_join(
    path_a: Annotated[str, Field(description="Full path of the clip that comes first.")],
    path_b: Annotated[str, Field(description="Full path of the clip that follows it.")],
    show_frames: Annotated[bool, Field(
        description="Also return the frames around the join as pictures, if there is a finding.")] = False,
) -> Annotated[CallToolResult, Result]:
    """Measure the step between the end of one clip and the start of the next.

    Use this when two clips should continue as one shot, for example after "extend video" or when a long shot is
    made in parts. It looks for a jump in brightness, colour or motion and for repeated frames. Do not use it for
    an intended cut between two different shots: that is supposed to jump. It looks only at the join, so run
    check_clip on each clip as well. PASS only means that the step stayed within the limits. It is not the same as
    "good video".
    """
    a, b = _local(path_a), _local(path_b)
    pictures = []
    with _lock:
        report = _run(engine.check_join, str(a), str(b))
        if show_frames and report.findings:
            f, count = report.findings[0], report.media["frames_a"]
            proof = out.evidence(report, f)
            frames = _run(read_frames, str(a), [i for i in proof if i < count])
            later = _run(read_frames, str(b), [i - count for i in proof if i >= count])
            pictures = _pictures(report, f, {**frames, **{i + count: x for i, x in later.items()}})
    return _answer(report, extra=pictures)


def create_server():
    """The server with its three tools."""
    if MCPServer is None:
        raise RuntimeError(MISSING)
    server = MCPServer("flickerlint", instructions=INSTRUCTIONS, version=engine.VERSION, log_level="WARNING")
    for tool, title in ((check_clip, "Check a clip"), (show_finding, "Show a finding"), (compare_join, "Compare a join")):
        server.tool(title=title, annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False))(tool)
    return server


def main() -> int:
    """Serve over standard input and output until the client closes them."""
    if MCPServer is None:
        print(MISSING, file=sys.stderr)
        return 3
    create_server().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
