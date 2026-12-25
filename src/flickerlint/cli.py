"""Command line: flickerlint check, join, loop and mcp."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import engine
from .model import Report
from .settings import Settings
from .video import ReadError, read_frames

#: Which exit code wins when several files are checked. 3 (could not read) is the worst.
_RANK = {0: 0, 2: 1, 1: 2, 3: 3}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # argparse uses 2, which means "review" here
        self.print_usage(sys.stderr)
        print(f"flickerlint: {message}", file=sys.stderr)
        raise SystemExit(3)


def _range(text: str) -> tuple[float, float]:
    try:
        a, b = (float(x) for x in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a time range. Write it like 2.0-2.5, in seconds.") from None
    if not 0 <= a < b:
        raise argparse.ArgumentTypeError(f"'{text}' must end after it starts.")
    return a, b


def _above_zero(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"'{text}' must be a number above zero.")
    return value


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="flickerlint", description="Finds faults over time in video: flicker, held frames, drift, bad joins.",
                epilog="Exit codes: 0 pass, 1 fail, 2 review, 3 could not read or wrong use.")
    p.add_argument("--version", action="version", version=f"flickerlint {engine.VERSION}")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def outputs(q):
        q.add_argument("--json", metavar="PATH", help="also write the result as JSON")
        q.add_argument("--html", metavar="PATH", help="also write a page with the frames of each finding")
        q.add_argument("--quiet", action="store_true", help="print only the verdict")

    q = sub.add_parser("check", help="check videos or folders of numbered images")
    q.add_argument("paths", nargs="+", metavar="FILE_OR_FOLDER")
    q.add_argument("--ignore", action="append", type=_range, default=[], metavar="2.0-2.5",
                   help="seconds that are meant to flash or stop; can be given more than once")
    q.add_argument("--max-drift", type=_above_zero, metavar="N",
                   help="fail when brightness or colour drifts by more than N percent in a shot")
    q.add_argument("--fps", type=_above_zero, metavar="N", help="frame rate of image folders (default 24)")
    outputs(q)
    q = sub.add_parser("join", help="compare the end of one clip with the start of the next")
    q.add_argument("a", metavar="A")
    q.add_argument("b", metavar="B")
    outputs(q)
    q = sub.add_parser("loop", help="check the point where a clip starts over")
    q.add_argument("file", metavar="FILE")
    outputs(q)
    sub.add_parser("mcp", help="run the MCP server for AI agents")
    return p


def _numbered(path: str | None, i: int, many: bool) -> str | None:
    """One output file per input: result.html becomes result-2.html for the second one."""
    if path is None or not many:
        return path
    p = Path(path)
    return str(p.with_name(f"{p.stem}-{i + 1}{p.suffix}"))


def _write(report: Report, args, pictures, i: int = 0, many: bool = False) -> None:
    from . import report as out

    page, data = _numbered(args.html, i, many), _numbered(args.json, i, many)
    if data:
        out.write_json(report, data)
    if page:
        out.write_html(report, page, pictures(out.frames_to_read(report)))
    if args.quiet:
        print(f"{report.verdict}  {out.display_name(report.source)}")
    else:
        print(out.render_text(report).rstrip())


def _join_pictures(path_a: str, path_b: str, count: int):
    """Frames by joined number: those of the second file count on after the first."""
    def read(numbers):
        found = read_frames(path_a, [i for i in numbers if i < count], max_width=640)
        more = read_frames(path_b, [i - count for i in numbers if i >= count], max_width=640)
        return {**found, **{i + count: x for i, x in more.items()}}
    return read


def _run(args) -> int:
    worst = 0
    if args.command == "mcp":
        from . import mcp_server
        return int(mcp_server.main() or 0)
    if args.command == "check":
        settings = Settings(ignore=args.ignore, max_drift=args.max_drift, **({"image_fps": args.fps} if args.fps else {}))
        many = len(args.paths) > 1
        for i, path in enumerate(args.paths):
            if i and not args.quiet:
                print()
            try:
                report = engine.check(path, settings)
                _write(report, args, lambda numbers, p=path: read_frames(p, numbers, max_width=640), i, many)
                code = report.exit_code
            except ReadError as problem:
                print(f"flickerlint: {problem}", file=sys.stderr)
                code = 3
            worst = max(worst, code, key=_RANK.__getitem__)
        return worst
    a, b = (args.a, args.b) if args.command == "join" else (args.file, args.file)
    report = engine.check_join(a, b) if args.command == "join" else engine.check_loop(a)
    _write(report, args, _join_pictures(a, b, report.media["frames_a"]))
    return report.exit_code


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # File names and sentences must print on consoles that cannot show every character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        return _run(args)
    except (ReadError, ValueError) as problem:
        print(f"flickerlint: {problem}", file=sys.stderr)
    except OSError as problem:
        print(f"flickerlint: {problem.strerror or problem}: {problem.filename or ''}".rstrip(": "), file=sys.stderr)
    except KeyboardInterrupt:
        print("flickerlint: stopped.", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
