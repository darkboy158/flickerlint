"""Command line: flickerlint check, join, loop and mcp."""

from __future__ import annotations

import argparse
import glob
import sys
import traceback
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


def _output(*endings: str):
    """An output path with the right ending, so that a forgotten value cannot overwrite a video."""
    def convert(text: str) -> str:
        if Path(text).suffix.lower() not in endings:
            raise argparse.ArgumentTypeError(f"'{text}' must be a file name that ends in {endings[0]}.")
        if not Path(text).parent.is_dir():
            raise argparse.ArgumentTypeError(f"there is no folder '{Path(text).parent}' to write into.")
        return text
    return convert


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="flickerlint", description="Finds faults over time in video: flicker, held frames, drift, bad joins.",
                epilog="Exit codes: 0 pass, 1 fail, 2 review, 3 could not read or wrong use.")
    p.add_argument("--version", action="version", version=f"flickerlint {engine.VERSION}")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def outputs(q):
        q.add_argument("--json", metavar="NAME.json", type=_output(".json"), help="also write the result as JSON")
        q.add_argument("--html", metavar="NAME.html", type=_output(".html", ".htm"), help="also write a page with the frames of each finding")
        q.add_argument("--quiet", action="store_true", help="print only the verdict")

    q = sub.add_parser("check", help="check videos or folders of numbered images")
    q.add_argument("paths", nargs="+", metavar="FILE_OR_FOLDER")
    q.add_argument("--ignore", action="append", type=_range, default=[], metavar="2.0-2.5",
                   help="seconds that are meant to flash or stop; can be given more than once")
    q.add_argument("--max-drift", type=_above_zero, metavar="N",
                   help="turn drift of more than N percent within a shot into a fail; smaller drift is still marked for review")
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


def _expand(paths: list[str]) -> list[str]:
    """Windows shells pass on *.mp4 as it is, so patterns are filled in here."""
    found = []
    for path in paths:
        fits = sorted(glob.glob(path)) if glob.has_magic(path) and not Path(path).exists() else []
        found += fits or [path]
    return found


def _write(report: Report, args, pictures, i: int = 0, many: bool = False) -> None:
    from . import report as out

    page, data = _numbered(args.html, i, many), _numbered(args.json, i, many)
    if args.quiet:
        print(f"{report.verdict}  {out.display_name(report.source)}")
    else:
        print(out.render_text(report).rstrip())
    sys.stdout.flush()  # the verdict is out, even if a file cannot be written
    if data:
        out.write_json(report, data)
    if page:
        out.write_html(report, page, pictures(out.frames_to_read(report)))


def _say(problem: ReadError | ValueError | OSError) -> None:
    text = str(problem)
    if isinstance(problem, OSError):
        text = f"{problem.strerror or problem}: {problem.filename or ''}".rstrip(": ")
    print(f"flickerlint: {text}", file=sys.stderr)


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
        paths = _expand(args.paths)
        many = len(paths) > 1
        for i, path in enumerate(paths):
            if i and not args.quiet:
                print()
            try:
                report = engine.check(path, settings)
                _write(report, args, lambda numbers, p=path: read_frames(p, numbers, max_width=640), i, many)
                code = report.exit_code
            except (ReadError, OSError) as problem:
                _say(problem)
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
            stream.reconfigure(errors="backslashreplace")
    try:
        return _run(args)
    except (ReadError, ValueError, OSError) as problem:
        _say(problem)
    except KeyboardInterrupt:
        print("flickerlint: stopped.", file=sys.stderr)
    except Exception:  # Python would end with 1, which means FAIL here
        traceback.print_exc()
        print("flickerlint: this is a bug in flickerlint, not a verdict. Please report it with the text above.", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
