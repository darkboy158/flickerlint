"""Score flickerlint, and a simple rule, on clips made from code.

    python -m bench.run --set dev|holdout [--json PATH] [--markdown PATH]

SCORING RULES. Written down before any result of the engine was seen. Rule 1d was made
stricter once, still before that: the simple rule "found" every broken rhythm by marking
every repeated frame in the clip.

1. A planted fault is FOUND when the checker reports at least one finding that
   a. has level "fail" or "review" (a note does not count),
   b. has a kind that is right for this fault,
   c. overlaps the planted frames, widened by 2 frames on each side, and
   d. is precise: all fail and review findings of the right kinds together do not claim
      more than 1.5 seconds outside the planted frames of this clip. Marking everything,
      or saying "somewhere in this clip", is not an answer.
   For joins and loops there is only one possible place, so c and d do not apply.
2. A found fault counts as FAIL if any matching finding is a fail, else as REVIEW.
   Everything else is MISSED.
3. A harmless clip counts as FAIL if any finding is a fail, else as REVIEW if any finding
   is a review. FAIL on a harmless clip is a false alarm. REVIEW asks a person to look;
   for a flash, lightning and water that is the best answer possible, but it is counted
   and shown like any other.
4. If the checker crashes, the fault is missed, or the harmless clip counts as FAIL.
5. A STRAY fail is a fail finding, on a clip with a fault, that matches no planted fault.
6. For faults in a small area, PLACED counts found faults where a matching finding also
   names an area that touches the planted one. It is shown for information.

Which kinds are right:
   flicker: whole-frame, local and opposite-phase flicker, boiling texture
   hold: held frames, broken twos or threes
   drift: slow change of brightness, colour or contrast
   join: a brightness or colour step at a join, a bad loop
   join or hold: frames repeated at a join or loop
   join, drift or flicker: one step inside a single file

The clips are drawings, not real AI video. A good score here shows that the checker
handles these patterns. It does not show how often it is right on real footage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
from typing import Any

from . import baseline
from .draw import Case, Fault, write_video

MARGIN = 2
SPILL_SECONDS = 1.5
WORKERS = 8
OURS, SIMPLE = "flickerlint", "simple rule"


# --------------------------------------------------------------------------------------
# The rules above, as code
# --------------------------------------------------------------------------------------


def hits(case: Case, fault: Fault, findings: Iterable[Any]) -> list[Any]:
    """The findings that are a right answer for this fault (rule 1)."""
    right = [f for f in findings if f.level in ("fail", "review") and f.kind in fault.kinds]
    if case.mode != "frames":
        return right
    claimed = {i for f in right for i in range(int(f.start_frame), int(f.end_frame) + 1)}
    planted = {i for p in case.faults if set(p.kinds) & set(fault.kinds) for i in range(p.start, p.end + 1)}
    if len(claimed - planted) > SPILL_SECONDS * case.fps:
        return []
    return [f for f in right if f.end_frame >= fault.start - MARGIN and f.start_frame <= fault.end + MARGIN]


def touches(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def score(case: Case, findings: Sequence[Any] | None) -> dict[str, Any]:
    """Judge one clip. findings=None means that the checker crashed."""
    seen = findings or []
    out: dict[str, Any] = {"crashed": findings is None}
    if case.harmless:
        levels = {f.level for f in seen}
        out["verdict"] = "fail" if findings is None or "fail" in levels else "review" if "review" in levels else "pass"
        out["findings"] = [f"{f.level} {f.kind} {f.start_frame}-{f.end_frame}" for f in seen if f.level != "note"]
        return out
    matched: set[int] = set()
    out["faults"] = []
    for fault in case.faults:
        right = hits(case, fault, seen)
        matched |= {id(f) for f in right}
        result = "missed" if not right else "fail" if any(f.level == "fail" for f in right) else "review"
        placed = None
        if fault.region is not None and right:
            placed = any(f.region is not None and touches(f.region, fault.region) for f in right)
        out["faults"].append({"level": fault.level, "result": result, "placed": placed})
    out["stray"] = sum(f.level == "fail" and id(f) not in matched for f in seen)
    out["findings"] = [f"{f.level} {f.kind} {f.start_frame}-{f.end_frame}" for f in seen if f.level != "note"]
    return out


# --------------------------------------------------------------------------------------
# Running clips
# --------------------------------------------------------------------------------------


def in_parallel(work: Callable[[Any], Any], jobs: Iterable[Any]) -> list[Any]:
    """Run jobs in at most 8 processes with one thread each. The order is not kept."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=min(WORKERS, os.cpu_count() or 1)) as pool:
        return [f.result() for f in as_completed([pool.submit(work, job) for job in jobs])]


def _engine() -> Any:
    try:
        return import_module("flickerlint")
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        return import_module("flickerlint")


def run_case(job: tuple[str, int, bool]) -> dict[str, Any]:
    """Draw one clip and give it to both checkers."""
    set_name, index, with_engine = job
    case = import_module(f"bench.{set_name}").cases()[index]
    clip = case.make(False)
    out: dict[str, Any] = {"index": index, "seconds": 0.0, "spent": 0.0, "error": None}
    with tempfile.TemporaryDirectory(prefix="bench_") as folder:
        paths = []
        if case.mode != "frames":
            for k, part in enumerate(clip if case.mode == "join" else [clip]):
                paths.append(str(Path(folder) / f"part{k}.mp4"))
                write_video(paths[-1], part, case.fps, case.crf or 18)
        if case.mode == "join":
            out[SIMPLE] = score(case, baseline.at_join(baseline.check_frames(baseline.around(*clip))))
        elif case.mode == "loop":
            out[SIMPLE] = score(case, baseline.at_join(baseline.check_frames(baseline.around(clip, clip))))
        else:
            out[SIMPLE] = score(case, baseline.check_frames(clip))
        if with_engine:
            engine = _engine()
            begin = time.process_time()
            try:
                if case.mode == "join":
                    report = engine.check_join(*paths)
                elif case.mode == "loop":
                    report = engine.check_loop(*paths)
                else:
                    report = engine.check_frames(clip, case.fps)
                findings = report.findings
            except Exception as problem:  # noqa: BLE001 - a crash is a result here (rule 4)
                findings, out["error"] = None, f"{type(problem).__name__}: {problem}"
            out["spent"] = time.process_time() - begin
            out[OURS] = score(case, findings)
            if case.mode == "frames":
                out["seconds"] = len(clip) / case.fps
    return out


# --------------------------------------------------------------------------------------
# Adding up
# --------------------------------------------------------------------------------------


def summarise(cases: Sequence[Case], results: Sequence[dict[str, Any]], checker: str) -> dict[str, Any]:
    fault_keys = ("planted", "fail", "review", "missed", "area_known", "placed")
    fine_keys = ("clips", "fail", "review", "pass")
    faults: dict[str, dict[str, int]] = {}
    strength: dict[str, dict[str, int]] = {}
    fine: dict[str, dict[str, int]] = {}
    stray = crashed = 0
    for case, result in sorted(zip(cases, results, strict=True), key=lambda pair: pair[0].harmless):
        got = result[checker]
        crashed += got["crashed"]
        if case.harmless:
            row = fine.setdefault(case.group, dict.fromkeys(fine_keys, 0))
            row["clips"] += 1
            row[got["verdict"]] += 1
            continue
        stray += got["stray"]
        for f in got["faults"]:
            for table, key in ((faults, case.group), (strength, f["level"])):
                row = table.setdefault(key, dict.fromkeys(fault_keys, 0))
                row["planted"] += 1
                row[f["result"]] += 1
                row["area_known"] += f["placed"] is not None
                row["placed"] += bool(f["placed"])

    def total(table: dict[str, dict[str, int]], keys: Sequence[str]) -> dict[str, int]:
        return {k: sum(row[k] for row in table.values()) for k in keys}

    return {
        "faults": faults,
        "by_strength": {k: strength[k] for k in ("weak", "medium", "strong") if k in strength},
        "harmless": fine,
        "faults_total": total(faults, fault_keys),
        "harmless_total": total(fine, fine_keys),
        "stray_fails_on_faulty_clips": stray,
        "crashes": crashed,
    }


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    rows = [[str(c) for c in r] for r in rows]
    wide = [max(len(r[k]) for r in [list(head), *rows]) for k in range(len(head))]
    lines = [[c.ljust(w) if k == 0 else c.rjust(w) for k, (c, w) in enumerate(zip(r, wide, strict=True))]
             for r in [list(head), *rows]]  # fmt: skip
    rule = ["-" * w if k == 0 else "-" * (w - 1) + ":" for k, w in enumerate(wide)]
    return ["| " + " | ".join(r) + " |" for r in [lines[0], rule, *lines[1:]]]


def markdown(set_name: str, ours: dict[str, Any] | None, simple: dict[str, Any]) -> str:
    """Result tables. Without an engine result only the simple rule is shown."""
    main = ours or simple

    def found(row: dict[str, int]) -> int:
        return row["fail"] + row["review"]

    def fault_rows(key: str, total: str) -> list[list[Any]]:
        out = []
        for name, row in [*main[key].items(), ("**All**", main[total])]:
            other = simple[total] if name == "**All**" else simple[key][name]
            line = [name, row["planted"], found(row), row["fail"], row["review"], row["missed"]]
            out.append(line + ([found(other)] if ours else []))
        return out

    extra = ["Simple rule found"] if ours else []
    head = ["Planted", "Found", "as FAIL", "as REVIEW", "Missed", *extra]
    lines = [f"Set: {set_name}. Checker: {OURS if ours else SIMPLE}.", ""]
    if main["faults"]:
        lines += _table(["Planted fault", *head], fault_rows("faults", "faults_total")) + [""]
        lines += _table(["Strength", *head], fault_rows("by_strength", "faults_total")) + [""]
    rows: list[list[Any]] = []
    for name, row in [*main["harmless"].items(), ("**All**", main["harmless_total"])]:
        other = simple["harmless_total"] if name == "**All**" else simple["harmless"][name]
        rows.append([name, row["clips"], row["fail"], row["review"], row["pass"]] + ([other["fail"]] if ours else []))
    if main["harmless"]:
        columns = ["Harmless clip", "Clips", "FAIL", "REVIEW", "PASS", *(["Simple rule FAIL"] if ours else [])]
        lines += _table(columns, rows)
    if ours:
        t = ours["faults_total"]
        lines += [
            "",
            f"Fail findings on faulty clips that match no planted fault: {ours['stray_fails_on_faulty_clips']} "
            f"(simple rule: {simple['stray_fails_on_faulty_clips']}).",
            f"Faults in a small area that were found: {t['area_known']}, and the named area was right for {t['placed']}.",
            f"Crashes: {ours['crashes']}.",
        ]
    lines += ["", "All clips are drawn by code. They are not real AI video."]
    return "\n".join(lines) + "\n"


def details(cases: Sequence[Case], results: Sequence[dict[str, Any]], checker: str) -> list[str]:
    """One line for each clip that did not go perfectly."""
    out = []
    for case, result in zip(cases, results, strict=True):
        got, where = result[checker], f"[{result['index']}] {case.group} / {case.name}"
        saw = ", ".join(got["findings"]) or "nothing"
        if result["error"] and checker == OURS:
            out.append(f"CRASHED     {where}: {result['error']}")
        elif case.harmless:
            if got["verdict"] != "pass":
                out.append(f"{'FALSE ALARM' if got['verdict'] == 'fail' else 'review     '} {where}: {saw}")
        else:
            for fault, f in zip(case.faults, got["faults"], strict=True):
                if f["result"] == "missed":
                    place = f", frames {fault.start}-{fault.end}" if case.mode == "frames" else ""
                    out.append(f"MISSED      {where}: {fault.level}, {fault.amount} {fault.unit}{place}. Saw: {saw}")
            if got["stray"]:
                out.append(f"stray fails {where}: {saw}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.run", description="Score the checker on clips made from code.")
    parser.add_argument("--set", choices=("dev", "holdout"), required=True)
    parser.add_argument("--json", metavar="PATH", help="write the counts as JSON")
    parser.add_argument("--markdown", metavar="PATH", help="write the tables as Markdown")
    parser.add_argument("--only", metavar="TEXT", help="dev set only: run clips whose group or name contains this")
    parser.add_argument("--details", action="store_true", help="also list single clips (always on for dev)")
    parser.add_argument("--checker", choices=("all", "simple"), default="all", help="simple: skip flickerlint")
    args = parser.parse_args(argv)
    if args.only and args.set == "holdout":
        parser.error("--only is for the dev set. The holdout set is run whole.")

    begin = time.perf_counter()
    every = import_module(f"bench.{args.set}").cases()
    chosen = [i for i, c in enumerate(every) if not args.only or args.only.lower() in f"{c.group} / {c.name}".lower()]
    if not chosen:
        parser.error(f"no clip matches {args.only!r}")
    with_engine = args.checker == "all"
    if with_engine and not hasattr(_engine(), "check_frames"):
        print("flickerlint.check_frames is missing, so only the simple rule is scored.\n")
        with_engine = False

    chosen.sort(key=lambda i: -every[i].cost)
    results = in_parallel(run_case, [(args.set, i, with_engine) for i in chosen])
    results.sort(key=lambda r: r["index"])
    cases = [every[r["index"]] for r in results]
    simple = summarise(cases, results, SIMPLE)
    ours = summarise(cases, results, OURS) if with_engine else None

    text = markdown(args.set, ours, simple)
    print(text)
    if args.set == "dev" or args.details:
        print("\n".join(details(cases, results, OURS if ours else SIMPLE)) + "\n")
    video, spent = sum(r["seconds"] for r in results), sum(r["spent"] for r in results if r["seconds"])
    print(f"{len(cases)} clips in {time.perf_counter() - begin:.0f} s.", end=" ")
    if ours and spent:
        print(f"Checker speed: {video / spent:.1f} times real time on one core, on these small frames.", end="")
    print()

    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    if args.json:
        data = {"set": args.set, "clips": len(cases), SIMPLE: simple, **({OURS: ours} if ours else {})}
        if args.set == "dev" or args.details:
            data["cases"] = [{"group": c.group, "name": c.name, **r} for c, r in zip(cases, results, strict=True)]
        Path(args.json).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
