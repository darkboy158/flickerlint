"""Tests for the benchmark itself: the clips, the scoring rules and the simple rule."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import baseline, dev, draw, holdout, run  # noqa: E402

SETS = {"dev": dev, "holdout": holdout}


def finding(kind="flicker", level="fail", start=20, end=40, region=None):
    return SimpleNamespace(kind=kind, level=level, start_frame=start, end_frame=end, region=region)


def fault_case(mode="frames", region=None, kinds=("flicker",)):
    fault = draw.Fault(kinds, 20, 40, draw.WEAK, 3.0, "%", region)
    return draw.Case("clip", "group", 24, lambda clean: None, (fault,), mode)


# The sets ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SETS)
def test_cases_are_well_formed(name):
    every = SETS[name].cases()
    labels = [(c.group, c.name) for c in every]
    assert len(set(labels)) == len(labels), "two clips share a name"
    assert {c.mode for c in every} == {"frames", "join", "loop"}
    for case in every:
        for fault in case.faults:
            assert 0 <= fault.start <= fault.end
            assert fault.level in (draw.WEAK, draw.MEDIUM, draw.STRONG)
            assert fault.amount > 0
            if fault.region is not None:
                x, y, w, h = fault.region
                assert 0 <= x < x + w <= 1.001 and 0 <= y < y + h <= 1.001


def test_both_sets_cover_the_same_groups():
    # No details in the message: the holdout set stays unseen.
    assert {c.group for c in dev.cases()} == {c.group for c in holdout.cases()}


def small(clean_effects=(), **more):
    camera = draw.Camera(vx=60)
    return draw.planted("small", "test", dev.valley(96, 160, 3, camera), 24, 30, [], clean_effects, **more)


def test_clips_are_the_same_every_time():
    case = small([draw.Flicker(5, 8, 20)], grain=(1, 2.0, 0.6))
    assert np.array_equal(case.make(False), case.make(False))


def test_flicker_has_the_stated_strength_and_place_in_time():
    case = small([draw.Flicker(5, 8, 20)], grain=(1, 2.0, 0.6))
    bad, good = case.make(False), case.make(True)
    d = np.array([draw.luma(a).mean() - draw.luma(b).mean() for a, b in zip(bad, good, strict=True)]) / 2.55
    assert np.ptp(d[8:21]) == pytest.approx(5, rel=0.1)
    assert np.array_equal(bad[:8], good[:8]) and np.array_equal(bad[21:], good[21:])


def test_opposite_flickers_cancel_in_the_whole_frame():
    one, two = (draw.Mask(96, 160, x, 0.5, 0.15, 0.2, soft=4) for x in (0.25, 0.75))
    case = small([draw.Flicker(8, 5, 25, mask=one), draw.Flicker(8, 5, 25, mask=two, sign=-1)])
    d = [draw.luma(a) - draw.luma(b) for a, b in zip(case.make(False), case.make(True), strict=True)]
    whole = np.ptp([x.mean() for x in d[5:26]])
    left = np.ptp([x[40:56, 32:48].mean() for x in d[5:26]])
    assert left > 5 * whole


def test_hold_repeats_exactly_the_stated_frames():
    times = draw.hold(draw.steady(30, 24), 10, 3, "skip")
    assert draw.runs(times)[10] == (10, 4)
    assert times[14] == pytest.approx(14 / 24)
    paused = draw.hold(draw.steady(30, 24), 10, 3, "pause")
    assert paused[14] == pytest.approx(11 / 24)
    assert len(times) == len(paused) == 30
    frames = small(times=times, grain=(1, 2.0, 0.6)).make(False)
    same = [bool(np.array_equal(a, b)) for a, b in zip(frames, frames[1:], strict=False)]
    assert [i + 1 for i, s in enumerate(same) if s] == [11, 12, 13]


def test_rhythms():
    assert [n for _, n in draw.runs(draw.rhythm(12, 12, (2,)))] == [2] * 6
    assert [n for _, n in draw.runs(draw.rhythm(10, 24, (1, 1, 1, 2)))] == [1, 1, 1, 2] * 2
    assert [n for _, n in draw.runs(draw.rhythm(10, 24, (3, 2)))] == [3, 2, 3, 2]


def test_video_round_trip_keeps_the_frames():
    frames = small(grain=None).make(True)
    back = draw.through_video(frames, 24, 18)
    assert back.shape == frames.shape
    assert np.abs(back.astype(int) - frames).mean() < 6


# The scoring rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seen", "result"),
    [
        ([], "missed"),
        ([finding()], "fail"),
        ([finding(level="review")], "review"),
        ([finding(level="review"), finding()], "fail"),
        ([finding(level="note")], "missed"),
        ([finding(kind="drift")], "missed"),
        ([finding(start=42, end=50)], "fail"),  # 2 frames of margin
        ([finding(start=43, end=50)], "missed"),
        ([finding(start=0, end=56)], "fail"),  # 36 frames outside is 1.5 seconds
        ([finding(start=0, end=57)], "missed"),  # more than that is no answer
        ([finding(start=k, end=k + 1) for k in range(0, 90, 2)], "missed"),  # marking everything
    ],
)
def test_when_a_fault_counts_as_found(seen, result):
    assert run.score(fault_case(), seen)["faults"][0]["result"] == result


def test_time_does_not_matter_at_a_join():
    case = fault_case("join", kinds=("join", "hold"))
    assert run.score(case, [finding("hold", start=500, end=501)])["faults"][0]["result"] == "fail"


def test_stray_fails_and_places():
    case = fault_case(region=(0.1, 0.1, 0.2, 0.2))
    got = run.score(case, [finding(region=(0.6, 0.6, 0.2, 0.2)), finding("hold")])
    assert got["stray"] == 1
    assert got["faults"][0]["placed"] is False
    assert run.score(case, [finding(region=(0.2, 0.2, 0.5, 0.5))])["faults"][0]["placed"] is True


def test_harmless_clips_and_crashes():
    fine = draw.Case("clip", "group", 24, lambda clean: None)
    assert run.score(fine, [])["verdict"] == "pass"
    assert run.score(fine, [finding(level="note")])["verdict"] == "pass"
    assert run.score(fine, [finding(level="review")])["verdict"] == "review"
    assert run.score(fine, [finding(level="review"), finding()])["verdict"] == "fail"
    assert run.score(fine, None)["verdict"] == "fail"
    assert run.score(fault_case(), None)["faults"][0]["result"] == "missed"


def test_totals_and_tables():
    cases = [fault_case(), fault_case(), draw.Case("fine", "calm", 24, lambda clean: None)]
    results = [{"x": run.score(c, s)} for c, s in zip(cases, ([finding()], [], [finding(level="review")]), strict=True)]
    got = run.summarise(cases, results, "x")
    assert got["faults_total"]["planted"] == 2
    assert (got["faults_total"]["fail"], got["faults_total"]["missed"]) == (1, 1)
    assert got["harmless_total"] == {"clips": 1, "fail": 0, "review": 1, "pass": 0}
    text = run.markdown("dev", got, got)
    assert "not real AI video" in text
    assert "| **All**" in text


# The simple rule -----------------------------------------------------------------------


def test_simple_rule_sees_what_it_should_and_misses_what_it_must():
    strong = small([draw.Flicker(9, 8, 20)]).make(False)
    assert {f.kind for f in baseline.check_frames(strong)} == {"flicker"}
    twos = small(times=draw.rhythm(30, 12, (2,))).make(False)
    assert "hold" in {f.kind for f in baseline.check_frames(twos)}
    assert baseline.check_frames(small().make(True)) == []
