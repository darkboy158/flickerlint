"""What the engine must find, and what it must leave alone, on frames from memory."""

import numpy as np
import pytest

from flickerlint import Settings, check_frames
from tests.engine_clips import FPS, H, W, as_frames, flicker, lit, pan

N = 60


def run(picture, fps=FPS, **settings):
    return check_frames(as_frames(picture), fps, Settings(**settings))


def kinds(report):
    return [(f.level, f.kind) for f in report.findings]


def seen(report):
    return {x.kind for x in report.lookalikes}


def test_a_clean_pan_passes():
    r = run(pan(N))
    assert r.verdict == "PASS" and not r.findings
    assert (r.width, r.height, r.frames, r.fps) == (W, H, N, FPS)
    assert r.duration == pytest.approx(N / FPS)
    assert [(s.start_frame, s.end_frame) for s in r.shots] == [(0, N - 1)]


def test_whole_frame_flicker_fails_at_the_right_frames():
    r = run(lit(pan(N), flicker(N, 20, 44, 4)))
    assert kinds(r) == [("fail", "flicker")]
    f = r.findings[0]
    assert abs(f.start_frame - 20) <= 2 and abs(f.end_frame - 44) <= 2 and f.region is None
    assert f.measured == pytest.approx(4, abs=0.8)
    assert f.start_time == pytest.approx(f.start_frame / FPS)
    assert len(f.evidence_frames) >= 3 and all(f.start_frame <= i <= f.end_frame for i in f.evidence_frames)


def test_small_flicker_is_found_and_placed_although_the_average_hardly_moves():
    box = (0.6, 0.25, 0.2, 0.3)
    r = run(lit(pan(N, speed=0), flicker(N, 15, 45, 5), box))
    assert r.verdict == "FAIL"
    x, y, w, h = r.findings[0].region
    assert abs(x - box[0]) < 0.07 and abs(y - box[1]) < 0.09 and abs(w - box[2]) < 0.12 and abs(h - box[3]) < 0.16


def test_small_flicker_is_found_while_the_camera_moves():
    assert run(lit(pan(N), flicker(N, 15, 45, 5), (0.3, 0.3, 0.25, 0.35))).verdict == "FAIL"


def test_two_areas_in_opposite_phase_are_both_found():
    p = lit(pan(N, speed=0.3), flicker(N, 15, 45, 5), (0.1, 0.3, 0.2, 0.3))
    r = run(lit(p, flicker(N, 15, 45, 5, sign=-1), (0.7, 0.3, 0.2, 0.3)))
    sides = {f.region[0] < 0.5 for f in r.findings if f.level == "fail" and f.kind == "flicker"}
    assert sides == {True, False}


def test_one_flash_is_only_a_review():
    r = run(lit(pan(N), [12 if i == 30 else 0 for i in range(N)]))
    assert kinds(r) == [("review", "flicker")]
    assert r.findings[0].start_frame == 30


def test_a_faint_flicker_below_the_limit_is_left_alone_until_the_limit_is_lowered():
    p = lit(pan(N, speed=0), flicker(N, 10, 50, 0.6))
    assert run(p).verdict == "PASS"
    assert run(p, flicker_frame=0.4).verdict == "FAIL"


def test_held_frames_inside_motion():
    r = run(pan(N, picture_of=lambda i: 30 if 30 <= i <= 34 else i))
    assert kinds(r) == [("fail", "hold")]
    f = r.findings[0]
    assert (f.start_frame, f.end_frame, f.measured) == (30, 34, 4)
    assert f.evidence_frames == [29, 30, 34, 35]


def test_one_repeated_frame_is_a_review():
    r = run(pan(N, picture_of=lambda i: 30 if i == 31 else i))
    assert kinds(r) == [("review", "hold")]


@pytest.mark.parametrize("each", [2, 3])
def test_animation_on_twos_and_threes_is_not_a_fault(each):
    r = run(pan(N, speed=3, picture_of=lambda i: i // each * each))
    assert r.verdict == "PASS" and "cadence" in seen(r)


@pytest.mark.parametrize("fps", [30, 60])
def test_24_pictures_in_a_faster_file_are_not_a_fault(fps):
    n = 3 * fps
    r = run(pan(n, picture_of=lambda i: i * 24 // fps), fps=fps)
    assert r.verdict == "PASS" and "cadence" in seen(r)


def test_a_still_shot_is_not_a_freeze():
    r = run(pan(N, speed=0))
    assert r.verdict == "PASS" and "still" in seen(r)


def test_a_cut_is_not_a_fault_and_splits_the_shots():
    r = run(np.concatenate([pan(30), pan(30, seed=2)]))
    assert r.verdict == "PASS" and seen(r) == {"cut"}
    assert [(s.start_frame, s.end_frame) for s in r.shots] == [(0, 29), (30, 59)]


def test_flicker_is_found_in_a_shot_after_a_cut():
    r = run(np.concatenate([pan(30), lit(pan(40, seed=2), flicker(40, 12, 34, 4))]))
    assert r.verdict == "FAIL" and r.findings[0].shot == 1


def test_a_fade_to_black_is_not_drift():
    level = np.clip((56 - np.arange(N)) / 20, 0, 1)[:, None, None, None]
    r = run(pan(N) * level)
    assert r.verdict == "PASS" and "fade" in seen(r)


def test_drift_is_a_review_and_fails_only_on_request():
    p = lit(pan(72), np.linspace(0, 8, 72))
    r = run(p)
    assert kinds(r) == [("review", "drift")] and r.findings[0].measured == pytest.approx(8, abs=1.5)
    assert kinds(run(p, max_drift=5)) == [("fail", "drift")]
    assert run(p, max_drift=20).verdict == "PASS"


def test_colour_drift():
    p = pan(72)
    p[..., 0] += np.linspace(0, 22, 72)[:, None, None]
    p[..., 2] -= np.linspace(0, 22, 72)[:, None, None]
    r = run(p)
    assert [f.details["what"] for f in r.findings if f.kind == "drift"] == ["colour"]


def test_a_sudden_step_that_stays_is_a_review():
    r = run(lit(pan(N), [6 if i >= 30 else 0 for i in range(N)]))
    assert kinds(r) == [("review", "join")]
    assert (r.findings[0].start_frame, r.findings[0].end_frame) == (29, 30)


def test_marked_time_is_not_measured():
    p = lit(pan(N), flicker(N, 24, 44, 4))
    r = run(p, ignore=[(0.9, 2.0)])
    assert r.verdict == "PASS" and "marked" in seen(r)
    assert run(p, ignore=[(0.0, 0.4)]).verdict == "FAIL"


def test_a_passing_object_is_not_flicker():
    p = pan(N, speed=0)
    for i in range(N):
        x = i * 9 - 60
        p[i, 60:110, max(0, x):max(0, x + 50)] = 240
    assert run(p).verdict == "PASS"


def test_grain_is_not_flicker():
    p = pan(N, speed=1)
    assert run(p + np.random.default_rng(5).normal(0, 6, p.shape)).verdict == "PASS"


def test_a_white_area_is_a_note_and_does_not_change_the_verdict():
    p = pan(N)
    p[:, :60] = 255
    r = run(p)
    assert r.verdict == "PASS" and kinds(r) == [("note", "clipping")]


def test_a_frame_generator_works_like_an_array():
    frames = as_frames(lit(pan(N), flicker(N, 20, 44, 4)))
    assert check_frames(iter(frames), FPS).to_dict() == check_frames(frames, FPS).to_dict()


@pytest.mark.parametrize("frames, fps, words", [
    (np.zeros((5, 64, 64, 3), np.float32), 24, "uint8"),
    (np.zeros((5, 64, 64), np.uint8), 24, "uint8"),
    (np.zeros((5, 8, 8, 3), np.uint8), 24, "16 pixels"),
    (np.zeros((1, 64, 64, 3), np.uint8), 24, "two frames"),
    (np.zeros((0, 64, 64, 3), np.uint8), 24, "two frames"),
    (np.zeros((5, 64, 64, 3), np.uint8), 0, "frame rate"),
    (np.zeros((5, 64, 64, 3), np.uint8), float("nan"), "frame rate"),
    ([np.zeros((64, 64, 3), np.uint8), np.zeros((64, 80, 3), np.uint8)], 24, "size"),
])
def test_wrong_input_is_named(frames, fps, words):
    with pytest.raises(ValueError, match=words):
        check_frames(frames, fps)


def test_very_short_clips_do_not_crash():
    for n in range(2, 12):
        assert check_frames(as_frames(pan(n)), FPS).verdict == "PASS"


def test_settings():
    s = Settings(ignore=[(1, 2)], max_drift=5)
    assert Settings.from_dict(s.to_dict()) == s
    for wrong in ({"nonsense": 1}, {"max_drift": -1}, {"ignore": [(2, 1)]}, {"working_size": 5}, {"flicker_frame": 0}):
        with pytest.raises(ValueError):
            Settings.from_dict(wrong)


def test_what_a_short_clip_leaves_out_is_said():
    assert any("only 5 frames" in x for x in run(pan(5)).not_measured)
    assert any("shorter than one second" in x for x in run(pan(16)).not_measured)
    assert not run(pan(N)).not_measured


@pytest.mark.parametrize("h, w", [(16, 16), (17, 333), (90, 1600), (481, 853), (600, 70)])
def test_odd_sizes(h, w):
    p = np.random.default_rng(3).integers(60, 180, (h, w + 20, 3), dtype=np.uint8)
    r = check_frames([p[:, i:i + w] for i in range(20)], FPS)
    assert (r.width, r.height, r.verdict) == (w, h, "PASS")


def test_banding_is_a_note():
    x = np.linspace(60, 90, 640)
    stripes = np.broadcast_to((x // 3 * 3)[None, None, :, None], (30, 360, 640, 3))
    smooth = np.broadcast_to(x[None, None, :, None], (30, 360, 640, 3))
    r = run(stripes)
    assert r.verdict == "PASS" and kinds(r) == [("note", "banding")] and "8 bits" in r.findings[0].message
    assert not run(smooth).findings


def test_black_bars_are_not_banding():
    p = np.full((30, 360, 640, 3), 8.0)
    p[:, 48:312] = 12
    assert not run(p).findings


def test_flicker_in_a_60_fps_clip():
    # Six cycles a second: every up and down is spread over five frames.
    beat = [3 * np.sin(2 * np.pi * 6 * i / 60) if 30 <= i <= 90 else 0 for i in range(120)]
    r = run(lit(pan(120, speed=0.6), beat, (0.55, 0.3, 0.25, 0.35)), fps=60)
    assert kinds(r) == [("fail", "flicker")] and r.findings[0].details["per_second"] == pytest.approx(6, abs=0.7)


def soft(n, speed, texture=0.0):
    """A smooth wave pattern that moves sideways, the hardest picture to follow."""
    y, x = np.mgrid[0:270, 0:480].astype(np.float32)
    rng = np.random.default_rng(1)
    wide = np.stack([np.convolve(row, np.ones(5) / 5, "same") for row in rng.normal(0, 12, (270, 900))])
    out = []
    for i in range(n):
        s = i * speed
        w = 120 + 40 * np.sin((x + s) / 31) * np.cos(y / 22) + texture * wide[:, int(s):int(s) + 480]
        out.append(np.stack([w, w * 0.92, w * 0.8 + 16], axis=-1))
    return np.stack(out)


@pytest.mark.parametrize("texture", [0, 1])
@pytest.mark.parametrize("speed", [0.5, 1, 1.5, 3, 5])
def test_soft_moving_pictures_are_neither_dissolves_nor_still(speed, texture):
    r = run(soft(48, speed, texture))
    assert r.verdict == "PASS" and not seen(r) & {"fade", "still"} and len(r.shots) == 1


@pytest.mark.parametrize("speed", [1, 1.5, 3])
def test_flicker_in_a_soft_moving_picture_is_not_hidden(speed):
    r = run(lit(soft(48, speed)[:, :H, :W], flicker(48, 12, 36, 6)))
    assert ("fail", "flicker") in kinds(r)


def test_a_repeat_in_slow_motion_is_a_review():
    r = run(pan(N, speed=0.2, picture_of=lambda i: 30 if 30 <= i <= 33 else i))
    assert "still" not in seen(r) and kinds(r) in ([("review", "hold")], [("fail", "hold")])


def test_a_still_shot_with_grain_is_still():
    p = pan(N, speed=0)
    r = run(p + np.random.default_rng(5).normal(0, 4, p.shape))
    assert r.verdict == "PASS" and "still" in seen(r)


@pytest.mark.parametrize("length", [10, 24])
def test_a_dissolve_is_recognised(length):
    mix = np.clip((np.arange(N) - 20) / length, 0, 1)[:, None, None, None]
    r = run(pan(N, speed=0.5) * (1 - mix) + pan(N, speed=0.5, seed=2) * mix)
    assert r.verdict == "PASS" and "fade" in seen(r) and len(r.shots) == 2
    assert any("dissolve or fade" in x for x in r.not_measured)


def test_a_dissolve_does_not_swallow_flicker_after_it():
    mix = np.clip((np.arange(90) - 14) / 12, 0, 1)[:, None, None, None]
    p = pan(90, speed=3) * (1 - mix) + pan(90, speed=3, seed=2) * mix
    r = run(lit(p, flicker(90, 40, 80, 6)))
    assert ("fail", "flicker") in kinds(r)


def ball(n, frame_of=lambda i: i, speed=6):
    """A ball that crosses a still picture. ``frame_of`` says which moment each frame shows."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    out = pan(n, speed=0).astype(np.float32)
    for i in range(n):
        inside = (x - 25 - speed * frame_of(i)) ** 2 + (y - H / 2) ** 2 < 22 ** 2
        out[i][inside] = (225, 60, 40)
    return out


def test_an_object_that_freezes_and_goes_on_is_reported():
    r = run(ball(40, lambda i: i if i <= 16 else max(16, i - 5)))
    assert [f.kind for f in r.findings] == ["hold"] and abs(r.findings[0].start_frame - 16) <= 1


def test_an_object_that_keeps_moving_is_not_reported():
    assert run(ball(40)).verdict == "PASS"


@pytest.mark.parametrize("left", [5, 6, 8])
def test_a_hold_just_before_a_cut_or_the_end(left):
    # The frames after the repeat are fewer than the check would like to see.
    shot_a = pan(30, speed=3, picture_of=lambda i: i if i <= 30 - left - 3 else max(30 - left - 3, i - 2))
    for p in (shot_a, np.concatenate([shot_a, pan(30, speed=3, seed=9)])):
        r = run(p)
        assert [f.kind for f in r.findings] == ["hold"] and r.findings[0].end_frame <= 30 - left
