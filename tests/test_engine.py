"""What the engine must find, and what it must leave alone, on frames from memory."""

import numpy as np
import pytest

from flickerlint import Settings, check, check_frames
from flickerlint.checks.shot import fit_exposure
from flickerlint.measure import Track
from tests.engine_clips import FPS, H, W, as_frames, flicker, lit, pan, write_video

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


def test_a_slow_pulse_counts_each_return_once():
    beat = 5 * np.sin(2 * np.pi * np.arange(96) / 12)  # two a second for four seconds
    r = run(lit(pan(96, speed=0), beat))
    assert kinds(r) == [("review", "flicker")]
    assert "comes back 8 times" in r.findings[0].message and r.findings[0].details["flashes"] == 8


def odd(kind, frames=1, at=30):
    """A pan in which something else shows for a moment."""
    p = pan(N)
    for i in range(at, at + frames):
        if kind == "black lower half":
            p[i, H // 2:] = 0
        elif kind == "white left half":
            p[i, :, :W // 2] = 235
        elif kind == "green quarter":
            p[i, H // 2:, W // 2:] = (0, 200, 0)
        elif kind == "mirrored":
            p[i] = p[i, :, ::-1]
        else:  # from another time
            p[i] = pan(200)[i + 130]
    return p


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("kind, frames", [("black lower half", 1), ("black lower half", 3), ("white left half", 1),
                                          ("green quarter", 1), ("green quarter", 3), ("mirrored", 1), ("other time", 1)])
def test_a_frame_that_does_not_belong_is_a_review(tmp_path, kind, frames, compressed):
    r = through_codec(tmp_path, odd(kind, frames), compressed)
    assert kinds(r) == [("review", "flicker")] and len(r.shots) == 1
    f = r.findings[0]
    assert (f.start_frame, f.end_frame) == (30, 29 + frames)
    assert "comes back" in f.message and "stays that way" not in f.message
    if kind == "green quarter":
        assert f.region == pytest.approx((0.5, 0.5, 0.5, 0.5), abs=0.06)


def test_odd_frames_that_come_back_are_counted_and_not_listed_one_by_one():
    p = pan(N)
    for i in (20, 26, 33, 40):
        p[i, H // 2:] = 0
    r = run(p)
    assert kinds(r) == [("review", "flicker")] and "comes back, 4 times" in r.findings[0].message
    assert (r.findings[0].start_frame, r.findings[0].end_frame) == (20, 40)


def test_a_small_odd_patch_does_not_become_a_step_of_the_whole_picture():
    p = pan(N)
    p[30, 100:150, 100:160] = (0, 200, 0)
    assert not any("stays that way" in f.message for f in run(p).findings)


def test_a_faint_flicker_on_a_smooth_background_is_found():
    # When the patch goes dark it looks just like the picture beside it.
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    p = np.repeat((110 + x / 12 + y / 16)[None, :, :, None], N, 0).repeat(3, -1)
    for beat in ([i % 2 for i in range(N)], [i // 3 % 2 for i in range(N)]):
        r = run(lit(p, [6 * b for b in beat], (0.4, 0.4, 0.1, 0.2)))
        assert kinds(r) == [("fail", "flicker")]
        x0, y0, w, h = r.findings[0].region
        assert abs(x0 - 0.4) < 0.05 and abs(y0 - 0.4) < 0.08 and w < 0.2 and h < 0.3


@pytest.mark.parametrize("each", [1, 2])
@pytest.mark.parametrize("size, reach, period", [(12, 6, 4), (20, 10, 8), (30, 4, 3), (16, 24, 10)])
def test_a_small_thing_that_swings_on_a_smooth_background_does_not_fail(size, reach, period, each):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    p = np.repeat((110 + x / 12 + y / 16)[None, :, :, None], N, 0).repeat(3, -1)
    for i in range(N):
        middle = W / 2 + reach * np.sin(2 * np.pi * (i // each * each) / period + 0.4)
        inside = np.clip(size - np.hypot(x - middle, y - H / 2), 0, 1)[..., None]
        p[i] = p[i] * (1 - inside) + np.float32([190, 150, 120]) * inside
    assert run(p).verdict != "FAIL"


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
    # A generous limit decides only what fails. The drift is still worth a look.
    r = run(p, max_drift=20)
    assert kinds(r) == [("review", "drift")] and r.findings[0].limit == Settings().drift_brightness


def test_the_drift_limit_of_the_user_also_covers_contrast():
    p = pan(72)
    p = (p - p.mean()) * np.linspace(1, 0.65, 72)[:, None, None, None] + p.mean()
    r = run(p)
    assert kinds(r) == [("review", "drift")] and r.findings[0].details["what"] == "contrast"
    assert kinds(run(p, max_drift=10)) == [("fail", "drift")]
    assert kinds(run(p, max_drift=60)) == [("review", "drift")]


def test_a_fade_at_the_end_does_not_hide_drift():
    p = lit(pan(96), np.linspace(0, 9, 96))
    p[80:] *= np.linspace(1, 0, 16)[:, None, None, None]
    r = run(p)
    drift = [f for f in r.findings if f.kind == "drift"]
    assert len(drift) == 1 and drift[0].start_frame == 0 and 76 <= drift[0].end_frame <= 81
    assert "part of the shot" in drift[0].message and "fade" in seen(r)


def test_what_is_left_beside_the_longest_clear_part_is_said():
    p = lit(pan(120), np.linspace(0, 9, 120))
    r = check_frames(as_frames(p), FPS, Settings(ignore=((3.0, 3.4),)))
    assert any(f.kind == "drift" and f.end_frame <= 72 for f in r.findings)
    assert any("Slow drift between 3.0 and" in x or "Slow drift between 2.9 and" in x for x in r.not_measured)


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
    # Fewer than 8 frames cannot show a flicker, so a clean result would say too much.
    for n in range(2, 12):
        assert check_frames(as_frames(pan(n)), FPS).verdict == ("REVIEW" if n < 8 else "PASS")


def test_settings():
    s = Settings(ignore=[(1, 2)], max_drift=5)
    assert Settings.from_dict(s.to_dict()) == s
    for wrong in ({"nonsense": 1}, {"max_drift": -1}, {"ignore": [(2, 1)]}, {"working_size": 5}, {"flicker_frame": 0}):
        with pytest.raises(ValueError):
            Settings.from_dict(wrong)


def test_a_clip_that_could_hardly_be_measured_does_not_pass():
    r = run(pan(5))
    assert kinds(r) == [("review", "incomplete")] and "Checked for flicker: 0 %" in r.findings[0].message
    # A pan so fast that nothing can be followed, with a flicker that is lost in it.
    rng = np.random.default_rng(3)
    wild = np.stack([pan(1, seed=int(k))[0] for k in rng.integers(10, 90, 40)])
    r = run(wild)
    assert r.verdict == "REVIEW" and "incomplete" in {f.kind for f in r.findings}


def test_normal_clips_and_marked_parts_are_not_called_incomplete():
    assert not run(pan(12)).findings
    r = check_frames(as_frames(pan(48)), FPS, Settings(ignore=((0.0, 1.5),)))
    assert r.verdict == "PASS"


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


def eased(seconds, rest=0.0, turn=False, speed=60.0, ease=0.7, fps=24):
    """Where a camera is in each frame when it slows down, rests in the middle, and speeds up again."""
    def travelled(u):  # the way covered u seconds after standing still
        u = np.maximum(u, 0)
        part = np.minimum(u / ease, 1)
        return speed * (ease * part ** 2 / 2 + np.maximum(u - ease, 0))

    t = np.arange(round(seconds * fps)) / fps - seconds / 2
    before, after = travelled(-t - rest / 2), travelled(t - rest / 2)
    x = -before + (-after if turn else after)
    return x - x.min()


def moved(where):
    """The picture seen from each place in ``where``, in pixels."""
    return pan(len(where), speed=1, picture_of=lambda i: where[i])


def frozen(where, first, repeats, jump=False):
    """The same move with one frame that stays. With ``jump`` the move goes on behind it."""
    if jump:
        return np.concatenate([where[:first + 1], np.full(repeats, where[first]), where[first + repeats + 1:]])
    return np.concatenate([where[:first + 1], np.full(repeats, where[first]), where[first + 1:]])


def through_codec(folder, pictures, compressed, fps=24):
    if not compressed:
        return run(pictures, fps=fps)
    return check(write_video(folder / "clip.mp4", as_frames(pictures), fps=fps, quality=23))


def holds_of(report):
    return [(f.level, f.start_frame, f.end_frame) for f in report.findings if f.kind == "hold"]


def one_failed_hold(report, first, last):
    """Compression can hide or add one repeated frame at either end."""
    found = holds_of(report)
    return len(found) == 1 and found[0][0] == "fail" and abs(found[0][1] - first) <= 1 and abs(found[0][2] - last) <= 1


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("fps", [16, 30])
@pytest.mark.parametrize("turn, rest", [(True, 0.0), (False, 0.12), (False, 0.4)])
def test_a_move_that_eases_to_a_rest_and_away_again_never_fails(tmp_path, turn, rest, fps, compressed):
    r = through_codec(tmp_path, moved(eased(3.4, rest, turn, fps=fps)), compressed, fps)
    assert not [h for h in holds_of(r) if h[0] == "fail"]
    if not compressed:
        assert r.verdict == "PASS"


def test_an_eased_turn_is_named():
    r = run(moved(eased(3.4, 0.0, turn=True, fps=16)), fps=16)
    assert r.verdict == "PASS" and any("slows to a rest" in x.message for x in r.lookalikes)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("jump", [False, True])
def test_a_freeze_at_full_speed_fails(tmp_path, jump, compressed):
    r = through_codec(tmp_path, moved(frozen(np.arange(70) * 3.0, 30, 4, jump)), compressed)
    assert one_failed_hold(r, 30, 34)


@pytest.mark.parametrize("compressed", [False, True])
def test_a_freeze_in_slow_motion_is_not_excused(tmp_path, compressed):
    r = through_codec(tmp_path, moved(frozen(np.arange(70) * 0.7, 30, 5)), compressed)
    assert one_failed_hold(r, 30, 35)


@pytest.mark.parametrize("compressed", [False, True])
def test_a_freeze_while_the_move_slows_down_is_not_excused(tmp_path, compressed):
    # At frame 36 the camera has lost half of its speed, but it is still far from standing still.
    speed = np.concatenate([np.full(24, 4.0), np.linspace(4, 0.1, 25), np.full(20, 0.1)])
    r = through_codec(tmp_path, moved(frozen(np.cumsum(speed), 36, 5)), compressed)
    assert one_failed_hold(r, 36, 41)


@pytest.mark.parametrize("quality", [18, 21, 24, 25, 27, 29, 31])
def test_a_freeze_is_found_at_any_usual_compression(tmp_path, quality):
    # The encoder finishes the frozen picture over one or two more frames. That looks like slowing down.
    speed = np.concatenate([np.full(24, 4.0), np.linspace(4, 0.1, 25), np.full(20, 0.1)])
    where = frozen(np.cumsum(speed), 36, 5)
    r = check(write_video(tmp_path / "clip.mp4", as_frames(moved(where)), fps=24, quality=quality))
    assert one_failed_hold(r, 36, 41)


@pytest.mark.parametrize("fps, length, quality, speed, start", [(16, 5, 30, 2.4, 30), (16, 7, 27, 2.4, 30), (16, 7, 30, 4.2, 32), (24, 5, 27, 4.2, 32), (24, 7, 27, 4.2, 32)])
def test_a_compressed_freeze_in_a_slowing_move_is_at_least_a_review(tmp_path, fps, length, quality, speed, start):
    # Compression spreads the jump over two frames, so neither end of the freeze looks sharp.
    steps = np.concatenate([np.full(24, speed), np.linspace(speed, 0.1, 24), np.full(14, 0.1)])
    where = frozen(np.cumsum(steps), start, length)
    found = holds_of(check(write_video(tmp_path / "clip.mp4", as_frames(moved(where)), fps=fps, quality=quality)))
    assert any(level in ("fail", "review") and a <= start + 2 and b >= start + length - 2 for level, a, b in found)


def test_a_freeze_after_an_eased_stop_is_a_review():
    # The camera comes to rest by itself, but then leaves at full speed.
    where = eased(3.4, 0.25, fps=24)
    middle = len(where) // 2
    where = np.concatenate([where[:middle], where[middle] + 2.5 * np.arange(1, 30)])
    assert not [h for h in holds_of(run(moved(where))) if h[0] == "fail"]


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("seconds, fps", [(1.5, 24), (3, 24), (2, 50)])
def test_a_long_stop_is_never_passed_over(tmp_path, seconds, fps, compressed):
    # Without a jump behind it, the pause can be meant, so this is a review and not a fail.
    k, step = round(seconds * fps), 72 / fps
    r = through_codec(tmp_path, moved(frozen(np.arange(round(2.5 * fps)) * step, fps, k)), compressed, fps)
    assert [h[0] for h in holds_of(r)] == ["review"]
    f = next(f for f in r.findings if f.kind == "hold")
    assert abs(f.start_frame - fps) <= 1 and abs(f.end_frame - fps - k) <= 1
    assert "stops dead for" in f.message and "goes on from the same place" in f.message


@pytest.mark.parametrize("compressed", [False, True])
def test_a_long_freeze_with_a_jump_behind_it_fails(tmp_path, compressed):
    move = np.arange(100) * 1.5
    r = through_codec(tmp_path, moved(np.concatenate([move[:24], np.full(41, move[24]), move[25:60] + 14])), compressed)
    assert one_failed_hold(r, 24, 64)


def test_one_thing_that_rests_for_long_in_a_still_picture_does_not_fail():
    # As in titles and screen recordings, with and without a jump after the rest.
    for go_on in (20, 25):
        r = run(ball(80, lambda i: i if i <= 20 else 20 if i <= 60 else i - 60 + go_on))
        assert [h[0] for h in holds_of(r)] == ["review"]


@pytest.mark.parametrize("compressed", [False, True])
def test_a_long_rest_that_the_move_eases_into_and_out_of_passes(tmp_path, compressed):
    r = through_codec(tmp_path, moved(eased(4.6, 2.0)), compressed)
    assert not [h for h in holds_of(r) if h[0] == "fail"]
    if not compressed:
        assert r.verdict == "PASS"


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("at_start", [False, True])
def test_a_smooth_picture_that_stands_still_beside_a_cut(tmp_path, at_start, compressed):
    # More than half of such a picture hardly changes while it moves.
    y = np.linspace(0, 1, H)[None, :, None, None]
    p = pan(72, speed=3, picture_of=lambda i: max(0, i - 24) if at_start else min(i, 47))
    p = 115 + (p - 115) * np.where(y > 0.6, 1, 0.06)
    r = through_codec(tmp_path, p, compressed)
    assert [h[0] for h in holds_of(r)] == ["review"]
    assert ("at the start" if at_start else "at the end") in r.findings[0].message


@pytest.mark.parametrize("ends", ["in", "out"])
def test_a_move_that_eases_out_of_or_into_a_rest_beside_a_cut_passes(ends):
    where = eased(4.8, 2.4)[:len(eased(4.8, 2.4)) // 2] if ends == "in" else eased(4.8, 2.4)[len(eased(4.8, 2.4)) // 2:]
    assert not holds_of(run(moved(where - where.min())))


def test_all_frames_of_a_freeze_in_a_soft_slow_pan_are_counted():
    # Compression repairs the last frames of the freeze a little, which is far less than the pan moves.
    p = soft(72, 0.4, texture=1)
    at = [min(i, 30) if i <= 36 else i for i in range(72)]
    p = np.stack([p[i] for i in at])
    for i, share in ((35, 0.12), (36, 0.2)):
        p[i] = p[30] * (1 - share) + p[31] * share
    holds = holds_of(run(p))
    assert holds == [("fail", 30, 36)]


@pytest.mark.parametrize("fps, period", [(24, 24), (24, 32), (30, 30)])
def test_slow_pulsing_light_is_not_called_repeated_frames(fps, period):
    # At the turning points the light stands still. Rounded to whole steps, as in a real file.
    n = 4 * period
    light = np.round(12 * np.sin(2 * np.pi * np.arange(n) / period)) / 2.55
    r = run(lit(pan(n, speed=0.3), light), fps=fps)
    assert not holds_of(r) and not any("repeat" in f.message for f in r.findings)


def test_a_freeze_in_pulsing_light_is_still_found():
    at = [min(i, 40) if i <= 46 else i - 6 for i in range(90)]
    p = lit(pan(90, speed=1.5), 5 * np.sin(2 * np.pi * np.arange(90) / 30))
    one_failed_hold(run(np.stack([p[i] for i in at])), 40, 46)


def test_many_single_repeats_are_explained_without_a_false_cause():
    rng = np.random.default_rng(5)
    at, i = [], 0
    while len(at) < 96:
        at += [i] * (2 if rng.random() < 0.3 else 1)
        i += 1
    text = " ".join(f.message for f in run(pan(96, picture_of=lambda k: at[k])).findings)
    assert "single frames repeat" in text and "whole pixels" in text


@pytest.mark.parametrize("k", [4, 12])
@pytest.mark.parametrize("compressed", [False, True])
def test_frames_that_play_twice_are_found(tmp_path, k, compressed):
    p = np.stack([x for x in pan(72)])[[i if i < 36 else i - k for i in range(72)]]
    r = through_codec(tmp_path, p, compressed)
    assert kinds(r) == [("review", "join")]
    f = r.findings[0]
    assert (f.start_frame, f.end_frame, f.measured) == (35, 36, k) and f.details["what"] == "replay"
    assert "cut" not in seen(r) and f.evidence_frames == [36 - k, 35, 36, 35 + k]


def test_a_camera_that_swings_back_does_not_play_frames_twice():
    swing = [i if i <= 30 else 60 - i for i in range(60)]
    assert not any(f.kind == "join" for f in run(pan(60, picture_of=lambda i: swing[i])).findings)


def test_long_shots_are_measured_in_parts_with_the_same_numbers():
    rng = np.random.default_rng(1)
    change, level, weight = rng.normal(0, 1, (2300, 40)), rng.uniform(0, 90, (2300, 40)), rng.random((2300, 40)) > 0.1
    whole = fit_exposure(change, level, weight)
    parts = [fit_exposure(change[a:a + 500], level[a:a + 500], weight[a:a + 500]) for a in range(0, 2300, 500)]
    for x, pieces in zip(whole, zip(*parts)):
        np.testing.assert_array_equal(x, np.concatenate(pieces))


def test_a_finished_track_keeps_no_pictures():
    track = Track()
    for i, x in enumerate(as_frames(pan(10))):
        track.add(x, i / 24)
    track.finish()
    assert not track._rows and track._last is None and track._comparer is None
    np.testing.assert_array_equal(track.light(2, 7), track.level(2, 7)[..., 0])
