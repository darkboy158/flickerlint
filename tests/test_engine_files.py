"""Reading files, joins and loops."""

import re

import numpy as np
import pytest

from flickerlint import ReadError, Settings, check, check_join, check_loop, read_frames
from tests.engine_clips import as_frames, flicker, lit, pan, write_images, write_video


@pytest.fixture(scope="module")
def shot():
    """One long shot with a steady camera. The tests cut it into pieces."""
    return pan(130)


def video(tmp_path, name, picture, **more):
    return write_video(tmp_path / name, as_frames(picture), **more)


def test_a_video_file(tmp_path, shot):
    r = check(video(tmp_path, "clean.mp4", shot[:48]))
    assert r.verdict == "PASS" and r.frames == 48 and r.fps == pytest.approx(24)
    assert r.media["codec"] == "h264" and r.media["bit_depth"] == 8 and "assumed" in r.media["color_matrix"]
    r = check(video(tmp_path, "bad.mp4", lit(shot[:60], flicker(60, 20, 44, 4))))
    assert r.verdict == "FAIL" and abs(r.findings[0].start_frame - 20) <= 2


def test_a_folder_of_numbered_images(tmp_path, shot):
    folder = write_images(tmp_path / "shot", as_frames(lit(shot[:40], flicker(40, 10, 30, 5))))
    r = check(folder)
    assert r.verdict == "FAIL" and r.frames == 40 and r.media["kind"] == "images"
    (folder / "shot.1020.png").unlink()
    assert any("missing" in x for x in check(folder).not_measured)


def test_stored_times_are_used(tmp_path, shot):
    # The second half plays at half speed. Frame numbers alone would give wrong times.
    times = [i / 24 if i < 30 else 30 / 24 + (i - 30) / 12 for i in range(60)]
    r = check(video(tmp_path, "uneven.mp4", lit(shot[:60], flicker(60, 36, 56, 5)), times=times))
    f = r.findings[0]
    assert f.level == "fail" and f.start_time == pytest.approx(times[f.start_frame], abs=0.005)
    assert r.media["variable_frame_rate"] and any("variable frame rate" in x for x in r.not_measured)


def test_read_frames_gives_the_asked_frames(tmp_path, shot):
    p = video(tmp_path, "clean.mp4", shot[:48])
    got = read_frames(p, [0, 7, 47, 48, 999], max_width=320)
    assert sorted(got) == [0, 7, 47]
    for i, picture in got.items():
        errors = [np.abs(picture.astype(float) - shot[j]).mean() for j in (max(i - 1, 0), i, min(i + 1, 47))]
        assert min(errors) == errors[1] and picture.dtype == np.uint8


def test_problem_files_give_one_plain_sentence(tmp_path, shot):
    (tmp_path / "empty.mp4").write_bytes(b"")
    (tmp_path / "text.mp4").write_text("this is not a video")
    (tmp_path / "folder").mkdir()
    write_video(tmp_path / "sound.m4a", None, audio=True)
    video(tmp_path, "one.mp4", shot[:1])
    whole = (tmp_path / "whole.mp4")
    write_video(whole, as_frames(shot[:30]))
    (tmp_path / "cut.mp4").write_bytes(whole.read_bytes()[:3000])
    for name, words in (("nowhere.mp4", "no file"), ("empty.mp4", "empty"), ("text.mp4", "not a video"),
                        ("folder", "no numbered images"), ("sound.m4a", "only sound"), ("one.mp4", "only one frame"),
                        ("cut.mp4", "damaged")):
        with pytest.raises(ReadError, match=words) as problem:
            check(tmp_path / name)
        assert re.fullmatch(r"[^\n]+\.", str(problem.value)) and str(tmp_path) not in str(problem.value)


def join(tmp_path, a, b):
    return check_join(video(tmp_path, "a.mp4", a), video(tmp_path, "b.mp4", b))


def test_a_clean_join_passes(tmp_path, shot):
    assert join(tmp_path, shot[:40], shot[40:80]).verdict == "PASS"


def test_a_brightness_step_at_a_join(tmp_path, shot):
    r = join(tmp_path, shot[:40], shot[40:80] + 2.55 * 4)
    assert r.verdict == "FAIL"
    f = r.findings[0]
    assert f.kind == "join" and f.details["what"] == "brightness" and f.measured == pytest.approx(4, abs=1)
    assert (f.start_frame, f.end_frame) == (39, 40)
    assert (f.details["frame_a"], f.details["frame_b"]) == (39, 0)
    assert r.media["frames_a"] == 40


@pytest.mark.parametrize("many", [1, 4])
def test_frames_that_play_twice_at_a_join(tmp_path, shot, many):
    r = join(tmp_path, shot[:40], shot[40 - many:80])
    assert [(f.level, f.details["what"], f.measured) for f in r.findings] == [("fail", "repeat", many)]


def test_a_different_picture_is_a_review(tmp_path, shot):
    r = join(tmp_path, shot[:30], pan(30, seed=2))
    assert r.verdict == "REVIEW" and r.findings[0].details["what"] == "picture"


def test_different_frame_rates_are_mentioned(tmp_path, shot):
    a, b = video(tmp_path, "a.mp4", shot[:30]), video(tmp_path, "b.mp4", shot[30:60], fps=30)
    assert any("frame rates differ" in x for x in check_join(a, b).not_measured)


def test_loops(tmp_path, shot):
    there_and_back = np.concatenate([shot[:31], shot[29:0:-1]])
    assert check_loop(video(tmp_path, "good.mp4", there_and_back)).verdict == "PASS"
    r = check_loop(video(tmp_path, "twice.mp4", np.concatenate([there_and_back, there_and_back[:1]])))
    assert r.verdict == "FAIL" and r.findings[0].details["what"] == "repeat"
    assert r.findings[0].details["frame_b"] == 0
    r = check_loop(video(tmp_path, "brighter.mp4", lit(there_and_back, np.linspace(0, 5, len(there_and_back)))))
    assert r.verdict == "FAIL" and r.findings[0].details["what"] == "brightness"


@pytest.mark.parametrize("name", ["list.m3u8", "list.mp4", "list.mov", "list.txt"])
@pytest.mark.parametrize("text", [
    "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXTINF:2.0,\n{clip}\n#EXT-X-ENDLIST\n",
    "ffconcat version 1.0\nfile '{clip}'\n",
    "file '{clip}'\nfile '{clip}'\n",
    "\n\n  #EXTM3U\n#EXTINF:2.0,\n{clip}\n",
])
def test_playlists_are_refused_whatever_they_are_called(tmp_path, shot, name, text):
    video(tmp_path, "clip.mp4", shot[:12])
    (tmp_path / name).write_text(text.format(clip="clip.mp4"))
    for work in (check, check_loop, lambda p: read_frames(p, [0]), lambda p: check_join(p, p)):
        with pytest.raises(ReadError, match="not a video"):
            work(tmp_path / name)


def test_an_image_that_is_really_a_playlist_is_refused(tmp_path, shot):
    video(tmp_path, "clip.mp4", shot[:12])
    (tmp_path / "images").mkdir()
    for i in range(3):
        (tmp_path / "images" / f"a{i}.png").write_text("#EXTM3U\n#EXTINF:2.0,\n../clip.mp4\n#EXT-X-ENDLIST\n")
    with pytest.raises(ReadError, match="Could not read the image"):
        check(tmp_path / "images")


def test_the_format_list_alone_stops_playlists(tmp_path, shot, monkeypatch):
    from flickerlint import video as reader

    monkeypatch.setattr(reader, "_POINTERS", (b"\0never",))
    segment = write_video(tmp_path / "part.ts", as_frames(shot[:12]))
    (tmp_path / "list.mp4").write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXTINF:0.5,\npart.ts\n#EXT-X-ENDLIST\n")
    with pytest.raises(ReadError):
        check(tmp_path / "list.mp4")
    assert check(segment).frames == 12  # the part itself is an ordinary video


def cut_off(path, share):
    data = open(path, "rb").read()
    short = str(path).replace("whole", "short")
    with open(short, "wb") as f:
        f.write(data[:int(len(data) * share)])
    return short


@pytest.mark.parametrize("name", ["whole.mp4", "whole.mkv", "whole.avi"])
def test_a_cut_off_file_does_not_pass(tmp_path, shot, name):
    path = video(tmp_path, name, shot[:72], quality=20, index_first=name.endswith("mp4"))
    assert check(path).verdict == "PASS"
    r = check(cut_off(path, 0.8))  # the first frame alone is a large part of it
    assert r.verdict == "REVIEW" and r.frames < 60
    f = next(f for f in r.findings if f.kind == "incomplete" and "The file promises" in f.message)
    assert "could be read" in f.message and f.end_frame == r.frames - 1
    if name.endswith("mp4"):
        assert f"promises 72 frames, but only {r.frames} could be read" in f.message


def test_a_cut_off_file_is_named_in_joins_and_loops(tmp_path, shot):
    path = video(tmp_path, "whole.mp4", shot[:72], quality=20, index_first=True)
    short = cut_off(path, 0.8)
    assert "incomplete" in {f.kind for f in check_loop(short).findings}
    assert "incomplete" in {f.kind for f in check_join(short, path).findings}
    assert "incomplete" not in {f.kind for f in check_join(path, path).findings}


@pytest.mark.parametrize("name", ["whole.mkv", "whole.mov"])
def test_sound_that_goes_on_after_the_picture_is_no_cut_off_file(tmp_path, shot, name):
    assert check(video(tmp_path, name, shot[:48], sound=5)).verdict == "PASS"
    # The same for a picture that starts later than the sound.
    assert check(video(tmp_path, "late_" + name, shot[:48], sound=5, starts=1.5)).verdict == "PASS"


@pytest.mark.parametrize("n, fps", [(2, 24), (9, 24), (50, 30), (37, 12)])
def test_short_whole_files_promise_what_they_hold(tmp_path, shot, n, fps):
    for name in ("whole.mp4", "whole.mkv"):
        assert not any("promises" in f.message for f in check(video(tmp_path, name, shot[:n], fps=fps)).findings)


def test_one_long_gap_in_the_times_is_reported(tmp_path, shot):
    times = [i / 24 + (2 if i > 30 else 0) for i in range(72)]
    r = check(video(tmp_path, "gap.mp4", shot[:72], times=times))
    assert r.fps == pytest.approx(24, abs=0.2) and not r.media["variable_frame_rate"]
    assert [(f.level, f.kind, f.start_frame, f.end_frame) for f in r.findings] == [("review", "hold", 30, 31)]
    assert "stays on screen for 2.0 s" in r.findings[0].message
    marked = check(video(tmp_path, "gap.mp4", shot[:72], times=times), Settings(ignore=((1.0, 4.0),)))
    assert marked.verdict == "PASS"


def test_transparency_is_mentioned_only_where_there_is_some(tmp_path, shot):
    solid = np.concatenate([as_frames(shot[:12]), np.full((*shot[:12].shape[:3], 1), 255, np.uint8)], axis=3)
    half = solid.copy()
    half[:, :, 160:, 3] = 90
    assert not any("Transparency" in x for x in check(write_images(tmp_path / "solid", solid)).not_measured)
    assert any("Transparency" in x for x in check(write_images(tmp_path / "half", half)).not_measured)
