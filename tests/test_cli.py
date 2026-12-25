import json
import subprocess
import sys

import pytest

from flickerlint import cli
from tests.engine_clips import as_frames, flicker, lit, pan, write_video


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clips")
    p = pan(60)
    return {
        "clean": write_video(folder / "clean.mp4", as_frames(p)),
        "flicker": write_video(folder / "flicker.mp4", as_frames(lit(p, flicker(60, 24, 44, 5)))),
        "drift": write_video(folder / "drift.mp4", as_frames(lit(p, [i / 8 for i in range(60)]))),
        "next": write_video(folder / "next.mp4", as_frames(pan(100)[60:] + 12)),
    }


def test_exit_codes(clips, capsys):
    assert cli.main(["check", clips["clean"]]) == 0
    assert "PASS" in capsys.readouterr().out
    assert cli.main(["check", clips["flicker"]]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert cli.main(["check", clips["drift"]]) == 2
    assert cli.main(["check", clips["drift"], "--max-drift", "3"]) == 1
    assert cli.main(["check", clips["flicker"], "--ignore", "0.9-2.0"]) == 0


def test_the_worst_file_decides_and_the_others_are_still_checked(clips, capsys, tmp_path):
    assert cli.main(["check", clips["clean"], clips["drift"], "--quiet"]) == 2
    assert cli.main(["check", clips["flicker"], clips["drift"], "--quiet"]) == 1
    capsys.readouterr()
    assert cli.main(["check", str(tmp_path / "missing.mp4"), clips["flicker"], "--quiet"]) == 3
    out, err = capsys.readouterr()
    assert out.startswith("FAIL") and "missing.mp4" in err and "Traceback" not in err


def test_written_files(clips, tmp_path, capsys):
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    assert cli.main(["check", clips["flicker"], "--html", str(page), "--json", str(data)]) == 1
    found = json.loads(data.read_text(encoding="utf-8"))
    assert found["verdict"] == "FAIL" and found["findings"][0]["kind"] == "flicker"
    assert found["source"] == "flicker.mp4"  # no private folders
    assert "data:image" in page.read_text(encoding="utf-8")
    cli.main(["check", clips["clean"], clips["flicker"], "--json", str(data), "--quiet"])
    assert (tmp_path / "r-1.json").exists() and (tmp_path / "r-2.json").exists()


def test_join_and_loop(clips, tmp_path, capsys):
    page = tmp_path / "join.html"
    assert cli.main(["join", clips["clean"], clips["next"], "--html", str(page)]) == 1
    assert page.read_text(encoding="utf-8").count("data:image") >= 4  # frames of both files
    assert cli.main(["loop", clips["clean"]]) in (1, 2)


@pytest.mark.parametrize("args", [
    [], ["check"], ["nonsense"], ["check", "x.mp4", "--ignore", "5"], ["check", "x.mp4", "--ignore", "3-2"],
    ["check", "x.mp4", "--max-drift", "0"], ["join", "only-one.mp4"],
])
def test_wrong_use_ends_with_3(args, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(args)
    assert stop.value.code == 3
    assert "flickerlint" in capsys.readouterr().err


def test_a_folder_that_is_not_there(clips, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["check", clips["clean"], "--json", str(tmp_path / "no" / "r.json")])
    assert stop.value.code == 3 and "there is no folder" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--html", "--json"])
def test_a_forgotten_file_name_does_not_overwrite_a_video(clips, tmp_path, option, capsys):
    video = tmp_path / "keep.mp4"
    video.write_bytes(b"precious")
    with pytest.raises(SystemExit) as stop:
        cli.main(["check", option, str(video), clips["clean"]])
    assert stop.value.code == 3 and "must be a file name that ends in" in capsys.readouterr().err
    assert video.read_bytes() == b"precious"


def test_the_verdict_is_printed_even_if_the_page_cannot_be_written(clips, tmp_path, capsys):
    (tmp_path / "taken-1.html").mkdir()
    assert cli.main(["check", clips["clean"], clips["flicker"], "--html", str(tmp_path / "taken.html"), "--quiet"]) == 3
    out, err = capsys.readouterr()
    assert out.startswith("PASS") and "FAIL" in out and err.startswith("flickerlint: ") and "Traceback" not in err
    assert (tmp_path / "taken-2.html").is_file()


def test_patterns_that_the_shell_did_not_fill_in(clips, capsys):
    folder = clips["clean"].replace("clean.mp4", "")
    assert cli.main(["check", folder + "*l*.mp4", "--quiet"]) == 1
    assert [x.split()[1] for x in capsys.readouterr().out.splitlines()] == ["clean.mp4", "flicker.mp4"]
    assert cli.main(["check", folder + "none*.mp4"]) == 3


def test_a_file_that_was_cut_short_is_not_a_pass(tmp_path, capsys):
    whole = write_video(tmp_path / "whole.mp4", as_frames(pan(60)), index_first=True)
    data = open(whole, "rb").read()
    short, page = tmp_path / "short.mp4", tmp_path / "short.html"
    short.write_bytes(data[:len(data) * 9 // 10])
    assert cli.main(["check", str(short), "--html", str(page)]) == 2
    text = capsys.readouterr().out
    assert "not fully checked" in text and "promises 60 frames" in " ".join(text.split()) and "The limit is" not in text
    assert "Not fully checked" in page.read_text(encoding="utf-8")


def test_a_bug_is_not_a_verdict(clips, monkeypatch, capsys):
    monkeypatch.setattr(cli.engine, "check", lambda *a: 1 / 0)
    assert cli.main(["check", clips["clean"]]) == 3
    assert "this is a bug in flickerlint, not a verdict" in capsys.readouterr().err


def test_python_dash_m(tmp_path):
    done = subprocess.run([sys.executable, "-m", "flickerlint", "check", str(tmp_path / "missing.mp4")],
                          capture_output=True, text=True, env=_env())
    assert done.returncode == 3 and done.stderr.count("\n") == 1 and "Traceback" not in done.stderr


def _env():
    import os
    from pathlib import Path

    src = str(Path(cli.__file__).resolve().parent.parent)
    return {**os.environ, "PYTHONPATH": src}
