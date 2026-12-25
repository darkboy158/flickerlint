"""The MCP server, through a real client that starts it as a separate process and talks over stdio."""

import base64
import io
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

import flickerlint.mcp_server as server

SRC = str(Path(__file__).parents[1] / "src")


def test_without_the_package_it_says_what_to_install(monkeypatch, capsys):
    monkeypatch.setattr(server, "MCPServer", None)
    assert server.main() == 3
    shown = capsys.readouterr()
    assert 'pip install "flickerlint[mcp]' in shown.err and shown.out == ""


needs_mcp = pytest.mark.skipif(server.MCPServer is None, reason="needs version 2 of the mcp package (Python 3.11+)")


def make_clip(path, frames=48, flicker=(), start=0, offset=0.0):
    """A patterned picture that pans slowly. Listed frames are clearly brighter."""
    y, x = np.mgrid[0:180, 0:320].astype(np.float32)
    with av.open(str(path), "w") as box:
        stream = box.add_stream("mpeg4", rate=24)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 320, 180, "yuv420p"
        codec.bit_rate, codec.time_base = 6_000_000, Fraction(1, 24)
        for i in range(frames):
            wave = 110 + 45 * np.sin((x + start + i) / 23) * np.cos(y / 17) + (22 if i in flicker else 0) + offset
            rgb = np.stack([wave, wave * 0.9 + 10, wave * 0.8 + 20], axis=-1).clip(0, 255).astype(np.uint8)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        box.mux(stream.encode(None))
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clips")
    make_clip(folder / "steady.mp4")
    make_clip(folder / "flicker.mp4", flicker=range(12, 36, 2))
    make_clip(folder / "brighter.mp4", start=48, offset=25)  # goes on where steady.mp4 stops
    (folder / "list.mp4").write_text("#EXTM3U\n#EXTINF:1,\nsteady.mp4\n", encoding="utf-8")
    (folder / "words.mp4").write_text("this is not a video", encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def answers(clips):
    """Every call of this module in one session, because starting a server takes a while."""
    if server.MCPServer is None:
        pytest.skip("needs version 2 of the mcp package")
    import anyio
    from mcp import Client, StdioServerParameters

    path = lambda name: str(clips / name)  # noqa: E731
    calls = {
        "steady": ("check_clip", {"path": path("steady.mp4")}),
        "flicker": ("check_clip", {"path": path("flicker.mp4")}),
        "frames": ("show_finding", {"path": path("flicker.mp4"), "number": 1}),
        "no such finding": ("show_finding", {"path": path("flicker.mp4"), "number": 99}),
        "marked": ("check_clip", {"path": path("flicker.mp4"), "ignore": [[0, 2]]}),
        "join": ("compare_join", {"path_a": path("steady.mp4"), "path_b": path("brighter.mp4"), "show_frames": True}),
        "missing": ("check_clip", {"path": path("missing.mp4")}),
        "address": ("check_clip", {"path": "https://example.com/clip.mp4"}),
        "playlist": ("check_clip", {"path": path("list.mp4")}),
        "words": ("check_clip", {"path": path("words.mp4")}),
        "bad range": ("check_clip", {"path": path("steady.mp4"), "ignore": [[2, 1]]}),
        "bad drift": ("check_clip", {"path": path("steady.mp4"), "max_drift": -1}),
        "bad number": ("show_finding", {"path": path("steady.mp4"), "number": 0}),
    }

    async def session():
        env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
        start = StdioServerParameters(command=sys.executable, args=["-m", "flickerlint.mcp_server"], env=env)
        async with Client(start, read_timeout_seconds=100) as client:
            tools = (await client.list_tools()).tools
            return client.instructions, tools, {k: await client.call_tool(*v) for k, v in calls.items()}

    before = {f.name: f.stat().st_mtime_ns for f in clips.iterdir()}
    result = anyio.run(session)
    assert {f.name: f.stat().st_mtime_ns for f in clips.iterdir()} == before, "the server changed the folder"
    return result


def words(result):
    return "\n".join(b.text for b in result.content if b.type == "text")


@needs_mcp
def test_three_tools_that_only_read(answers):
    instructions, tools, _ = answers
    assert [t.name for t in tools] == ["check_clip", "show_finding", "compare_join"]
    for t in tools:
        assert t.annotations.read_only_hint and not t.annotations.destructive_hint and not t.annotations.open_world_hint
        assert all("description" in p for p in t.input_schema["properties"].values())
        assert "Use this" in t.description
    assert "does not mean the video is good" in instructions
    assert all('not the same as "good' in " ".join(t.description.split()) for t in tools if t.name != "show_finding")


@needs_mcp
def test_check_gives_short_text_and_the_same_as_data(answers):
    result = answers[2]["flicker"]
    data = result.structured_content
    assert not result.is_error
    assert set(data) == set(server.Result.__dataclass_fields__)
    assert data["file"] == "flicker.mp4" and data["frames"] == 48 and data["width"] == 320
    assert words(result).startswith(data["verdict"])
    assert len(json.dumps(data)) + len(words(result)) < 8000


@needs_mcp
def test_real_flicker_fails_and_its_frames_can_be_seen(answers):
    _, _, got = answers
    assert got["flicker"].structured_content["verdict"] == "FAIL"
    assert "flicker" in {f["kind"] for f in got["flicker"].structured_content["findings"]}
    assert got["steady"].structured_content["verdict"] == "PASS"
    images = [b for b in got["frames"].content if b.type == "image"]
    assert len(images) >= 3 and "Difference. The difference between frame" in words(got["frames"])
    for image in images:
        assert image.mime_type == "image/jpeg"
        with av.open(io.BytesIO(base64.b64decode(image.data))) as box:
            assert next(box.decode(video=0)).width <= server.IMAGE_WIDTH
    assert sum(len(b.data) for b in images) < 700_000


@needs_mcp
def test_marked_ranges_are_accepted(answers):
    assert answers[2]["marked"].structured_content["verdict"] != "FAIL"


@needs_mcp
def test_join_with_a_jump_is_not_a_pass(answers):
    data = answers[2]["join"].structured_content
    assert data["file"] == "steady.mp4 + brighter.mp4" and data["verdict"] == "FAIL"
    assert "End: frame 47" in words(answers[2]["join"]) and "Start: frame 0" in words(answers[2]["join"])
    assert sum(b.type == "image" for b in answers[2]["join"].content) == 5


@needs_mcp
@pytest.mark.parametrize("call, said", [
    ("no such finding", "There is no finding 99."),
    ("missing", "There is no file or folder at"),
    ("address", "There is no file or folder at"),
    ("playlist", "is a playlist or text file, not a video"),
    ("words", "words.mp4"),
    ("bad range", "end after it starts"),
    ("bad drift", "greater than 0"),
    ("bad number", "greater than or equal to 1"),
])
def test_problems_are_plain_sentences(answers, call, said):
    result = answers[2][call]
    assert result.is_error and said in words(result)
    assert "Traceback" not in words(result) and "crash" not in words(result)


def test_a_changed_file_is_checked_again(tmp_path):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"one")
    before = server._state(clip)
    clip.write_bytes(b"two more")
    os.utime(clip, ns=(1, 1))
    assert server._state(clip) != before


@needs_mcp
@pytest.mark.parametrize("path", [
    "\\\\server\\share\\a.mp4", "//server/share/a.mp4", " \\/server/a.mp4", "\\\\?\\UNC\\server\\a.mp4",
    *(["\\??\\UNC\\server\\share\\a.mp4", "/??/UNC/server/share/a.mp4", " \\??\\UNC\\server\\a.mp4"] if os.name == "nt" else [])])
def test_network_paths_are_refused_before_they_are_touched(path, monkeypatch):
    monkeypatch.setattr(server.Path, "exists", lambda self: pytest.fail("the path was opened"))
    with pytest.raises(server.ToolError, match="Network paths"):
        server._local(path)


@needs_mcp
def test_a_long_video_is_refused_at_once(tmp_path, monkeypatch):
    clip = tmp_path / "long.mp4"
    clip.write_bytes(b"x")
    monkeypatch.setattr(server, "_minutes", lambda path: 42.0)
    with pytest.raises(server.ToolError, match="42 minutes long"):
        server._local(str(clip))


@needs_mcp
def test_a_long_image_folder_is_refused_at_once(tmp_path, monkeypatch):
    for i in range(3):
        (tmp_path / f"a.{i:04d}.png").write_bytes(b"x")
    assert server._minutes(tmp_path) == pytest.approx(3 / 24 / 60)
    server._local(str(tmp_path))
    monkeypatch.setattr(server, "MAX_MINUTES", 0)
    with pytest.raises(server.ToolError, match="minutes long"):
        server._local(str(tmp_path))
