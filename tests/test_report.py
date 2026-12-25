"""The HTML, JSON and text reports."""

import io
import json
import re
from html.parser import HTMLParser

import av
import numpy as np
import pytest
from output_samples import finding, picture, pictures, report

from flickerlint import report as out
from flickerlint.model import Lookalike

VOID = {"meta", "img", "input", "br", "link"}
ALLOWED = {"html", "head", "meta", "title", "style", "body", "a", "header", "main", "footer", "section", "article",
           "div", "span", "p", "h1", "h2", "h3", "bdi", "b", "i", "u", "ol", "ul", "li", "img", "figure", "figcaption",
           "fieldset", "legend", "input", "label", "details", "summary", "dl", "dt", "dd", "br"}


class Page(HTMLParser):
    """Collects tags and text, and fails on tags that are closed in the wrong order."""

    def __init__(self, text):
        super().__init__()
        self.tags, self.open, self.words = [], [], []
        self.feed(text)
        self.close()
        assert not self.open

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        if self.open and self.open[-1] != "style":
            self.words.append(data)

    @property
    def text(self):
        return " ".join(" ".join(self.words).split())

    def all(self, tag):
        return [a for t, a in self.tags if t == tag]


def html_for(r, frames=None):
    text = out.render_html(r, pictures(out.frames_to_read(r)) if frames is None else frames)
    return text, Page(text)


def test_page_is_one_file_without_scripts_or_outside_links():
    text, page = html_for(report())
    assert "://" not in text and "url(" not in text and "@import" not in text
    assert {t for t, _ in page.tags} <= ALLOWED
    assert all(a["src"].startswith("data:image/jpeg;base64,") for a in page.all("img"))
    assert all(a["href"].startswith("#") for a in page.all("a"))
    policy = next(a["content"] for a in page.all("meta") if a.get("http-equiv") == "Content-Security-Policy")
    assert policy.startswith("default-src 'none'") and "script" not in policy


def test_page_can_be_used_by_keyboard_and_screen_reader():
    _, page = html_for(report())
    ids = [a["id"] for _, a in page.tags if "id" in a]
    assert len(ids) == len(set(ids))
    assert all(a["href"][1:] in ids for a in page.all("a"))
    assert {a["for"] for a in page.all("label")} == {a["id"] for a in page.all("input")}
    assert all(a.get("aria-labelledby") in ids for a in page.all("section") + page.all("article"))
    assert all("alt" in a for a in page.all("img"))
    assert page.all("html")[0]["lang"] == "en" and len(page.all("h1")) == 1
    # One choice is made in every compare view, or it would show nothing.
    assert sum("checked" in a for a in page.all("input")) == len(page.all("fieldset")) > 0


@pytest.mark.parametrize("levels, verdict", [((), "PASS"), (("note",), "PASS"), (("review", "note"), "REVIEW"),
                                             (("review", "fail"), "FAIL")])
def test_verdict_is_first_and_explained(levels, verdict):
    r = report([finding(level=v) for v in levels])
    text, page = html_for(r)
    assert page.text.startswith(f"{verdict}: cabin.mp4 - flickerlint")
    assert out.MEANING[verdict] in page.text and out.MEANING[verdict] in out.render_text(r)
    assert f'<body class="{verdict.lower()}">' in text


def test_pass_is_never_called_good():
    assert "does not mean the video is good" in out.MEANING["PASS"]
    assert "Never checked: hands" in html_for(report([], not_measured=[]))[1].text


def test_each_finding_says_when_where_and_how_much():
    _, page = html_for(report())
    for words in ("0:01.000 to 0:01.958", "Frames 24 to 47, shot 1", "Measured 3.84% of full brightness.",
                  "The limit is 1.2% of full brightness, so this is 3.2 times the limit.",
                  "Measured 8 repeated frames.", "Before frame 23", "During frame 25", "After frame 48",
                  "The whole picture changes at once.", "The edges, because the camera moves.", "max drift not set"):
        assert words in page.text, words


def test_findings_keep_their_number_and_fails_come_first():
    text, _ = html_for(report())
    assert re.findall(r'<article id="finding-(\d+)" class="(\w+)"', text) == [
        ("2", "fail"), ("3", "fail"), ("1", "review"), ("4", "note")]
    assert re.findall(r"^(\d+)\. (\w+)", out.render_text(report()), re.M) == [
        ("2", "FAIL"), ("3", "FAIL"), ("1", "REVIEW"), ("4", "NOTE")]


def test_text_from_outside_cannot_become_html():
    bad = '"><script>alert(1)</script><img src=x onerror=alert(1)>\'&amp;'
    r = report([finding(message=bad, unit=bad), finding(kind=bad, level="review")], source="C:\\clips\\" + bad + ".mp4",
               version=bad, lookalikes=[Lookalike(bad, 1, 2, 0.1, 0.2, bad)], not_measured=[bad],
               settings={bad: bad}, media={bad: [bad]})
    text, page = html_for(r)
    assert "<script" not in text and "<img src=x" not in text
    assert {t for t, _ in page.tags} <= ALLOWED
    assert not any(name.startswith("on") for _, a in page.tags for name in a)
    assert "<script>alert(1)" in page.text  # still shown, as plain text


def test_folders_and_direction_marks_are_left_out():
    r = report(source="/home/someone/private/a\u202egpj.mp4\x07")
    for text in (html_for(r)[0], out.render_text(r)):
        assert "private" not in text and "someone" not in text and "\u202e" not in text and "agpj.mp4" in text
    assert out.display_name(r"D:\x\one.mp4 + D:\y\two.mp4") == "one.mp4 + two.mp4"
    assert out.display_name("D:\\x\\frames\\") == "frames"


@pytest.mark.parametrize("r, frames", [
    (report(), {}),
    (report([], frames=0, duration=0.0, shots=[], lookalikes=[], fps=0.0, width=0, height=0), {}),
    (report([finding(limit=float("inf"))]), None),
    (report([finding(limit=0.0, measured=float("nan"))]), None),
    (report([finding(evidence=())]), None),
    (report([finding(evidence=(5000,))]), {}),
    (report([finding(region=(0.95, 0.95, 0.2, 0.2))]), None),
    (report([finding(region=(0, 0, 0, 0))]), None),
    (report([finding(evidence=range(24, 48))]), None),
    (report([finding(start=0, end=0, evidence=(0,))], frames=1, duration=1 / 24, shots=[]), None),
])
def test_odd_reports_still_give_a_page(r, frames):
    assert out.MEANING[r.verdict] in html_for(r, frames)[1].text


@pytest.mark.parametrize("size", [(320, 180), (3, 5), (2, 2), (181, 97)])
def test_any_frame_shape_works(size):
    r = report()
    html_for(r, pictures(out.frames_to_read(r), *size))


def test_frames_of_different_sizes_are_not_compared():
    frames = pictures((23, 25, 27, 48))
    frames[25] = picture(25, 90, 160)
    frames[48] = picture(48, 90, 160)
    _, page = html_for(report([finding(evidence=(23, 25))]), frames)
    assert not page.all("fieldset") and len(page.all("figure")) == 2


def test_page_stays_small_and_says_when_pictures_are_left_out():
    r = report([finding(start=24 + i, evidence=(23 + i, 25 + i, 27 + i, 60 + i)) for i in range(20)])
    text, page = html_for(r, pictures(out.frames_to_read(r), 540, 960))
    assert len(text) < 3_000_000
    assert len(page.all("fieldset")) == out.MAX_PICTURED
    assert page.text.count("Pictures are shown for the first 12 findings only.") == 8


def test_frames_to_read():
    wanted = out.frames_to_read(report())
    assert {23, 25, 27, 48, 95, 97, 104, 105, 131} <= set(wanted)
    assert wanted == sorted(set(wanted)) and 0 <= wanted[0] and wanted[-1] < 144
    assert out.frames_to_read(report([], frames=0)) == []


def test_compared_frames_show_the_fault():
    frames, r = pictures(range(144)), report()
    pair = lambda f: out.compared_pair(r, f, frames)  # noqa: E731
    assert pair(finding(evidence=(22, 24, 25, 48), region=(0.6, 0.6, 0.2, 0.25))) == (24, 25)
    assert pair(finding(start=25, end=47, evidence=(23, 37, 39, 48))) == (37, 39)  # 23 to 37 shows movement
    assert pair(finding("hold", start=97, end=104, evidence=(95, 97, 104, 105))) == (97, 104)
    assert pair(finding("drift", evidence=(72, 102, 131))) == (72, 131)
    assert pair(finding("join", start=71, end=72, evidence=(70, 71, 72, 73))) == (71, 72)
    assert pair(finding(evidence=(72,))) is None


@pytest.mark.parametrize("start, end, shown", [
    (24, 47, [23, 32, 34, 48]),  # a steady frame on each side
    (0, 40, [30, 32, 34, 41]),  # starts with the shot
    (72, 143, [100, 102, 104, 106]),  # fills the shot, and the shot before it must not be shown
])
def test_flicker_is_shown_with_the_frames_around_it(start, end, shown):
    peaks = (100, 102, 104, 106) if start == 72 else (30, 32, 34, 36)
    assert out.evidence(report(), finding(start=start, end=end, evidence=peaks)) == shown


def test_join_frames_use_the_numbers_of_their_own_file():
    f = finding("join", start=47, end=48, evidence=(46, 47, 48, 49), details={"frame_a": 47, "frame_b": 0})
    _, page = html_for(report([f]))
    for words in ("End frame 46", "End frame 47", "Start frame 0", "Start frame 1",
                  "Compare end frame 47 and start frame 0"):
        assert words in page.text
    assert out.role(finding("join", start=47, end=48), 47) == "Before"


def test_difference_picture():
    a = np.full((20, 20, 3), 100, np.uint8)
    same, _ = out.difference(a, a)
    assert not same.any()
    b = a.copy()
    b[5:10, 5:10] += 6
    boosted, gain = out.difference(a, b)
    assert gain == 32 and boosted[7, 7].tolist() == [192] * 3 and not boosted[0, 0].any()
    assert out.difference(a, np.zeros_like(a))[1] == 2


def test_held_frames_are_called_identical():
    r = report([finding("hold", start=97, end=104, evidence=(95, 97, 104, 105))])
    assert "Frame 97 and frame 104 are identical, so the difference is black." in html_for(r)[1].text


def test_jpeg_keeps_the_colours():
    rgb = picture(3)
    rgb[:40, :40], rgb[:40, 40:80], rgb[:40, 80:120] = (255, 0, 0), (255, 255, 255), (0, 0, 0)
    data = out.jpeg(rgb)
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    with av.open(io.BytesIO(data)) as box:
        back = next(box.decode(video=0)).reformat(format="rgb24", src_colorspace="ITU601").to_ndarray()
    assert np.abs(back.astype(int) - rgb).mean() < 3
    assert np.abs(back[20, 60].astype(int) - 255).max() < 4 and back[20, 100].max() < 4


def test_json_holds_everything_and_is_valid(tmp_path):
    r = report([finding(measured=np.float32(2.5), limit=float("inf"), details={"tiles": np.arange(3), 5: {1.5}})])
    out.write_json(r, tmp_path / "r.json")
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert data["verdict"] == "FAIL" and data["shots"][1]["start_frame"] == 72
    assert data["findings"][0]["measured"] == 2.5 and data["findings"][0]["limit"] is None
    assert data["findings"][0]["details"] == {"tiles": [0, 1, 2], "5": [1.5]}


def test_write_html(tmp_path):
    out.write_html(report(source="Çöp ü.mp4"), tmp_path / "r.html", pictures([23, 25]))
    assert "Çöp ü.mp4" in (tmp_path / "r.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("seconds, text", [(0, "0:00.000"), (1.9996, "0:02.000"), (61.5, "1:01.500"),
                                           (3723.25, "1:02:03.250"), (float("nan"), "0:00.000")])
def test_timecode(seconds, text):
    assert out.timecode(seconds) == text


@pytest.mark.parametrize("value, text", [(0, "0"), (8.0, "8"), (3.842, "3.84"), (0.01234, "0.0123"), (123.4, "123"),
                                         (1500, "1500"), (0.1, "0.1"), (99.96, "100"), (float("inf"), "unknown")])
def test_number(value, text):
    assert out.number(value) == text


def test_timeline_marks_do_not_overlap():
    items = [(float(i), float(i) + 0.5, 23) for i in range(0, 90, 3)]
    for pixels in (300, 860):
        taken = {}
        for (start, end, label), line in zip(items, out._pack(items, pixels)):
            if line >= 0:
                assert start >= taken.get(line, 0)
                taken[line] = max(end, start + 400 / pixels) + 100 * label / pixels
        assert max(taken) < 4
