"""Reading video files and folders of numbered images, one frame at a time."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import av
import numpy as np

try:  # PyAV 14 and later
    from av import FFmpegError
except ImportError:  # pragma: no cover
    from av.error import FFmpegError

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
IMAGE_FPS = 24.0
#: File formats that FFmpeg may open. Playlists and scripts are not among them, because they can make
#: it read other files or web addresses. The name of a file does not matter, only what is inside.
_VIDEO_FORMATS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,flv,asf,mxf,ogg,gif,apng,"
                  "ivf,obu,av1,h264,hevc,m4v,yuv4mpegpipe,dv,nut,rm,wtv,wav,mp3,flac,aac")
_ONLY_VIDEO_FILES = {"format_whitelist": _VIDEO_FORMATS, "protocol_whitelist": "file"}
_IMAGE_FORMATS = "png_pipe,jpeg_pipe,jpegls_pipe,tiff_pipe,bmp_pipe,webp_pipe,webp,image2,image2pipe,mjpeg"
#: The first bytes of files that only point to other files.
_POINTERS = (b"#extm3u", b"ffconcat", b"[playlist]", b"<mpd", b"<?xml", b"<smil", b"<asx", b"[reference]", b"v=0")
#: FFmpeg's numbers for the colour matrix tags that matter here.
_MATRIX = {1: "ITU709", 5: "ITU601", 6: "ITU601", 7: "SMPTE240M", 9: "BT2020", 10: "BT2020"}


class ReadError(Exception):
    """The input could not be read. The message is one plain sentence."""


@dataclass
class Frame:
    index: int
    #: Seconds from the first frame, from the time stored in the file.
    time: float
    keyframe: bool
    #: RGB uint8, already scaled down.
    image: np.ndarray


@dataclass
class Source:
    """An open input. Iterate ``frames()`` once."""

    name: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    media: dict[str, Any] = field(default_factory=dict)
    #: Plain sentences about reading problems. Complete only after ``frames()`` ends.
    warnings: list[str] = field(default_factory=list)
    #: One sentence if the file ends long before it says it does. Complete only after ``frames()`` ends.
    cut_short: str = ""
    #: What was promised and what could be read, with the unit, if the file is cut short.
    promised: tuple[float, float, str] | None = None
    #: Frame number and seconds of each frame that stays far longer than the others.
    pauses: list[tuple[int, float]] = field(default_factory=list)
    #: Called with the number and the brightness plane of each full-size frame it returns True for.
    peek: "Peek | None" = None

    def frames(self, long_side: int) -> Iterator[Frame]:
        raise NotImplementedError


@dataclass
class Peek:
    """Looks at a few full-size frames while the rest is only measured small."""

    wanted: Callable[[float], bool]  # gets the time in seconds
    look: Callable[[np.ndarray], None]  # gets brightness in 0 to 255

    def offer(self, frame: av.VideoFrame, time: float) -> None:
        if self.wanted(time):
            self.look(_brightness(frame))


def _brightness(frame: av.VideoFrame) -> np.ndarray:
    """The brightness plane as stored, in 8-bit steps, without any conversion that adds steps."""
    fmt = frame.format
    if fmt.is_planar and not fmt.is_rgb and fmt.components[0].bits in (8, 10, 12) and not fmt.is_big_endian:
        plane, bits = frame.planes[0], fmt.components[0].bits
        wide = 1 if bits == 8 else 2
        rows = np.frombuffer(plane, np.uint8 if wide == 1 else np.uint16).reshape(-1, plane.line_size // wide)
        return (rows[:frame.height, :frame.width] >> (bits - 8)).astype(np.uint8)
    return frame.reformat(format="gray").to_ndarray()


def small_size(width: int, height: int, long_side: int, step: int = 16) -> tuple[int, int]:
    """Working size: the longest side becomes ``long_side``, both sides a multiple of ``step``."""
    scale = min(1.0, long_side / max(width, height))
    # Small inputs are not enlarged, except to reach a whole number of steps.
    return (max(3 * step, round(width * scale / step) * step), max(3 * step, round(height * scale / step) * step))


def shrink(frame: av.VideoFrame, width: int, height: int, matrix: str = "ITU709") -> np.ndarray:
    # AREA averages every source pixel, so fine grain does not turn into false flicker.
    return frame.reformat(width=width, height=height, format="rgb24", interpolation="AREA",
                          src_colorspace=matrix, dst_colorspace=matrix).to_ndarray()


def _upright(image: np.ndarray, frame) -> np.ndarray:
    """Turns pictures from phones the way a player shows them."""
    turn = int(getattr(frame, "rotation", 0) or 0)
    return np.ascontiguousarray(np.rot90(image, turn // 90)) if turn and turn % 90 == 0 else image


def _matrix(frame: av.VideoFrame) -> tuple[str, bool]:
    """The colour matrix to use, and whether it had to be assumed."""
    tag = int(getattr(frame, "colorspace", 2) or 0)
    if tag in _MATRIX:
        return _MATRIX[tag], False
    is_rgb = bool(frame.format and frame.format.is_rgb)
    return ("ITU709" if frame.height >= 720 or frame.width >= 1280 else "ITU601"), not is_rgb


def _describe(frame: av.VideoFrame, media: dict[str, Any]) -> str:
    matrix, assumed = _matrix(frame)
    full = {1: "limited", 2: "full"}.get(int(getattr(frame, "color_range", 0) or 0))
    trc = int(getattr(frame, "color_trc", 2) or 0)
    fmt = frame.format
    media["pixel_format"] = fmt.name if fmt else "unknown"
    media["bit_depth"] = max((c.bits for c in fmt.components), default=8) if fmt else 8
    media["color_matrix"] = matrix + (" (assumed, the file has no tag)" if assumed else "")
    media["color_range"] = full or ("full" if fmt and (fmt.is_rgb or fmt.name.startswith("yuvj"))
                                    else "limited (assumed, the file has no tag)")
    if trc in (16, 18):
        media["hdr"] = "PQ" if trc == 16 else "HLG"
    return matrix


def _has_alpha(frame: av.VideoFrame) -> bool:
    return any(c.is_alpha for c in frame.format.components) if frame.format else False


def _see_through(frame: av.VideoFrame) -> bool:
    """True if some of the picture is really transparent. Many formats carry a solid alpha channel."""
    small = frame.reformat(width=64, height=64, format="rgba", interpolation="AREA").to_ndarray()
    return bool((small[..., 3] < 250).any())


_TRANSPARENT = "Transparency. Parts of the picture are see-through, and the colours were checked as if they were solid."


def _refuse_playlists(path: Path) -> None:
    """A clear sentence for the usual playlists. The list of formats above stops all others."""
    with open(path, "rb") as f:
        start = f.read(512).lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if start.startswith(_POINTERS):
        raise ReadError(f"{path.name} is a playlist or text file, not a video. Give the video file itself.")


class VideoFile(Source):
    def __init__(self, path: Path):
        super().__init__(name=str(path))
        try:
            _refuse_playlists(path)
            self._box = av.open(str(path), container_options=_ONLY_VIDEO_FILES)
        except (FFmpegError, OSError, ValueError):
            raise ReadError(f"Could not open {path.name}: it is damaged, incomplete or not a video file.") from None
        streams = [s for s in self._box.streams.video if not _is_cover(s)]
        if not streams:
            has_audio = bool(self._box.streams.audio)
            self._box.close()
            raise ReadError(f"{path.name} has no video" + (", only sound." if has_audio else "."))
        self._stream = s = streams[0]
        ctx = s.codec_context
        if ctx is None or not ctx.width or not ctx.height:
            self._box.close()
            raise ReadError(f"{path.name} has a video track that cannot be decoded.")
        self.width, self.height = ctx.width, ctx.height
        self.fps = float(s.average_rate or s.guessed_rate or 0)
        self.media.update(kind="video", codec=ctx.name, container=self._box.format.name)
        if len(streams) > 1:
            self.warnings.append(f"The file has {len(streams)} video tracks. Only the first was checked.")

    def frames(self, long_side: int) -> Iterator[Frame]:
        s = self._stream
        s.codec_context.thread_type = "AUTO"
        size = small_size(self.width, self.height, long_side)
        damaged = index = 0
        first = None
        matrix = "ITU709"
        times: list[float] = []
        clear = False
        if s.metadata.get("alpha_mode") == "1":  # WebM keeps it apart, and FFmpeg reads the picture as solid
            self.warnings.append("Transparency. The file has a transparency layer, which was not read.")
        end = 0.0
        try:
            for packet in self._packets():
                if packet is None:
                    damaged += 1
                    break
                if packet.pts is not None:
                    end = max(end, float((packet.pts + (packet.duration or 0)) * packet.time_base))
                try:
                    decoded = packet.decode()
                except (FFmpegError, OSError):
                    damaged += 1
                    continue
                for f in decoded:
                    if first is None:
                        first = f.time
                        matrix = _describe(f, self.media)
                        if getattr(f, "rotation", 0):
                            self.media["rotation"] = int(f.rotation)
                            if abs(int(f.rotation)) == 90:
                                self.width, self.height = self.height, self.width
                    # A missing stamp falls back to the frame rate, which is all that is left.
                    t = f.time - first if f.time is not None and first is not None else (
                        index / self.fps if self.fps else float(index))
                    if times and t <= times[-1]:
                        t = times[-1] + (1 / self.fps if self.fps else 1 / 24)
                    times.append(t)
                    if getattr(f, "is_corrupt", False):
                        damaged += 1
                    clear = clear or (_has_alpha(f) and _see_through(f))
                    if self.peek:
                        self.peek.offer(f, t)
                    yield Frame(index, t, bool(f.key_frame), _upright(shrink(f, *size, matrix), f))
                    index += 1
            self._timing(times)
            if times:
                # MKV and WebM count their length from zero, also when the picture starts later.
                start = 0.0 if self._box.format.name.startswith("matroska") else first or 0.0
                self._promise(index, max(end, (first or 0.0) + times[-1] + 1 / (self.fps or 24)) - start)
        finally:
            self._box.close()
        if clear:
            self.warnings.append(_TRANSPARENT)
        if damaged:
            self.warnings.append("Part of the file is damaged and could not be decoded properly. "
                                 "Results near the damage are not reliable.")

    def _packets(self):
        """Packets of the video track. Yields None once if the container breaks off."""
        it = iter(self._box.demux(self._stream))
        while True:
            try:
                yield next(it)
            except StopIteration:
                return
            except (FFmpegError, OSError):
                yield None
                return

    def _promise(self, frames: int, seconds: float) -> None:
        """Compares what was read with what the file says about itself."""
        # Only these formats write their length into the file. For others FFmpeg guesses it.
        if not self._box.format.name.startswith(("mov", "matroska", "avi")):
            return
        s = self._stream
        length = float(s.duration * s.time_base) if s.duration else _tagged(s.metadata.get("DURATION", ""))
        if not length and self._box.duration:
            length = self._box.duration / 1e6
            if len(self._box.streams) > 1 and self._others_reach(length):
                return  # the sound is longer than the picture, and that is all
        # Rounded times make a healthy file look a frame or two shorter.
        short = length - seconds
        if short <= max(2.5 / (self.fps or 24), 0.03 * length):
            return
        promised = int(s.frames or 0)
        # A file that was trimmed without encoding it again holds more frames than it plays.
        if promised > frames and abs(promised - length * (self.fps or 24)) < 0.05 * promised + 2:
            self.promised = (promised, frames, "frames")
            self.cut_short = f"The file promises {promised} frames, but only {frames} could be read."
        else:
            self.promised = (round(length, 2), round(seconds, 2), "seconds")
            self.cut_short = f"The file promises {length:.1f} s of video, but only {seconds:.1f} s could be read."

    def _others_reach(self, length: float) -> bool:
        """True if any other track goes on to the promised end."""
        try:
            with av.open(self.name, container_options=_ONLY_VIDEO_FILES) as box:
                rest = [t for t in box.streams if t.index != self._stream.index]
                for packet in box.demux(rest):
                    if packet.pts is not None and float((packet.pts + (packet.duration or 0)) * packet.time_base) \
                            > 0.97 * length - 0.1:
                        return True
        except (FFmpegError, OSError, ValueError):
            pass
        return False

    def _timing(self, times: list[float]) -> None:
        if len(times) < 3:
            return
        gaps = np.diff(times)
        typical = float(np.median(gaps))
        if typical <= 0:
            return
        # Stamps are rounded to the file's own clock, so only gaps off by more than a third count.
        close = np.abs(gaps - typical) <= typical / 3
        # One long pause does not make the frame rate variable, and must not slow down the average.
        long = gaps > max(0.25, 4 * typical)
        uneven = float(np.mean(~close & ~long))
        self.media["variable_frame_rate"] = bool(uneven > 0.02 or long.sum() > max(3, 0.02 * len(gaps)))
        rate = 1 / float(gaps[close].mean())
        if not self.fps or abs(self.fps - rate) > 0.02 * rate:
            self.fps = rate
        # With many of them, the file simply shows still pictures longer, as screen recordings do.
        if long.sum() <= 3:
            self.pauses = [(int(i), float(gaps[i])) for i in np.nonzero(long)[0]]


def _tagged(text: str) -> float:
    """Seconds from a time such as 00:01:02.500000000."""
    try:
        h, m, sec = text.split(":")
        return 3600 * int(h) + 60 * int(m) + float(sec)
    except ValueError:
        return 0.0


def _is_cover(stream) -> bool:
    """A cover picture inside a sound file counts as a video track for FFmpeg, but not for people."""
    flags = getattr(stream, "disposition", None)
    try:
        return bool(int(flags) & 0x400)  # FFmpeg's "attached picture" flag
    except (TypeError, ValueError):
        return False


class ImageFolder(Source):
    def __init__(self, path: Path, fps: float = IMAGE_FPS):
        super().__init__(name=str(path))
        self._files = _sequence(path)
        self.fps = fps
        first = _open_image(self._files[0])
        self.width, self.height = first.width, first.height
        _describe(first, self.media)
        self.media.update(kind="images", codec=self._files[0].suffix.lower().lstrip("."), assumed_fps=fps)
        numbers = [int(_split(f.name)[1]) for f in self._files]
        missing = numbers[-1] - numbers[0] + 1 - len(numbers)
        if missing:
            self.warnings.append(f"{missing} image number(s) are missing from the sequence. "
                                 "The images were checked as if nothing were missing.")

    def frames(self, long_side: int) -> Iterator[Frame]:
        size = small_size(self.width, self.height, long_side)
        clear = False
        for i, file in enumerate(self._files):
            f = _open_image(file)
            clear = clear or (_has_alpha(f) and _see_through(f))
            if (f.width, f.height) != (self.width, self.height):
                raise ReadError(f"{file.name} is {f.width}x{f.height}, but the sequence started at "
                                f"{self.width}x{self.height}.")
            if self.peek:
                self.peek.offer(f, i / self.fps)
            yield Frame(i, i / self.fps, False, shrink(f, *size, _matrix(f)[0]))
        if clear:
            self.warnings.append(_TRANSPARENT)


def _split(name: str) -> tuple[str, str]:
    """Name without its last number, and that number."""
    stem = Path(name).stem
    m = re.search(r"(\d+)(\D*)$", stem)
    return (stem[: m.start()] + "#" + m.group(2), m.group(1)) if m else (stem, "")


def _sequence(folder: Path) -> list[Path]:
    images = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_TYPES]
    groups: dict[tuple[str, str], list[Path]] = {}
    for f in images:
        base, number = _split(f.name)
        if number:
            groups.setdefault((base, f.suffix.lower()), []).append(f)
    if not groups:
        kinds = ", ".join(sorted(t.lstrip(".") for t in IMAGE_TYPES))
        raise ReadError(f"The folder {folder.name} has no numbered images ({kinds}).")
    if len(groups) > 1:
        raise ReadError(f"The folder {folder.name} holds {len(groups)} different image sequences. "
                        "Keep one sequence per folder.")
    files = next(iter(groups.values()))
    return sorted(files, key=lambda f: int(_split(f.name)[1]))


def _open_image(file: Path) -> av.VideoFrame:
    try:
        # Passing the open file, not its name, keeps FFmpeg from reading % in the name as a pattern.
        with open(file, "rb") as handle, av.open(handle, container_options={
                "format_whitelist": _IMAGE_FORMATS, "protocol_whitelist": "file"}) as box:
            return next(box.decode(video=0))
    except (FFmpegError, OSError, StopIteration, IndexError, ValueError):
        raise ReadError(f"Could not read the image {file.name}.") from None


def open_source(path, image_fps: float = IMAGE_FPS) -> Source:
    p = Path(path)
    if not p.exists():
        raise ReadError(f"There is no file or folder called {p.name or path}.")
    if p.is_dir():
        return ImageFolder(p, image_fps)
    if p.stat().st_size == 0:
        raise ReadError(f"{p.name} is empty.")
    if p.suffix.lower() in IMAGE_TYPES:
        raise ReadError(f"{p.name} is a single image. Give a video or a folder of numbered images.")
    return VideoFile(p)


def read_frames(path, indexes, max_width: int = 960) -> dict[int, np.ndarray]:
    """Chosen frames as RGB uint8, for reports. Frames that do not exist are left out."""
    wanted = sorted({int(i) for i in indexes if int(i) >= 0})
    out: dict[int, np.ndarray] = {}
    if not wanted:
        return out
    src = open_source(path)

    def picture(frame, matrix):
        scale = min(1.0, max_width / frame.width)
        size = max(2, round(frame.width * scale)), max(2, round(frame.height * scale))
        return _upright(shrink(frame, *size, matrix), frame)

    if isinstance(src, ImageFolder):
        for i in wanted:
            if i < len(src._files):
                f = _open_image(src._files[i])
                out[i] = picture(f, _matrix(f)[0])
        return out
    # Counting from the start is slower than seeking, but it is the only way to be sure of the number.
    src._stream.codec_context.thread_type = "AUTO"
    index = 0
    need = set(wanted)
    try:
        for packet in src._packets():
            if packet is None:
                break
            try:
                decoded = packet.decode()
            except (FFmpegError, OSError):
                continue
            for f in decoded:
                if index in need:
                    out[index] = picture(f, _matrix(f)[0])
                index += 1
            if index > wanted[-1]:
                break
    finally:
        src._box.close()
    return out
