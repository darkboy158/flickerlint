"""Small moving pictures made from code, for the engine and command line tests."""

from fractions import Fraction

import av
import numpy as np

FPS = 24.0
W, H = 320, 176


def _wide_picture(seed: int) -> np.ndarray:
    """A soft, uneven landscape that is wider than the frame, so a camera can move across it."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H + 40, W + 400, 3), np.float32)
    for size, strength in ((64, 60), (16, 35), (5, 18)):
        small = rng.normal(0, strength, (out.shape[0] // size + 2, out.shape[1] // size + 2, 3))
        small = 0.75 * small.mean(2, keepdims=True) + 0.25 * small
        y, x = np.arange(out.shape[0]) / size, np.arange(out.shape[1]) / size
        yi, xi = y.astype(int), x.astype(int)
        fy, fx = (y - yi)[:, None, None], (x - xi)[None, :, None]
        out += ((small[yi][:, xi] * (1 - fx) + small[yi][:, xi + 1] * fx) * (1 - fy)
                + (small[yi + 1][:, xi] * (1 - fx) + small[yi + 1][:, xi + 1] * fx) * fy)
    return out + 115


def pan(n=60, speed=2.0, seed=1, picture_of=None) -> np.ndarray:
    """n frames of a steady pan. ``picture_of(i)`` says which picture frame i shows."""
    wide = _wide_picture(seed)
    out = []
    for i in range(n):
        x = (picture_of(i) if picture_of else i) * speed
        a, f = int(x), x - int(x)
        out.append(wide[20:20 + H, a:a + W] * (1 - f) + wide[20:20 + H, a + 1:a + 1 + W] * f)
    return np.stack(out)


def as_frames(picture: np.ndarray) -> np.ndarray:
    return picture.round().clip(0, 255).astype(np.uint8)


def lit(picture: np.ndarray, amounts, box=None) -> np.ndarray:
    """Adds amounts[i] percent of full brightness to frame i, or only inside box = (x, y, w, h)."""
    out = picture.copy()
    for i, amount in enumerate(amounts):
        if box is None:
            out[i] += 2.55 * amount
        else:
            x, y, w, h = box
            out[i, int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] += 2.55 * amount
    return out


def flicker(n: int, start: int, end: int, size: float, sign: int = 1) -> list[float]:
    return [sign * size / 2 * (1 if i % 2 else -1) if start <= i <= end else 0.0 for i in range(n)]


def write_video(path, frames, fps=24, times=None, quality=12, audio=False, sound=0.0, index_first=False, starts=0.0):
    """Writes H.264, or only a second of sound when ``audio`` is set. ``sound`` adds that many seconds of it.

    With ``index_first``, a cut-off copy of an MP4 file can still be opened. ``starts`` delays the picture.
    """
    with av.open(str(path), "w", options={"movflags": "faststart"} if index_first else {}) as box:
        if audio:
            s = box.add_stream("aac", rate=44100, layout="mono")
            for k in range(20):
                a = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
                a.sample_rate, a.pts = 44100, k * 1024
                box.mux(s.encode(a))
            box.mux(s.encode(None))
            return str(path)
        s = box.add_stream("libx264", rate=fps, options={"crf": str(quality), "preset": "veryfast"})
        s.codec_context.width, s.codec_context.height = frames.shape[2], frames.shape[1]
        s.codec_context.pix_fmt = "yuv420p"
        s.codec_context.time_base = Fraction(1, 1000) if times is not None else Fraction(1, fps)
        tone = box.add_stream("pcm_s16le", rate=8000, layout="mono") if sound else None
        for i, f in enumerate(frames):
            v = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
            v.pts = round(times[i] * 1000) if times is not None else i + round(starts * fps)
            v.time_base = s.codec_context.time_base
            box.mux(s.encode(v))
        box.mux(s.encode(None))
        for k in range(int(sound * 10)):
            a = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
            a.sample_rate, a.pts = 8000, k * 800
            box.mux(tone.encode(a))
        if tone:
            box.mux(tone.encode(None))
    return str(path)


def write_images(folder, frames, start=1001):
    """Numbered PNG files. Frames with four channels keep their transparency."""
    folder.mkdir()
    for i, f in enumerate(frames):
        with av.open(str(folder / f"shot.{start + i}.png"), "w", format="image2") as box:
            s = box.add_stream("png", rate=1)
            s.codec_context.width, s.codec_context.height = f.shape[1], f.shape[0]
            s.codec_context.pix_fmt = "rgba" if f.shape[2] == 4 else "rgb24"
            box.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format=s.codec_context.pix_fmt)))
            box.mux(s.encode(None))
    return folder
