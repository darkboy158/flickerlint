"""The development set. Limits in the engine may be tuned on these clips.

Because of that, good results here prove little. The holdout set is the one that counts.
Each case says what was planted, where, and how strong. See draw.py for the units.
"""

from __future__ import annotations

import math

import numpy as np

from .draw import (
    MEDIUM,
    STRONG,
    WEAK,
    Boil,
    Camera,
    Case,
    Fade,
    Fault,
    Flash,
    Flicker,
    Grade,
    Layer,
    Mask,
    Scene,
    SceneMaker,
    Shimmer,
    Sprite,
    Wobble,
    attached,
    blank,
    box,
    cloud,
    edited,
    ellipse,
    gradient,
    grid,
    harmless,
    hold,
    joined,
    mark,
    moving_pool,
    paint,
    planted,
    ramp,
    rhythm,
    ridge,
    steady,
    step,
    textured,
)

# --------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------


def valley(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """Sky, two ridges, a rough meadow with posts. Soft and hard detail, four depths."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 140, 1536
        yy, xx = grid(th, tw)
        sky = gradient(th, tw, (0, (84, 130, 190)), (0.55, (188, 206, 222)), (1, (222, 220, 210)))
        paint(sky, np.clip((cloud(r, th, tw, 1.9, 2.0, 150) - 0.3) * 0.7, 0, 0.9), (244, 243, 240))
        far, mid, near = blank(th, tw), blank(th, tw), blank(th, tw)
        line = 0.44 * th + ridge(r, tw, 0.09 * th)
        paint(far, yy - line + 0.5, textured((122, 138, 160), cloud(r, th, tw, 1.3, 1.0, 60), 7))
        line = 0.56 * th + ridge(r, tw, 0.07 * th, 1.3)
        paint(mid, yy - line + 0.5, textured((70, 92, 58), cloud(r, th, tw, 0.9, 0.9, 40), 24))
        line = 0.72 * th + ridge(r, tw, 0.05 * th, 1.8)
        paint(near, yy - line + 0.5, textured((116, 104, 66), cloud(r, th, tw, 0.8, 0.9, 30), 28))
        for x in range(60, tw, 170):
            mark(near, "box", 0.70 * th, x + r.uniform(-20, 20), 0.09 * th, 5, (58, 44, 34))
        middle = th / 2
        parts = [Layer(sky, 0.06, 300, middle), Layer(far, 0.2, 200, middle)]
        parts += [Layer(mid, 0.5, 400, middle), Layer(near, 1.0, 100, middle)]
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def street(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """House fronts with window grids, signs and a road. Mostly hard edges."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 120, 1500
        yy, xx = grid(th, tw)
        sky = gradient(th, tw, (0, (150, 162, 176)), (1, (206, 206, 202)))
        paint(sky, np.clip(cloud(r, th, tw, 1.8, 2.0, 200) * 0.3, 0, 0.5), (226, 226, 224))
        front = blank(th, tw)
        rough = cloud(r, th, tw, 0.6, 0.8, 12)
        x = 0.0
        while x < tw - 80:
            wide = float(min(r.uniform(110, 210), tw - x))
            top = r.uniform(0.10, 0.34) * th
            wall = r.uniform((96, 70, 56), (196, 176, 156))
            mark(front, "box", (top + th) / 2, x + wide / 2, (th - top) / 2, wide / 2 - 1, textured(wall, rough, 6))
            for wy in np.arange(top + 26, 0.62 * th, 46):
                for wx in np.arange(x + 24, x + wide - 14, 38):
                    glass = (232, 208, 140) if r.random() < 0.2 else r.uniform((34, 42, 54), (92, 110, 128))
                    mark(front, "box", wy, wx, 15, 10, (226, 222, 212))
                    mark(front, "box", wy, wx, 13, 8, glass)
            sign = r.uniform((30, 30, 30), (220, 200, 200))
            mark(front, "box", 0.66 * th, x + wide / 2, 9, wide / 2 - 14, sign, 3)
            x += wide
        ground = blank(th, tw)
        paint(ground, yy - 0.76 * th, textured((132, 130, 126), cloud(r, th, tw, 0.7, 0.8, 20), 7))
        paint(ground, yy - 0.82 * th, textured((74, 75, 78), cloud(r, th, tw, 0.7, 0.8, 20), 12))
        for x0 in range(20, tw, 150):
            mark(ground, "box", 0.90 * th, x0 + 40, 3, 36, (214, 210, 196))
        middle = th / 2
        parts = [Layer(sky, 0.05, 200, middle), Layer(front, 0.6, 420, middle), Layer(ground, 1.0, 300, middle)]
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def room(h: int, w: int, seed: int, camera: Camera = Camera(), walk: float = 60, light=None) -> SceneMaker:
    """A flat cartoon room with outlines and a character that bobs and walks."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 60, w + 260
        yy, xx = grid(th, tw)
        ink = (38, 30, 44)
        wall = np.empty((th, tw, 3), np.float32)
        wall[:] = r.uniform((190, 160, 120), (240, 220, 190))
        paint(wall, yy - 0.74 * th, r.uniform((120, 70, 50), (160, 110, 80)))
        paint(wall, box(yy, xx, 0.74 * th, tw / 2, 2, tw), ink)
        for cx, wide in ((0.30, 58), (0.72, 44)):
            paint(wall, box(yy, xx, 0.34 * th, cx * tw, 48, wide, 4), ink)
            paint(wall, box(yy, xx, 0.34 * th, cx * tw, 44, wide - 4, 3), (134, 196, 226))
            paint(wall, box(yy, xx, 0.34 * th, cx * tw, 44, 2), ink)
        paint(wall, box(yy, xx, 0.70 * th, 0.84 * tw, 30, 60, 6), ink)
        paint(wall, box(yy, xx, 0.70 * th, 0.84 * tw, 27, 57, 4), (92, 148, 122))
        size = int(0.62 * h) // 2 * 2
        ky, kx = grid(size, size)
        who = blank(size, size)
        k = size / 200
        paint(who, ellipse(ky, kx, 140 * k, 100 * k, 52 * k, 40 * k), ink)
        paint(who, ellipse(ky, kx, 140 * k, 100 * k, 48 * k, 36 * k), (206, 74, 66))
        paint(who, ellipse(ky, kx, 62 * k, 100 * k, 46 * k, 46 * k), ink)
        paint(who, ellipse(ky, kx, 62 * k, 100 * k, 42 * k, 42 * k), (248, 206, 164))
        for side in (-1, 1):
            paint(who, ellipse(ky, kx, 58 * k, (100 + 16 * side) * k, 9 * k, 6 * k), ink)
        paint(who, box(ky, kx, 84 * k, 100 * k, 3 * k, 14 * k, 2 * k), (150, 40, 44))

        def path(t: float) -> tuple[float, float, float, float]:
            return (
                -40 + walk * t,
                0.10 * h - abs(math.sin(5.2 * t)) * 0.05 * h,
                1.0,
                0.07 * math.sin(5.2 * t),
            )

        return Scene(h, w, [Layer(wall, 0.5, tw / 2, th / 2), Sprite(who, path, 1.0)], camera, light)

    return make


def face(h: int, w: int, seed: int, camera: Camera = Camera(), sway: float = 5, light=None) -> SceneMaker:
    """A head and shoulders in front of a soft background. Skin, hair strands, cloth."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 80, w + 300
        yy, xx = grid(th, tw)
        back = textured((86, 92, 104), cloud(r, th, tw, 2.2, 14, 160), 24)
        for _ in range(14):
            cy, cx, rad = r.uniform(0.05, 0.7) * th, r.uniform(0, tw), r.uniform(9, 26)
            mark(back, "ellipse", cy, cx, rad, rad, r.uniform((150, 110, 60), (250, 220, 190)), soft=7, strength=0.55)
        s = int(1.1 * min(h, w)) // 2 * 2
        ky, kx = grid(s, s)
        k = s / 300
        who = blank(s, s)
        cloth = cloud(r, s, s, 0.4, 0.9, 5)
        paint(who, ellipse(ky, kx, 330 * k, 150 * k, 95 * k, 128 * k), textured((54, 66, 98), cloth, 13))
        strands = cloud(r, s, s, 0.5, 0.8, 8)
        strands = (strands + np.roll(strands, 2, 0) + np.roll(strands, 4, 0) + np.roll(strands, 6, 0)) / 2.6
        paint(who, ellipse(ky, kx, 122 * k, 150 * k, 104 * k, 84 * k, 2), textured((72, 50, 38), strands, 26))
        shade = (1.08 - 0.28 * np.clip((kx / k - 110) / 120, 0, 1))[..., None]
        skin = textured((214, 164, 136), cloud(r, s, s, 0.9, 0.9, 12), 3) * shade
        paint(who, box(ky, kx, 222 * k, 150 * k, 34 * k, 26 * k, 8 * k, 2), skin * 0.86)
        paint(who, ellipse(ky, kx, 146 * k, 150 * k, 82 * k, 62 * k, 2), skin)
        for side in (-1, 1):
            paint(who, ellipse(ky, kx, 134 * k, (150 + 25 * side) * k, 5.5 * k, 10 * k), (238, 232, 226))
            paint(who, ellipse(ky, kx, 134 * k, (150 + 25 * side) * k, 5 * k, 5 * k), (48, 34, 28))
            paint(who, box(ky, kx, 119 * k, (150 + 25 * side) * k, 2.4 * k, 13 * k, 2 * k, 2), (70, 48, 38))
        paint(who, ellipse(ky, kx, 186 * k, 150 * k, 5 * k, 20 * k, 2), (168, 88, 84))

        def path(t: float) -> tuple[float, float, float, float]:
            return sway * math.sin(1.7 * t), 0.05 * h + 0.5 * sway * math.sin(2.6 * t + 1), 1.0, 0.006 * sway * math.sin(1.3 * t)

        return Scene(h, w, [Layer(back, 0.3, tw / 2, th / 2), Sprite(who, path)], camera, light)

    return make


def ball(size: int, colour: tuple, path, depth: float = 1.0, seed: int = 0):
    """A shaded ball that moves by itself."""

    def make() -> Sprite:
        ky, kx = grid(size, size)
        c = size / 2
        tex = blank(size, size)
        lit = 1.15 - 0.5 * np.clip(np.hypot(kx - 0.7 * c, ky - 0.6 * c) / size, 0, 1)
        rough = 1 + 0.05 * cloud(np.random.default_rng(seed), size, size, 0.8, 0.8, 10)
        paint(tex, ellipse(ky, kx, c, c, c - 3, c - 3), np.array(colour) * (lit * rough)[..., None])
        return Sprite(tex, path, depth)

    return make


def bus(h: int, colour: tuple, x0: float, speed: float, y: float):
    """A large vehicle with windows that drives through close to the camera."""

    def make() -> Sprite:
        th, tw = int(0.55 * h), int(1.25 * h)
        ky, kx = grid(th, tw)
        tex = blank(th, tw)
        paint(tex, box(ky, kx, 0.46 * th, tw / 2, 0.42 * th, tw / 2 - 4, 12), colour)
        for k in range(6):
            paint(tex, box(ky, kx, 0.30 * th, (0.12 + 0.152 * k) * tw, 0.15 * th, 0.062 * tw, 4), (42, 52, 62))
        for k in (0.2, 0.8):
            paint(tex, ellipse(ky, kx, 0.86 * th, k * tw, 0.12 * th, 0.12 * th), (24, 24, 26))
        return Sprite(tex, lambda t: (x0 + speed * t, y, 1.0, 0.0))

    return make


# --------------------------------------------------------------------------------------
# Planted faults
# --------------------------------------------------------------------------------------

FLICKER = ("flicker",)
HOLD = ("hold",)
DRIFT = ("drift",)
JOIN = ("join",)
REPEAT_AT_JOIN = ("join", "hold")
#: A single step inside one file may fairly be called a join, a drift or one flicker event.
STEP = ("join", "drift", "flicker")

PERCENT = "% of full brightness"
FRAMES = "frames"


def _whole_frame_flicker() -> list[Case]:
    g = "whole-frame flicker"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, pattern, tint=(1, 1, 1), **more):
        fault = Fault(FLICKER, a, b, level, percent, PERCENT)
        bad = [Flicker(percent, a, b, pattern, seed=len(name), tint=tint)]
        out.append(planted(name, g, scene, fps, n, [fault], bad, **more))

    pan = Camera(vx=70)
    add("valley pan, every frame", valley(270, 480, 11, pan), 24, 84, MEDIUM, 3.0, 30, 59, "alternate", grain=(1, 2.0, 0.6))
    add("still street, faint", street(360, 640, 12), 30, 84, WEAK, 1.2, 12, 71, "alternate", grain=(2, 1.5, 0.6))
    add("cartoon, in pairs", room(288, 512, 13), 24, 72, MEDIUM, 2.2, 20, 52, "pairs")
    add("face, random", face(384, 384, 14), 25, 75, STRONG, 5.5, 22, 50, "random", grain=(3, 3.0, 0.7))
    add("hand-held, wave", valley(270, 480, 15, Camera(sway=5, seed=3)), 24, 72, STRONG, 8.0, 36, 56, "wave5", crf=23)
    push = Camera(vzoom=0.05)
    add("street push-in, faint random", street(360, 640, 16, push), 24, 72, WEAK, 1.5, 24, 60, "random", crf=20, grain=(4, 1.2, 0.6))
    add("face, one frame in three", face(384, 384, 17), 16, 64, MEDIUM, 3.0, 14, 46, "third", crf=21)
    add("valley, tinted", valley(270, 480, 18, Camera(vx=20)), 24, 72, MEDIUM, 2.6, 20, 55, "alternate", (1.5, 0.8, 1.2), grain=(5, 2.0, 0.6))
    return out


def _local_flicker() -> list[Case]:
    g = "small local flicker"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, pattern, mask, **more):
        fault = Fault(FLICKER, a, b, level, percent, PERCENT, mask.region(a, b))
        out.append(planted(name, g, scene, fps, n, [fault], [Flicker(percent, a, b, pattern, mask, seed=len(name))], **more))

    add("street sign area", street(360, 640, 21), 24, 72, MEDIUM, 5.0, 20, 52, "alternate",
        Mask(360, 640, 0.70, 0.40, 0.11, 0.13), grain=(1, 1.5, 0.6))
    add("cheek, faint", face(384, 384, 22), 24, 72, WEAK, 2.5, 16, 60, "alternate",
        Mask(384, 384, 0.44, 0.52, 0.10, 0.11), grain=(2, 1.5, 0.6))
    add("decoder tile during a pan", valley(270, 480, 23, Camera(vx=45)), 24, 84, MEDIUM, 6.0, 26, 60, "pairs",
        Mask(270, 480, 0.25, 0.72, 0.13, 0.20, "box", 10), grain=(3, 2.0, 0.6))
    cam = Camera(vx=60)
    add("area moving with the hills", valley(270, 480, 24, cam), 25, 75, STRONG, 10.0, 24, 54, "alternate",
        Mask(270, 480, 0.55, 0.60, 0.09, 0.12, move=attached(cam, 0.5, 25, 39)), grain=(4, 2.0, 0.6))
    add("cartoon wall, random", room(288, 512, 25), 24, 72, MEDIUM, 6.0, 20, 48, "random",
        Mask(288, 512, 0.82, 0.26, 0.10, 0.14))
    add("very small, strong", street(360, 640, 26, Camera(vx=15)), 30, 75, STRONG, 12.0, 25, 55, "alternate",
        Mask(360, 640, 0.36, 0.66, 0.05, 0.08, soft=5), grain=(5, 1.5, 0.6))
    add("compressed video", face(384, 384, 27), 24, 72, MEDIUM, 6.0, 24, 54, "alternate",
        Mask(384, 384, 0.78, 0.30, 0.13, 0.14), crf=22, grain=(6, 1.2, 0.6))
    add("faint, hand-held", valley(270, 480, 28, Camera(sway=4, seed=8)), 24, 72, WEAK, 3.5, 18, 58, "alternate",
        Mask(270, 480, 0.62, 0.25, 0.14, 0.16), grain=(7, 1.5, 0.6))
    return out


def _opposite_flicker() -> list[Case]:
    g = "two areas in opposite phase"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, pattern, one, two, **more):
        faults = [Fault(FLICKER, a, b, level, percent, PERCENT, one.region(a, b))]
        bad = [Flicker(percent, a, b, pattern, one), Flicker(percent, a, b, pattern, two, sign=-1)]
        out.append(planted(name, g, scene, fps, n, faults, bad, **more))

    add("street, left and right", street(360, 640, 31), 24, 72, STRONG, 8.0, 20, 50, "alternate",
        Mask(360, 640, 0.22, 0.42, 0.09, 0.13), Mask(360, 640, 0.76, 0.42, 0.09, 0.13), grain=(1, 1.5, 0.6))
    add("face and background", face(384, 384, 32), 24, 72, MEDIUM, 5.0, 24, 56, "pairs",
        Mask(384, 384, 0.50, 0.50, 0.12, 0.12), Mask(384, 384, 0.12, 0.30, 0.10, 0.17), grain=(2, 1.5, 0.6))
    add("faint, slow pan", valley(270, 480, 33, Camera(vx=18)), 24, 72, WEAK, 3.5, 18, 58, "alternate",
        Mask(270, 480, 0.25, 0.70, 0.12, 0.17), Mask(270, 480, 0.73, 0.70, 0.12, 0.17), grain=(3, 1.5, 0.6))
    add("compressed video", street(360, 640, 34, Camera(vx=10)), 30, 75, STRONG, 9.0, 22, 52, "alternate",
        Mask(360, 640, 0.30, 0.50, 0.10, 0.15), Mask(360, 640, 0.68, 0.36, 0.10, 0.15), crf=21)
    return out


def _boiling() -> list[Case]:
    g = "texture boiling"
    out = []

    def add(name, scene, fps, n, level, amount, unit, a, b, effect, **more):
        fault = Fault(FLICKER, a, b, level, amount, unit, effect.mask.region(a, b))
        out.append(planted(name, g, scene, fps, n, [fault], [effect], **more))

    change = "% typical change per redraw"
    add("hair redrawn", face(384, 384, 41), 24, 72, MEDIUM, 5.0, change, 20, 56,
        Boil(5.0, 20, 56, Mask(384, 384, 0.50, 0.24, 0.24, 0.13), 7, 1), grain=(1, 1.5, 0.6))
    add("meadow redrawn in a pan", valley(270, 480, 42, Camera(vx=40)), 24, 72, STRONG, 8.0, change, 18, 60,
        Boil(8.0, 18, 60, Mask(270, 480, 0.50, 0.82, 0.40, 0.15, "box"), 8, 2), grain=(2, 1.5, 0.6))
    add("wall, faint", street(360, 640, 43), 24, 72, WEAK, 2.5, change, 16, 60,
        Boil(2.5, 16, 60, Mask(360, 640, 0.40, 0.40, 0.18, 0.20), 9, 3), grain=(3, 1.2, 0.6))
    add("cartoon lines wobble", room(288, 512, 44, walk=20), 24, 72, MEDIUM, 1.2, "pixels of bending", 0, 71,
        Wobble(1.2, 0, 71, Mask(288, 512, 0.5, 0.5, 0.8, 0.8, "box"), 16, 4, 2))
    add("background, every second frame", face(384, 384, 45), 24, 72, MEDIUM, 5.0, change, 24, 60,
        Boil(5.0, 24, 60, Mask(384, 384, 0.13, 0.45, 0.13, 0.28), 10, 5, 2), grain=(4, 1.5, 0.6))
    add("compressed video", street(360, 640, 46, Camera(vx=12)), 30, 75, STRONG, 7.0, change, 20, 60,
        Boil(7.0, 20, 60, Mask(360, 640, 0.66, 0.40, 0.18, 0.20), 10, 6), crf=21)
    return out


def _held_frames() -> list[Case]:
    g = "held frames inside motion"
    out = []

    def add(name, scene, fps, n, level, holds, **more):
        times = steady(n, fps)
        for at, extra, resume in holds:
            times = hold(times, at, extra, resume)
        faults = [Fault(HOLD, at, at + extra, level, extra, FRAMES) for at, extra, _ in holds]
        out.append(planted(name, g, scene, fps, n, faults, times=times, **more))

    pan = Camera(vx=90)
    add("one extra frame in a pan", valley(270, 480, 51, pan), 24, 72, WEAK, [(35, 1, "pause")], grain=(1, 1.5, 0.6))
    add("two frames, then a jump", street(360, 640, 52, Camera(vx=80)), 24, 72, MEDIUM, [(40, 2, "skip")], grain=(2, 1.5, 0.6))
    add("four frames, hand-held", face(384, 384, 53, Camera(sway=8, seed=2)), 24, 72, MEDIUM, [(30, 4, "pause")], grain=(3, 1.5, 0.6))
    add("eight frames, then a jump", valley(270, 480, 54, pan), 30, 80, STRONG, [(36, 8, "skip")])
    add("held picture under live grain", street(360, 640, 55, Camera(vx=70)), 24, 72, STRONG, [(30, 10, "pause")],
        grain=(4, 1.8, 0.6), live_grain=True)
    add("slow motion, three frames", face(384, 384, 56, sway=16), 24, 72, WEAK, [(34, 3, "pause")], grain=(5, 1.0, 0.6))
    add("compressed video", valley(270, 480, 57, Camera(vx=60, sway=3)), 24, 72, MEDIUM, [(33, 3, "skip")], crf=20, grain=(6, 1.0, 0.6))
    add("twice in one shot", street(360, 640, 58, Camera(vx=110)), 25, 80, MEDIUM, [(22, 2, "skip"), (55, 3, "pause")], crf=22)
    return out


def _broken_rhythm() -> list[Case]:
    g = "broken twos or threes"
    out = []

    def add(name, scene, fps, level, pattern, base, **more):
        """pattern: how long each drawing stays. base: how long it should stay."""
        times, at, breaks = [], 0, []
        for k, long in enumerate(pattern):
            times += [k * base / fps] * long
            if long != base:
                breaks.append((at, at + long - 1))
            at += long
        n = len(times)
        amount = max(abs(p - base) for p in pattern)
        fault = Fault(HOLD, breaks[0][0], breaks[-1][1], level, amount, "frames too long or short")
        clean = rhythm(n, fps / base, (base,))
        out.append(planted(name, g, scene, fps, n, [fault], times=times, clean_times=clean, **more))

    add("one drawing held twice as long", room(288, 512, 61), 24, MEDIUM, [2] * 17 + [4] + [2] * 16, 2)
    add("one drawing on three", room(288, 512, 62, walk=110), 24, WEAK, [2] * 15 + [3] + [2] * 18, 2)
    add("one long hold", valley(270, 480, 63, Camera(vx=80)), 24, STRONG, [2] * 14 + [7] + [2] * 15, 2, grain=(1, 1.5, 0.6))
    add("uneven stretch", room(288, 512, 64), 24, STRONG, [2] * 12 + [4, 1, 5, 1, 3] + [2] * 13, 2, crf=20)
    add("threes with a long hold", room(288, 512, 65, walk=90), 24, MEDIUM, [3] * 11 + [6] + [3] * 11, 3)
    return out


def _joins() -> list[Case]:
    out = []
    g = "repeated frames at a join"

    def repeat(name, scene, fps, level, back, **more):
        fault = Fault(REPEAT_AT_JOIN, 0, 0, level, back, FRAMES)
        out.append(joined(name, g, scene, fps, 36, 36, [fault], back=back, **more))

    repeat("one frame twice", valley(270, 480, 71, Camera(vx=80)), 24, WEAK, 1, grain=(1, 1.2, 0.6))
    repeat("two frames twice", street(360, 640, 72, Camera(vx=60)), 30, MEDIUM, 2)
    repeat("five frames again", face(384, 384, 73, Camera(sway=9, seed=4)), 24, STRONG, 5, grain=(2, 1.5, 0.6))
    repeat("three frames again", valley(270, 480, 74, Camera(vx=50, vzoom=0.05)), 16, MEDIUM, 3)

    g = "brightness or colour step at a join"

    def jump(name, scene, fps, level, *grades, **more):
        fault = Fault(JOIN, 0, 0, level, sum(abs(p) for p, _ in grades), PERCENT)
        out.append(joined(name, g, scene, fps, 36, 36, [fault], grades=grades, **more))

    jump("brighter, faint", street(360, 640, 75, Camera(vx=20)), 24, WEAK, (2.0, "light"), grain=(3, 1.5, 0.6))
    jump("darker", valley(270, 480, 76, Camera(vx=40)), 24, MEDIUM, (-4.0, "light"), grain=(4, 1.5, 0.6))
    jump("much brighter", face(384, 384, 77), 25, STRONG, (9.0, "light"))
    jump("warmer, faint", valley(270, 480, 78), 24, WEAK, (2.5, "warm"), grain=(5, 1.5, 0.6))
    jump("magenta", face(384, 384, 79), 24, MEDIUM, (4.0, "magenta"), grain=(6, 1.2, 0.6))
    jump("brighter and warmer", street(360, 640, 80, Camera(sway=4, seed=6)), 30, STRONG, (6.0, "light"), (7.0, "warm"), crf=23)
    return out


def _step_inside() -> list[Case]:
    g = "step inside one file"
    out = []

    def add(name, scene, fps, n, level, percent, mode, at, **more):
        fault = Fault(STEP, at - 1, at, level, abs(percent), PERCENT)
        out.append(planted(name, g, scene, fps, n, [fault], [Grade(percent, mode, step(at))], **more))

    add("brighter from here on", street(360, 640, 81, Camera(vx=15)), 24, 72, MEDIUM, 4.0, "light", 40, grain=(1, 1.5, 0.6))
    add("magenta from here on", face(384, 384, 82), 24, 72, MEDIUM, 4.0, "magenta", 36, grain=(2, 1.2, 0.6))
    add("darker, faint", valley(270, 480, 83, Camera(vx=30)), 24, 72, WEAK, -2.2, "light", 30, crf=20)
    add("much darker", room(288, 512, 84), 24, 72, STRONG, -8.0, "light", 44)
    return out


def _drift() -> list[Case]:
    out = []

    def add(g, name, scene, fps, n, level, percent, mode, unit=PERCENT, a=0, b=None, **more):
        b = n - 1 if b is None else b
        fault = Fault(DRIFT, a, b, level, abs(percent), unit)
        out.append(planted(name, g, scene, fps, n, [fault], [Grade(percent, mode, ramp(a, b))], **more))

    g = "slow brightness drift"
    add(g, "still street, faint", street(360, 640, 91), 24, 96, WEAK, 3.0, "light", grain=(1, 1.5, 0.6))
    add(g, "face getting brighter", face(384, 384, 92), 16, 80, MEDIUM, 8.0, "light", grain=(2, 1.5, 0.6))
    add(g, "valley, strong", valley(270, 480, 93, Camera(vx=12)), 24, 96, STRONG, 18.0, "light", crf=22)
    add(g, "getting darker in a pan", valley(270, 480, 94, Camera(vx=45)), 24, 96, MEDIUM, -9.0, "light", grain=(3, 1.5, 0.6))
    g = "slow colour drift"
    add(g, "warmer, faint", street(360, 640, 95), 24, 96, WEAK, 3.0, "warm", grain=(4, 1.5, 0.6))
    add(g, "face getting warmer", face(384, 384, 96), 24, 96, MEDIUM, 6.0, "warm", grain=(5, 1.5, 0.6))
    add(g, "strong magenta", valley(270, 480, 97, Camera(vx=15)), 16, 80, STRONG, 11.0, "magenta", grain=(6, 1.5, 0.6))
    add(g, "compressed video", room(288, 512, 98), 24, 96, MEDIUM, 6.0, "magenta", crf=21)
    g = "slow contrast drift"
    spread = "% growth of contrast"
    add(g, "face, faint", face(384, 384, 99), 24, 96, WEAK, 10.0, "contrast", spread, grain=(7, 1.5, 0.6))
    add(g, "valley", valley(270, 480, 100, Camera(vx=12)), 24, 96, MEDIUM, 25.0, "contrast", spread, grain=(8, 1.5, 0.6))
    add(g, "street, strong", street(360, 640, 101), 16, 80, STRONG, 50.0, "contrast", spread, crf=21)
    return out


def _loop_scene(kind: str, seed: int, seconds: float, **camera) -> SceneMaker:
    return {"valley": valley, "street": street}[kind](
        *{"valley": (270, 480), "street": (360, 640)}[kind], seed, Camera(period=seconds, **camera)
    )


def _loops() -> list[Case]:
    g = "bad loop"
    out = []

    def add(name, scene, fps, n, level, amount, unit, bad=(), times=None, **more):
        fault = Fault(REPEAT_AT_JOIN, 0, 0, level, amount, unit)
        out.append(planted(name, g, scene, fps, n, [fault], bad, times=times, mode="loop", crf=18, **more))

    # 72 frames at 24 fps is one full swing of the camera, so the clean twin loops.
    swing = 72 / 24
    add("ends too early", _loop_scene("valley", 111, swing, vx=60), 24, 72, MEDIUM, 9, FRAMES,
        times=[i / 24 * 63 / 72 for i in range(72)], grain=(1, 1.2, 0.6))
    add("motion does not return", _loop_scene("street", 112, swing, vx=50), 24, 72, STRONG, 30, FRAMES,
        times=[i / 24 * 42 / 72 for i in range(72)])
    add("brighter at the end", _loop_scene("valley", 113, swing, vx=40), 24, 72, MEDIUM, 5.0, PERCENT,
        [Grade(5.0, "light", ramp(0, 71))], grain=(2, 1.2, 0.6))
    add("colder at the end", _loop_scene("street", 114, swing, vx=25), 24, 72, MEDIUM, 5.0, PERCENT,
        [Grade(-5.0, "warm", ramp(20, 71))])
    add("faint brightness step", _loop_scene("street", 115, swing), 24, 72, WEAK, 2.2, PERCENT,
        [Grade(2.2, "light", ramp(0, 71))], grain=(3, 1.2, 0.6))
    add("first frame shown again at the end", _loop_scene("valley", 116, swing, vx=90), 24, 72, WEAK, 1, FRAMES,
        times=[i / 24 * 72 / 71 for i in range(71)] + [0.0])
    return out


# --------------------------------------------------------------------------------------
# Harmless look-alikes
# --------------------------------------------------------------------------------------


def _edits() -> list[Case]:
    v = valley(270, 480, 201, Camera(vx=30))
    s = street(270, 480, 202, Camera(vx=25))
    f = face(270, 480, 203)
    c = room(270, 480, 204)
    v2 = valley(270, 480, 205, Camera(vx=-40, x=300))
    dim = valley(270, 480, 206, Camera(vx=14), light=lambda p, t: p * 0.45)
    g = (1, 1.5, 0.6)
    out = [
        edited("valley to street", "cut", [(v, 0, 36), (s, 0, 36)], 24, grain=g),
        edited("two similar shots", "cut", [(v, 0, 36), (v2, 0, 36)], 24, grain=g),
        edited("three shots, compressed", "cut", [(s, 0, 28), (f, 0, 28), (dim, 0, 28)], 24, crf=22),
        edited("cartoon to face", "cut", [(c, 0, 36), (f, 0, 36)], 24),
        edited("back and forth, bright and dark", "quick cuts", [(v if k % 2 else dim, k / 3, 8) for k in range(10)], 24, grain=g),
        edited("six frames each", "quick cuts", [([v, s, f, c, v2, dim][k % 6], k / 4, 6) for k in range(13)], 24),
        edited("montage, compressed", "quick cuts", [([s, dim, f, v][k % 4], k / 3, 10) for k in range(8)], 24, crf=23),
        edited("one second", "dissolve", [(v, 0, 48), (s, 0, 48)], 24, 24, grain=g),
        edited("half a second", "dissolve", [(f, 0, 40), (dim, 0, 40)], 24, 12),
        edited("compressed", "dissolve", [(dim, 0, 44), (c, 0, 44)], 24, 18, crf=21),
    ]
    fades = "fade"
    out += [
        harmless("from black", fades, v, 24, 72, [Fade(lambda i: 1 - ramp(0, 24)(i))], grain=g),
        harmless("to black", fades, s, 24, 72, [Fade(ramp(44, 70))], grain=g),
        harmless("to white, quick", fades, f, 24, 72, [Fade(ramp(56, 66), (255, 255, 255))]),
        harmless("out and in, compressed", fades, v, 24, 84, [Fade(lambda i: max(0.0, 1 - abs(i - 42) / 16))], crf=21),
    ]
    return out


def _light() -> list[Case]:
    out = []
    one, storm = "one flash", "lightning"
    gr = (1, 1.5, 0.6)
    out += [
        harmless("one frame", one, street(360, 640, 211), 24, 72, [Flash(360, 640, [(36, 0.8, 0.01)])], grain=gr),
        harmless("camera flash, dies down", one, face(384, 384, 212), 24, 72, [Flash(384, 384, [(30, 0.9, 1.6)])], grain=gr),
        harmless("small burst, compressed", one, valley(270, 480, 213, Camera(vx=30)), 24, 72,
                 [Flash(270, 480, [(40, 0.9, 0.8)], 0.3, 0.7, 0.22, (255, 226, 160))], crf=21),
    ]
    dark = lambda p, t: p * 0.35  # noqa: E731
    out += [
        harmless("two strokes", storm, valley(270, 480, 214, light=dark), 24, 72,
                 [Flash(270, 480, [(28, 0.7, 0.8), (32, 0.9, 2.5)], 0.6, 0.0, 0.9, (214, 222, 255))], grain=gr),
        harmless("three strokes in a pan", storm, street(360, 640, 215, Camera(vx=25), light=dark), 24, 80,
                 [Flash(360, 640, [(30, 0.4, 0.6), (33, 0.8, 0.8), (38, 0.6, 3.0)], 0.4, 0.0, 1.0, (220, 226, 255))], grain=gr),
        harmless("far away, compressed", storm, valley(270, 480, 216, light=dark), 24, 72,
                 [Flash(270, 480, [(24, 0.35, 1.0), (50, 0.4, 1.5)], 0.8, 0.2, 0.35, (220, 226, 255))], crf=21),
    ]
    g = "moving light"
    lamp = moving_pool(360, 640, lambda t: (-0.2 + 0.5 * t, 0.45), 0.22, 0.6, (1.0, 0.9, 0.7))
    shade = moving_pool(270, 480, lambda t: (1.3 - 0.45 * t, 0.6), 0.4, -0.45, (1.0, 0.95, 0.85))
    swing = moving_pool(384, 384, lambda t: (0.5 + 0.3 * math.sin(2.4 * t), 0.4), 0.35, 0.35, (1.0, 0.85, 0.6))
    out += [
        harmless("lamp passes a street", g, street(360, 640, 217, light=lamp), 24, 72, grain=gr),
        harmless("cloud shadow", g, valley(270, 480, 218, Camera(vx=12), light=shade), 24, 84, grain=gr),
        harmless("swinging lamp on a face", g, face(384, 384, 219, light=swing), 24, 84, grain=gr),
        harmless("soft change up and back", g, room(288, 512, 220, light=lambda p, t: p * (1 + 0.05 * math.sin(1.6 * t))), 24, 84, crf=21),
    ]
    g = "water shimmer"
    out += [
        harmless("bright glints", g, valley(270, 480, 221, light=Shimmer(270, 480, 0.55, 1)), 24, 72),
        harmless("softer, slow pan", g, valley(270, 480, 222, Camera(vx=15), light=Shimmer(270, 480, 0.62, 2, 45, 5, 22)), 24, 72, grain=gr),
        harmless("compressed", g, street(360, 640, 223, light=Shimmer(360, 640, 0.80, 3, 70, 4, 55)), 30, 75, crf=21),
    ]
    return out


def _rhythms() -> list[Case]:
    out = []
    gr = (1, 1.5, 0.6)
    twos, threes = "animation on twos", "animation on threes"
    a, b = "24 fps inside 30", "24 fps inside 60"
    out += [
        harmless("cartoon", twos, room(288, 512, 231), 24, 72, times=rhythm(72, 12, (2,))),
        harmless("compressed", twos, room(288, 512, 232, walk=100), 24, 72, times=rhythm(72, 12, (2,)), crf=20),
        harmless("whole picture on twos in a pan", twos, valley(270, 480, 233, Camera(vx=60)), 24, 72, times=rhythm(72, 12, (2,)), grain=gr),
        harmless("cartoon", threes, room(288, 512, 234, walk=80), 24, 72, times=rhythm(72, 8, (3,))),
        harmless("pan, compressed", threes, street(360, 640, 235, Camera(vx=50)), 24, 72, times=rhythm(72, 8, (3,)), crf=21),
        harmless("pan", a, street(360, 640, 236, Camera(vx=70)), 30, 90, times=rhythm(90, 24, (1, 1, 1, 2)), grain=gr),
        harmless("hand-held, compressed", a, valley(270, 480, 237, Camera(sway=6, vx=30)), 30, 90, times=rhythm(90, 24, (1, 1, 1, 2)), crf=20),
        harmless("pan", b, valley(270, 480, 238, Camera(vx=80)), 60, 120, times=rhythm(120, 24, (3, 2)), grain=gr),
        harmless("face, compressed", b, face(384, 384, 239, Camera(sway=5), sway=14), 60, 120, times=rhythm(120, 24, (3, 2)), crf=20),
    ]
    return out


def _stills() -> list[Case]:
    off, on = "still shot, no grain", "still shot with grain"
    still_face = face(384, 384, 243, sway=0)
    return [
        harmless("valley", off, valley(270, 480, 241), 24, 60, times=[0.0] * 60),
        harmless("street, compressed", off, street(360, 640, 242), 30, 60, times=[0.0] * 60, crf=24),
        harmless("face", off, still_face, 24, 60, times=[0.0] * 60),
        harmless("valley, fine", on, valley(270, 480, 244), 24, 60, times=[0.0] * 60, grain=(1, 2.0, 0.6), live_grain=True),
        harmless("street, coarse", on, street(360, 640, 245), 24, 60, times=[0.0] * 60, grain=(2, 6.0, 1.1), live_grain=True),
        harmless("face, compressed", on, still_face, 24, 60, times=[0.0] * 60, grain=(3, 3.5, 0.8), live_grain=True, crf=23),
    ]


def _movement() -> list[Case]:
    gr = (1, 1.5, 0.6)
    out = []
    g = "passing object"
    out += [
        harmless("bright bus", g, street(360, 640, 251, extra=(bus(360, (226, 196, 60), -640, 560, 70),)), 24, 72, grain=gr),
        harmless("dark ball, close", g, valley(270, 480, 252, extra=(ball(230, (44, 40, 52), lambda t: (-380 + 420 * t, 20, 1, 0)),)), 24, 60, grain=gr),
        harmless("white ball bounces", g, valley(270, 480, 253, extra=(
            ball(90, (240, 240, 236), lambda t: (-260 + 170 * t, 60 - 150 * abs(math.sin(3.1 * t)), 1, 4 * t)),)), 24, 72),
        harmless("bus, compressed", g, street(360, 640, 254, Camera(vx=20), extra=(bus(360, (52, 84, 140), 760, -480, 70),)), 30, 90, crf=22),
    ]
    g = "fast pan"
    whip = Camera(path=lambda t: (900 / (1 + math.exp(-9 * (t - 1.4))), 0))
    out += [
        harmless("sharp", g, valley(270, 480, 255, Camera(vx=620)), 24, 60, grain=gr),
        harmless("motion blur", g, street(360, 640, 256, Camera(vx=700), shutter=0.02, samples=5), 24, 60, grain=gr, cost=4),
        harmless("whip pan", g, valley(270, 480, 257, whip, shutter=0.02, samples=6), 24, 72, crf=22, cost=5),
        harmless("tilt and pan", g, street(360, 640, 258, Camera(x=-300, y=-50, vx=420, vy=45)), 30, 60, crf=21),
    ]
    g = "hand-held shake"
    out += [
        harmless("gentle", g, street(360, 640, 259, Camera(sway=4, roll=0.004, seed=1)), 24, 72, grain=gr, cost=1.5),
        harmless("rough", g, valley(270, 480, 260, Camera(sway=16, roll=0.012, seed=2)), 24, 72, grain=gr, cost=1.5),
        harmless("compressed", g, face(384, 384, 261, Camera(sway=9, roll=0.008, seed=3)), 30, 75, crf=22, cost=1.5),
    ]
    g = "plain camera move"
    out += [
        harmless("slow pan", g, valley(270, 480, 262, Camera(vx=35)), 24, 72, grain=gr),
        harmless("push-in", g, street(360, 640, 263, Camera(vzoom=0.08)), 24, 72, grain=gr),
        harmless("face, barely moving", g, face(384, 384, 264), 25, 75, grain=(2, 2.5, 0.7)),
        harmless("low quality, short keyframe gap", g, valley(270, 480, 265, Camera(vx=20)), 24, 84, grain=(3, 2.5, 0.7), crf=31, gop=12),
    ]
    g = "pan across bright and dark"

    def alley(picture_seed: int, speed: float) -> SceneMaker:
        plain = street(360, 640, picture_seed, Camera(vx=speed, x=-100))

        def make() -> Scene:
            s = plain()
            front = s.parts[1].tex
            tone = 0.62 + 0.42 * np.sin(np.arange(front.shape[1]) * 2 * math.pi / front.shape[1] * 2)
            front[..., :3] *= tone[None, :, None].astype(np.float32)
            return s

        return make

    out += [
        harmless("street", g, alley(266, 130), 24, 84, grain=gr),
        harmless("street, faster, compressed", g, alley(267, 230), 24, 84, crf=21),
    ]
    return out


def _good_joins() -> list[Case]:
    g = "clean join"
    gr = (1, 1.5, 0.6)
    out = [
        joined("pan goes on", g, valley(270, 480, 271, Camera(vx=60)), 24, 36, 36, grain=gr),
        joined("hand-held goes on", g, street(360, 640, 272, Camera(sway=6, seed=5)), 30, 36, 36, grain=gr),
        joined("nearly still", g, face(384, 384, 273), 24, 36, 36, grain=gr, crf=23),
        joined("on twos", g, room(288, 512, 274), 24, 36, 36, twos=True),
    ]
    g = "clean loop"
    out += [
        harmless("camera swings", g, _loop_scene("valley", 275, 3, vx=60), 24, 72, mode="loop", crf=18, grain=gr),
        harmless("street, slow", g, _loop_scene("street", 276, 3, vx=20), 24, 72, mode="loop", crf=21),
        harmless("larger swing", g, _loop_scene("valley", 277, 2.5, vx=150), 24, 60, mode="loop", crf=18),
        harmless("still picture with grain", g, face(384, 384, 278, sway=0), 24, 48, times=[0.0] * 48, mode="loop", crf=18, grain=gr, live_grain=True),
    ]
    return out


def cases() -> list[Case]:
    faults = (
        _whole_frame_flicker() + _local_flicker() + _opposite_flicker() + _boiling() + _held_frames()
        + _broken_rhythm() + _joins() + _step_inside() + _drift() + _loops()
    )  # fmt: skip
    fine = _edits() + _light() + _rhythms() + _stills() + _movement() + _good_joins()
    return faults + fine
