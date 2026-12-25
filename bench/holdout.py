"""The holdout set. Do not tune on it, and do not read it if you work on the engine.

It uses other scenes, sizes, frame rates, strengths, places and seeds than the
development set, and some fault shapes that the development set does not have. It is meant
to be run once a version is finished. If a result here leads to a change in the engine,
say so where the result is published, because the set is then no longer unseen.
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


def forest(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """Tree trunks at three depths over leaf litter. Tall dark shapes, strong parallax."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 120, 1728
        yy, _ = grid(th, tw)
        haze = gradient(th, tw, (0, (196, 210, 178)), (0.6, (150, 166, 130)), (1, (96, 104, 80)))
        paint(haze, 0.6 * np.clip(cloud(r, th, tw, 1.4, 2.5, 90) * 0.5, 0, 1), (92, 122, 74))
        parts: list = [Layer(haze, 0.1, 500, th / 2)]
        for depth, count, wide, tone in ((0.3, 15, 13, 1.35), (0.6, 9, 24, 1.0), (1.0, 5, 44, 0.72)):
            tex = blank(th, tw)
            bark = cloud(r, th, tw, 0.9, 1.0, 18)
            bark = (bark + np.roll(bark, 3, 0) + np.roll(bark, 7, 0) + np.roll(bark, 11, 0)) / 2.8
            floor = (0.70 + 0.12 * depth) * th + ridge(r, tw, 6)
            paint(tex, yy - floor, textured(np.array((112, 88, 58)) * tone, cloud(r, th, tw, 0.7, 0.9, 14), 26))
            skin = textured(np.array((104, 86, 70)) * tone, bark, 20)
            for k in range(count):
                x = (k + r.uniform(0.2, 0.8)) * tw / count
                half = wide * r.uniform(0.7, 1.3)
                mark(tex, "box", 0.36 * th, min(max(x, half + 4), tw - half - 4), 0.44 * th, half, skin, 4, 1.4)
            parts.append(Layer(tex, depth, r.uniform(200, 1500), th / 2))
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def shelves(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """A shop shelf full of jars, boxes and labels. Small hard shapes everywhere."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 100, 1440
        tex = np.empty((th, tw, 3), np.float32)
        tex[:] = textured((92, 76, 62), cloud(r, th, tw, 1.0, 1.0, 50), 12)
        rows = 4
        tall = th / rows
        for k in range(rows):
            base = (k + 1) * tall - 12
            x = 8.0
            while x < tw - 60:
                wide, high = r.uniform(24, 58), r.uniform(0.45, 0.8) * tall
                tone = r.uniform((40, 40, 40), (235, 215, 200))
                shape = r.random()
                cy, cx = base - high / 2, x + wide / 2
                if shape < 0.6:
                    mark(tex, "box", cy, cx, high / 2, wide / 2 - 1, tone, 2 if shape < 0.3 else wide / 4)
                    mark(tex, "box", cy + 2, cx, high / 5, wide / 2 - 3, np.minimum(tone * 0.4 + 140, 250))
                    mark(tex, "box", cy + 2, cx, 2, wide / 2 - 9, tone * 0.5)
                else:
                    mark(tex, "ellipse", base - wide / 2, cx, wide / 2, wide / 2 - 1, tone)
                    mark(tex, "ellipse", base - wide * 0.65, cx - wide * 0.15, wide / 9, wide / 9, (250, 250, 246), soft=2)
                x += wide + r.uniform(1, 9)
            mark(tex, "box", base + 6, tw / 2, 6, tw, (148, 116, 82))
            mark(tex, "box", base + 11, tw / 2, 1.5, tw, (58, 42, 30))
        rail = blank(th, tw)
        for x0 in range(140, tw, 480):
            mark(rail, "box", th / 2, x0, th, 9, textured((176, 178, 182), cloud(r, th, tw, 0.8, 1, 30), 4))
        parts = [Layer(tex, 0.7, 500, th / 2), Layer(rail, 1.0, 420, th / 2)]
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def dunes(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """Sand with ripples under a low sun. Bright, smooth, almost one colour."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 110, 1620
        yy, xx = grid(th, tw)
        sky = gradient(th, tw, (0, (240, 176, 116)), (0.5, (250, 220, 168)), (1, (250, 232, 200)))
        mark(sky, "ellipse", 0.24 * th, 0.30 * tw, 26, 26, (255, 250, 232), soft=5)
        parts: list = [Layer(sky, 0.04, 0.32 * tw, th / 2)]
        for k, (depth, top, tone) in enumerate(((0.25, 0.44, (206, 150, 104)), (0.55, 0.56, (218, 166, 112)), (1.0, 0.72, (196, 140, 88)))):
            tex = blank(th, tw)
            line = top * th + ridge(r, tw, 0.08 * th, 2.0, 12)
            waves = 2 * math.pi * (xx * round(0.02 * tw) / tw + yy / (11 + 5 * k)) + 1.6 * cloud(r, th, tw, 1.8, 6, 90)
            grains = cloud(r, th, tw, 0.4, 0.8, 6)
            paint(tex, yy - line + 0.5, textured(tone, np.sin(waves) + 0.5 * grains, 7))
            parts.append(Layer(tex, depth, 300 + 350 * k, th / 2))
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def night(h: int, w: int, seed: int, camera: Camera = Camera(), extra: tuple = (), light=None, **blur) -> SceneMaker:
    """A city at night: near-black walls, small bright windows, glowing lamps, wet road."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 90, 1500
        yy, _ = grid(th, tw)
        sky = gradient(th, tw, (0, (12, 16, 34)), (0.7, (44, 40, 62)), (1, (52, 44, 58)))
        town = blank(th, tw)
        x = 0.0
        while x < tw - 50:
            wide, top = float(min(r.uniform(60, 150), tw - x)), r.uniform(0.12, 0.5) * th
            mark(town, "box", (top + th) / 2, x + wide / 2, (th - top) / 2, wide / 2, r.uniform((14, 15, 24), (36, 34, 46)))
            for wy in np.arange(top + 12, 0.70 * th, 19):
                for wx in np.arange(x + 10, x + wide - 6, 15):
                    if r.random() < 0.42:
                        lamp = np.array((250, 206, 128)) if r.random() < 0.7 else np.array((160, 200, 250))
                        mark(town, "box", wy, wx, 5, 3.6, lamp * r.uniform(0.35, 1.0))
            x += wide
        road = blank(th, tw)
        streaks = cloud(r, th, tw, 1.0, 1.4, 26)
        streaks = np.maximum(sum(np.roll(streaks, 5 * k, 0) for k in range(8)) / 5 - 0.5, 0)
        paint(road, yy - 0.77 * th, textured((38, 38, 48), cloud(r, th, tw, 0.8, 0.9, 16), 12))
        paint(road, np.clip(yy - 0.77 * th, 0, 1) * np.clip(streaks * 0.35, 0, 0.7), (214, 170, 110))
        for x0 in range(70, tw, 210):
            mark(road, "box", 0.60 * th, x0, 0.19 * th, 2.5, (22, 22, 26))
            mark(road, "ellipse", 0.41 * th, x0, 34, 34, (240, 196, 130), soft=50, strength=0.35)
            mark(road, "ellipse", 0.41 * th, x0, 8, 8, (255, 240, 206), soft=4)
        parts = [Layer(sky, 0.05, 700, th / 2), Layer(town, 0.45, 380, th / 2), Layer(road, 1.0, 240, th / 2)]
        return Scene(h, w, parts + [m() for m in extra], camera, light, **blur)

    return make


def sea(h: int, w: int, seed: int, camera: Camera = Camera(), speed: float = 50, rock: float = 0.09, light=None) -> SceneMaker:
    """A flat cartoon sea with a boat that rocks and three layers of waves."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 60, 1200
        yy, xx = grid(th, tw)
        ink = (24, 34, 60)
        sky = np.empty((th, tw, 3), np.float32)
        sky[:] = r.uniform((150, 200, 220), (200, 230, 245))
        mark(sky, "ellipse", 0.2 * th, 0.55 * tw, 34, 34, (255, 226, 120))
        for _ in range(7):
            cx, cy = r.uniform(0, tw), r.uniform(0.08, 0.35) * th
            for dx in (-22, 0, 24):
                mark(sky, "ellipse", cy, cx + dx, 13, 22, (250, 252, 252))
        parts: list = [Layer(sky, 0.1, 0.5 * tw, th / 2)]
        s = int(0.5 * h) // 2 * 2
        ky, kx = grid(s, s)
        k = s / 160
        boat = blank(s, s)
        hull = np.minimum(box(ky, kx, 116 * k, 80 * k, 22 * k, 62 * k, 14 * k), np.clip((ky / k - 96) + 0.5, 0, 1))
        paint(boat, hull, ink)
        paint(boat, np.minimum(box(ky, kx, 116 * k, 80 * k, 18 * k, 58 * k, 12 * k), np.clip(ky / k - 100, 0, 1)), (202, 78, 58))
        paint(boat, box(ky, kx, 60 * k, 78 * k, 42 * k, 2.5 * k), ink)
        sail = np.clip((kx / k - 82), 0, 1) * np.clip((ky / k - 22) * 0.8 - (kx / k - 82) + 0.5, 0, 1) * np.clip(88 - ky / k, 0, 1)
        paint(boat, sail, (250, 246, 232))

        def sail_path(t: float) -> tuple[float, float, float, float]:
            return -90 + speed * t, 0.06 * h + 5 * math.sin(2.7 * t), 1.0, rock * math.sin(2.1 * t)

        for k2, (depth, top, tone) in enumerate(((0.5, 0.60, (74, 150, 186)), (0.8, 0.70, (52, 122, 168)), (1.0, 0.82, (36, 92, 142)))):
            tex = blank(th, tw)
            line = top * th + (6 + 3 * k2) * np.abs(np.sin(xx * math.pi * (24 - 6 * k2) / tw))
            paint(tex, yy - line + 0.5, ink)
            paint(tex, yy - line - 3, tone)
            if k2 == 1:
                parts.append(Sprite(boat, sail_path, 0.8))
            # Each row of waves slides by itself.
            parts.append(Sprite(tex, lambda t, k2=k2: ((18 - 14 * k2) * t, 0.0, 1.0, 0.0), depth))
        return Scene(h, w, parts, camera, light)

    return make


def table(h: int, w: int, seed: int, camera: Camera = Camera(), light=None, turn: float = 0.0, **blur) -> SceneMaker:
    """Fruit on a checked cloth against a plain wall. A fine regular pattern and soft shade."""

    def make() -> Scene:
        r = np.random.default_rng(seed)
        th, tw = h + 100, w + 400
        yy, xx = grid(th, tw)
        back = textured((150, 146, 134), cloud(r, th, tw, 2.0, 3, 200), 6)
        weave = 0.5 + 0.5 * np.clip(3 * np.sin(2 * math.pi * xx / 26), -1, 1)
        weft = 0.5 + 0.5 * np.clip(3 * np.sin(2 * math.pi * yy / 18), -1, 1)
        cloth = np.array((232, 226, 214), np.float32) - ((weave + weft) / 2)[..., None] * np.array((40, 130, 140), np.float32)
        cloth *= (1 + 0.04 * cloud(r, th, tw, 0.5, 0.8, 5))[..., None]
        paint(back, yy - 0.60 * th, cloth)
        fruit = blank(th, tw)
        for k in range(7):
            cx, rad = tw / 2 + (k - 3) * 0.16 * w + r.uniform(-12, 12), r.uniform(0.07, 0.115) * w
            cy = 0.66 * th + r.uniform(-0.03, 0.05) * th
            tone = np.array([(206, 60, 44), (226, 150, 40), (120, 150, 60), (232, 202, 70)][k % 4], np.float32)
            mark(fruit, "ellipse", cy + rad * 0.9, cx + rad * 0.2, rad * 0.3, rad * 1.1, (60, 40, 40), soft=14, strength=0.5)
            lit = np.clip(1.2 - np.hypot(xx - cx + 0.35 * rad, yy - cy + 0.4 * rad) / rad * 0.55, 0.3, 1.2)
            speck = 1 + 0.05 * cloud(r, th, tw, 0.6, 0.9, 7)
            mark(fruit, "ellipse", cy, cx, rad, rad, tone * (lit * speck)[..., None], soft=1.5)
            mark(fruit, "ellipse", cy - 0.45 * rad, cx - 0.4 * rad, rad * 0.12, rad * 0.16, (252, 250, 244), soft=4, strength=0.8)
        parts = [Layer(back, 0.7, tw / 2, th / 2)]
        if turn:
            parts.append(Sprite(fruit, lambda t: (turn * math.sin(1.9 * t), 0, 1, 0), 1.0))
        else:
            parts.append(Layer(fruit, 1.0, tw / 2, th / 2))
        return Scene(h, w, parts, camera, light, **blur)

    return make


def bird(size: int, path, colour: tuple = (40, 42, 50)):
    """A dark shape with beating wings, drawn as a long soft box that tilts."""

    def make() -> Sprite:
        ky, kx = grid(size, size * 2)
        tex = blank(size, size * 2)
        c = size / 2
        for side in (-1, 1):
            lean = np.abs(kx - size) * 0.35
            paint(tex, np.clip(0.06 * size - np.abs(ky - c + lean - 0.12 * size) + 0.5, 0, 1) * (np.sign(kx - size) == side) * (np.abs(kx - size) < 0.86 * size), colour)
        paint(tex, ellipse(ky, kx, c, size, 0.12 * size, 0.2 * size), colour)
        return Sprite(tex, path)

    return make


def pillar(h: int, wide: int, colour: tuple, x0: float, speed: float, depth: float = 1.0):
    """A tall smooth object that crosses the whole height of the frame."""

    def make() -> Sprite:
        th, tw = int(1.5 * h), wide + 8
        ky, kx = grid(th, tw)
        tex = blank(th, tw)
        round_ = 0.65 + 0.35 * np.sin(np.clip((kx - 4) / wide, 0, 1) * math.pi)
        paint(tex, box(ky, kx, th / 2, tw / 2, th / 2 - 3, wide / 2, 3, 2), np.array(colour, np.float32) * round_[..., None])
        return Sprite(tex, lambda t: (x0 + speed * t, 0, 1.0, 0.0), depth)

    return make


# --------------------------------------------------------------------------------------
# Planted faults
# --------------------------------------------------------------------------------------

FLICKER = ("flicker",)
HOLD = ("hold",)
DRIFT = ("drift",)
JOIN = ("join",)
REPEAT_AT_JOIN = ("join", "hold")
STEP = ("join", "drift", "flicker")

PERCENT = "% of full brightness"
FRAMES = "frames"


class Dips(Flicker):
    """Flicker as single dark frames at uneven gaps, or beats that grow and fade."""

    def __init__(self, percent, start, end, at=None, swell=False, mask=None, tint=(1, 1, 1)):
        super().__init__(percent, start, end, "alternate", mask, tint=tint)
        self.at, self.swell = at, swell

    def __call__(self, picture, i):
        if not self.start <= i <= self.end:
            return picture
        if self.at is not None:
            value = -1.0 if i in self.at else 0.0
        else:
            middle, half = (self.start + self.end) / 2, (self.end - self.start) / 2 + 1
            value = (0.5 if i % 2 else -0.5) * math.cos((i - middle) / half * math.pi / 2)
        amount = value * self.percent / 100 * 255
        area = 1.0 if self.mask is None else self.mask(i)[..., None]
        core = picture if self.mask is None else picture[self.mask(i) >= 0.5]
        level = max(8.0, float((core @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean()))
        return picture * (1 + amount / level * area * self.tint)


def _whole_frame_flicker() -> list[Case]:
    g = "whole-frame flicker"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, bad, **more):
        out.append(planted(name, g, scene, fps, n, [Fault(FLICKER, a, b, level, percent, PERCENT)], [bad], **more))

    add("forest walk", forest(480, 832, 1011, Camera(vx=55, sway=3, seed=21)), 16, 49, MEDIUM, 3.4, 12, 36,
        Flicker(3.4, 12, 36, "alternate"), grain=(21, 1.8, 0.7))
    add("shelf, slow slide, faint", shelves(400, 704, 1012, Camera(vx=12)), 25, 80, WEAK, 1.3, 20, 66,
        Flicker(1.3, 20, 66, "pairs"), grain=(22, 1.2, 0.6))
    add("dark city", night(320, 576, 1013, Camera(vx=18)), 24, 78, MEDIUM, 2.0, 25, 58,
        Flicker(2.0, 25, 58, "alternate"), grain=(23, 1.8, 0.6))
    add("dunes, uneven dark frames", dunes(448, 448, 1014, Camera(vx=24)), 30, 90, MEDIUM, 4.0, 22, 65,
        Dips(4.0, 22, 65, at=(22, 27, 34, 38, 45, 53, 58, 65)), grain=(24, 1.5, 0.6))
    add("still life, swells and fades", table(400, 704, 1015), 24, 72, MEDIUM, 3.6, 14, 56,
        Dips(3.6, 14, 56, swell=True), crf=21)
    add("cartoon sea", sea(480, 480, 1016), 30, 72, STRONG, 7.0, 30, 48, Flicker(7.0, 30, 48, "wave4"))
    add("tall forest, random, faint", forest(576, 320, 1017, Camera(vx=-22)), 24, 80, WEAK, 1.6, 18, 60,
        Flicker(1.6, 18, 60, "random", seed=5), crf=19, grain=(25, 1.2, 0.6))
    return out


def _local_flicker() -> list[Case]:
    g = "small local flicker"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, bad, **more):
        fault = Fault(FLICKER, a, b, level, percent, PERCENT, bad.mask.region(a, b))
        out.append(planted(name, g, scene, fps, n, [fault], [bad], **more))

    m = Mask(480, 832, 0.18, 0.34, 0.09, 0.14)
    add("tree crown", forest(480, 832, 1021), 16, 49, MEDIUM, 5.5, 14, 38, Flicker(5.5, 14, 38, "alternate", m), grain=(31, 1.5, 0.6))
    m = Mask(400, 704, 0.58, 0.38, 0.08, 0.11, "box", 6)
    add("block on a shelf", shelves(400, 704, 1022, Camera(vx=16)), 24, 78, MEDIUM, 7.0, 28, 60, Flicker(7.0, 28, 60, "pairs", m), grain=(32, 1.5, 0.6))
    m = Mask(320, 576, 0.75, 0.80, 0.12, 0.13)
    add("wet road at night", night(320, 576, 1023), 24, 72, MEDIUM, 4.5, 18, 50, Flicker(4.5, 18, 50, "alternate", m), grain=(33, 1.6, 0.6))
    cam = Camera(vx=-48)
    m = Mask(448, 448, 0.48, 0.68, 0.12, 0.10, move=attached(cam, 0.55, 30, 44))
    add("patch of sand that moves", dunes(448, 448, 1024, cam), 30, 84, STRONG, 9.0, 28, 60, Flicker(9.0, 28, 60, "alternate", m), grain=(34, 1.5, 0.6))
    m = Mask(400, 704, 0.47, 0.60, 0.07, 0.10)
    add("one fruit, faint", table(400, 704, 1025), 25, 75, WEAK, 2.8, 16, 62, Flicker(2.8, 16, 62, "alternate", m), grain=(35, 1.3, 0.6))
    m = Mask(480, 480, 0.80, 0.22, 0.12, 0.12)
    add("cartoon sky, compressed", sea(480, 480, 1026), 24, 72, MEDIUM, 5.0, 22, 52, Flicker(5.0, 22, 52, "third", m), crf=22)
    m = Mask(576, 320, 0.52, 0.80, 0.18, 0.08)
    add("tall frame, uneven", forest(576, 320, 1027, Camera(sway=5, seed=9)), 24, 76, STRONG, 11.0, 22, 58,
        Dips(11.0, 22, 58, at=(22, 26, 33, 37, 45, 51, 58), mask=m), crf=20)
    m = Mask(480, 832, 0.88, 0.62, 0.06, 0.10)
    add("near the edge, push-in", shelves(480, 832, 1028, Camera(vzoom=0.035)), 16, 49, MEDIUM, 8.0, 14, 38, Flicker(8.0, 14, 38, "random", m, seed=3), grain=(36, 1.4, 0.6))
    return out


def _opposite_flicker() -> list[Case]:
    g = "two areas in opposite phase"
    out = []

    def add(name, scene, fps, n, level, percent, a, b, pattern, one, two, **more):
        faults = [Fault(FLICKER, a, b, level, percent, PERCENT, one.region(a, b))]
        bad = [Flicker(percent, a, b, pattern, one), Flicker(percent, a, b, pattern, two, sign=-1)]
        out.append(planted(name, g, scene, fps, n, faults, bad, **more))

    add("top and bottom of a shelf", shelves(400, 704, 1031), 24, 72, MEDIUM, 6.0, 20, 52, "alternate",
        Mask(400, 704, 0.40, 0.22, 0.12, 0.13), Mask(400, 704, 0.52, 0.76, 0.12, 0.13), grain=(41, 1.5, 0.6))
    add("two parts of a dune", dunes(320, 576, 1032, Camera(vx=14)), 25, 75, WEAK, 3.8, 20, 60, "pairs",
        Mask(320, 576, 0.25, 0.74, 0.12, 0.15), Mask(320, 576, 0.72, 0.74, 0.12, 0.15), grain=(42, 1.4, 0.6))
    add("fruit against cloth", table(448, 448, 1033), 30, 80, STRONG, 9.5, 24, 54, "alternate",
        Mask(448, 448, 0.34, 0.60, 0.11, 0.11), Mask(448, 448, 0.66, 0.86, 0.12, 0.10), crf=21)
    add("forest, compressed", forest(480, 832, 1034, Camera(vx=10)), 16, 49, MEDIUM, 7.0, 12, 38, "alternate",
        Mask(480, 832, 0.24, 0.40, 0.09, 0.15), Mask(480, 832, 0.72, 0.46, 0.09, 0.15), crf=20)
    return out


def _boiling() -> list[Case]:
    g = "texture boiling"
    out = []

    def add(name, scene, fps, n, level, amount, unit, a, b, effect, **more):
        fault = Fault(FLICKER, a, b, level, amount, unit, effect.mask.region(a, b))
        out.append(planted(name, g, scene, fps, n, [fault], [effect], **more))

    change = "% typical change per redraw"
    add("leaf litter", forest(480, 832, 1041, Camera(vx=20)), 16, 49, MEDIUM, 6.0, change, 12, 40,
        Boil(6.0, 12, 40, Mask(480, 832, 0.5, 0.86, 0.42, 0.11, "box"), 10, 11), grain=(51, 1.5, 0.6))
    add("sand, faint", dunes(448, 448, 1042), 24, 74, WEAK, 3.0, change, 18, 60,
        Boil(3.0, 18, 60, Mask(448, 448, 0.55, 0.80, 0.30, 0.14), 8, 12), grain=(52, 1.2, 0.6))
    add("wall behind the fruit, every third frame", table(400, 704, 1043), 24, 72, MEDIUM, 5.5, change, 15, 59,
        Boil(5.5, 15, 59, Mask(400, 704, 0.5, 0.20, 0.36, 0.15), 14, 13, 3), grain=(53, 1.4, 0.6))
    add("cartoon outlines", sea(480, 480, 1044, speed=16), 24, 72, MEDIUM, 1.4, "pixels of bending", 0, 71,
        Wobble(1.4, 0, 71, Mask(480, 480, 0.5, 0.5, 0.8, 0.8, "box"), 20, 14, 3))
    add("shelf, compressed", shelves(400, 704, 1045, Camera(vx=9)), 25, 75, STRONG, 9.0, change, 25, 60,
        Boil(9.0, 25, 60, Mask(400, 704, 0.30, 0.55, 0.16, 0.22), 9, 15, 2), crf=22)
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

    add("one frame lost", forest(480, 832, 1051, Camera(vx=85)), 16, 49, WEAK, [(24, 1, "skip")], grain=(61, 1.5, 0.6))
    add("two frames, slide", shelves(400, 704, 1052, Camera(vx=65)), 30, 80, WEAK, [(41, 2, "pause")], grain=(62, 1.4, 0.6))
    add("five frames at night", night(320, 576, 1053, Camera(vx=60)), 24, 76, MEDIUM, [(28, 5, "skip")], grain=(63, 1.5, 0.6))
    add("fourteen frames", dunes(448, 448, 1054, Camera(vx=95)), 30, 90, STRONG, [(38, 14, "pause")])
    add("live grain on a held picture", forest(576, 320, 1055, Camera(vx=70)), 24, 74, STRONG, [(26, 8, "skip")], grain=(64, 2.2, 0.7), live_grain=True)
    add("cartoon boat stops", sea(480, 480, 1056, speed=70), 24, 72, MEDIUM, [(33, 4, "pause")], crf=20)
    add("three short holds", shelves(400, 704, 1057, Camera(vx=-90, x=500)), 25, 85, MEDIUM,
        [(18, 2, "skip"), (39, 2, "pause"), (62, 4, "skip")], crf=21)
    add("moving fruit only", table(400, 704, 1058, turn=70), 24, 72, MEDIUM, [(9, 3, "skip")], grain=(65, 1.0, 0.6))
    return out


def _broken_rhythm() -> list[Case]:
    g = "broken twos or threes"
    out = []

    def add(name, scene, fps, level, pattern, base, **more):
        times, at, breaks = [], 0, []
        for k, long in enumerate(pattern):
            times += [k * base / fps] * long
            if long != base:
                breaks.append((at, at + long - 1))
            at += long
        n = len(times)
        amount = max(abs(p - base) for p in pattern)
        fault = Fault(HOLD, breaks[0][0], breaks[-1][1], level, amount, "frames too long or short")
        out.append(planted(name, g, scene, fps, n, [fault], times=times, clean_times=rhythm(n, fps / base, (base,)), **more))

    add("boat on twos, one on five", sea(480, 480, 1061), 24, MEDIUM, [2] * 13 + [5] + [2] * 19, 2)
    add("boat on twos, one on three", sea(480, 480, 1062, speed=90), 24, WEAK, [2] * 18 + [3] + [2] * 14, 2)
    add("forest on threes, one on eight", forest(576, 320, 1063, Camera(vx=70)), 24, STRONG, [3] * 9 + [8] + [3] * 13, 3, grain=(71, 1.4, 0.6))
    add("twos fall apart", shelves(400, 704, 1064, Camera(vx=50)), 24, STRONG, [2] * 14 + [3, 5, 1, 4] + [2] * 12, 2, crf=21)
    return out


def _joins() -> list[Case]:
    out = []
    g = "repeated frames at a join"

    def repeat(name, scene, fps, level, back, **more):
        fault = Fault(REPEAT_AT_JOIN, 0, 0, level, back, FRAMES)
        out.append(joined(name, g, scene, fps, 32, 40, [fault], back=back, **more))

    repeat("one frame, forest", forest(480, 832, 1071, Camera(vx=60)), 16, WEAK, 1, grain=(81, 1.4, 0.6))
    repeat("one frame, cartoon", sea(480, 480, 1072, speed=80), 24, WEAK, 1)
    repeat("four frames, dunes", dunes(320, 576, 1073, Camera(vx=80)), 30, MEDIUM, 4, grain=(82, 1.4, 0.6))
    repeat("eight frames, shelf", shelves(400, 704, 1074, Camera(sway=8, seed=13)), 24, STRONG, 8, crf=22)

    g = "brightness or colour step at a join"

    def jump(name, scene, fps, level, *grades, **more):
        fault = Fault(JOIN, 0, 0, level, sum(abs(p) for p, _ in grades), PERCENT)
        out.append(joined(name, g, scene, fps, 40, 32, [fault], grades=grades, **more))

    jump("darker, faint", forest(480, 832, 1075, Camera(vx=18)), 16, WEAK, (-2.4, "light"), grain=(83, 1.4, 0.6))
    jump("brighter", dunes(448, 448, 1076, Camera(vx=30)), 24, MEDIUM, (4.6, "light"), grain=(84, 1.4, 0.6))
    jump("colder", table(400, 704, 1077), 25, MEDIUM, (-4.5, "warm"), grain=(85, 1.4, 0.6))
    jump("magenta, faint", shelves(400, 704, 1078, Camera(vx=8)), 24, WEAK, (2.8, "magenta"), grain=(86, 1.3, 0.6))
    jump("night gets much brighter", night(320, 576, 1079, Camera(vx=15)), 24, STRONG, (7.0, "light"), crf=22)
    jump("greener and darker", sea(480, 480, 1080), 30, STRONG, (-6.0, "magenta"), (-5.0, "light"))
    return out


def _step_inside() -> list[Case]:
    g = "step inside one file"
    out = []

    def add(name, scene, fps, n, level, percent, mode, at, **more):
        fault = Fault(STEP, at - 1, at, level, abs(percent), PERCENT)
        out.append(planted(name, g, scene, fps, n, [fault], [Grade(percent, mode, step(at))], **more))

    add("forest darker", forest(480, 832, 1081, Camera(vx=25)), 16, 49, MEDIUM, -4.5, "light", 27, grain=(91, 1.5, 0.6))
    add("fruit brighter, faint", table(400, 704, 1082), 24, 74, WEAK, 2.4, "light", 33, grain=(92, 1.2, 0.6))
    add("dunes colder", dunes(448, 448, 1083, Camera(vx=20)), 30, 80, STRONG, -7.0, "warm", 47, crf=21)
    add("shelf magenta", shelves(400, 704, 1084, Camera(sway=3, seed=14)), 24, 72, MEDIUM, 4.5, "magenta", 29, grain=(93, 1.4, 0.6))
    return out


def _drift() -> list[Case]:
    out = []

    def add(g, name, scene, fps, n, level, percent, mode, unit=PERCENT, a=0, b=None, **more):
        b = n - 1 if b is None else b
        fault = Fault(DRIFT, a, b, level, abs(percent), unit)
        out.append(planted(name, g, scene, fps, n, [fault], [Grade(percent, mode, ramp(a, b))], **more))

    g = "slow brightness drift"
    add(g, "fruit, faint, darker", table(400, 704, 1091), 24, 100, WEAK, -3.5, "light", grain=(101, 1.4, 0.6))
    add(g, "forest", forest(480, 832, 1092, Camera(vx=8)), 16, 81, MEDIUM, 9.0, "light", grain=(102, 1.4, 0.6))
    add(g, "night", night(320, 576, 1093, Camera(sway=3, seed=15)), 24, 96, STRONG, 15.0, "light", crf=22)
    add(g, "rises, then stays", shelves(400, 704, 1094), 24, 96, MEDIUM, 7.0, "light", a=20, b=80, grain=(103, 1.4, 0.6))
    g = "slow colour drift"
    add(g, "dunes to magenta", dunes(448, 448, 1095, Camera(vx=8)), 30, 96, MEDIUM, 7.0, "magenta", grain=(104, 1.4, 0.6))
    add(g, "forest colder, faint", forest(576, 320, 1096), 24, 96, WEAK, -3.6, "warm", grain=(105, 1.4, 0.6))
    add(g, "fruit warmer, compressed", table(448, 448, 1097), 25, 96, STRONG, 12.0, "warm", crf=21)
    g = "slow contrast drift"
    spread = "% growth of contrast"
    add(g, "shelf", shelves(400, 704, 1098, Camera(vx=6)), 24, 96, MEDIUM, 22.0, "contrast", spread, grain=(106, 1.4, 0.6))
    add(g, "forest, strong", forest(576, 320, 1099), 24, 90, STRONG, 45.0, "contrast", spread, crf=20)
    add(g, "forest, faint, less", forest(480, 832, 1100), 16, 65, WEAK, -12.0, "contrast", spread, grain=(107, 1.4, 0.6))
    return out


def _loops() -> list[Case]:
    g = "bad loop"
    out = []

    def add(name, scene, fps, n, level, amount, unit, bad=(), times=None, **more):
        fault = Fault(REPEAT_AT_JOIN, 0, 0, level, amount, unit)
        out.append(planted(name, g, scene, fps, n, [fault], bad, times=times, mode="loop", crf=19, **more))

    around = Camera(vx=70, period=2.0)
    add("ends a fifth too early", forest(576, 320, 1101, around), 30, 60, STRONG, 12, FRAMES, times=[i / 30 * 48 / 60 for i in range(60)])
    add("ends a little early", dunes(320, 576, 1102, Camera(vx=80, period=2.5)), 24, 60, MEDIUM, 6, FRAMES,
        times=[i / 24 * 54 / 60 for i in range(60)], grain=(111, 1.2, 0.6))
    add("darker at the end", shelves(400, 704, 1103, Camera(vx=35, period=3.0)), 24, 72, MEDIUM, 6.0, PERCENT,
        [Grade(-6.0, "light", ramp(10, 71))], grain=(112, 1.2, 0.6))
    add("magenta at the end, faint", table(448, 448, 1104), 24, 72, WEAK, 3.0, PERCENT, [Grade(3.0, "magenta", ramp(0, 71))], grain=(113, 1.2, 0.6))
    add("first frame shown again", forest(576, 320, 1105, Camera(vx=110, period=2.0)), 30, 60, WEAK, 1, FRAMES,
        times=[i / 30 * 60 / 59 for i in range(59)] + [0.0])
    return out


# --------------------------------------------------------------------------------------
# Harmless look-alikes
# --------------------------------------------------------------------------------------


def _edits() -> list[Case]:
    f = forest(320, 576, 1201, Camera(vx=35))
    s = shelves(320, 576, 1202, Camera(vx=-20))
    d = dunes(320, 576, 1203, Camera(vx=25))
    n = night(320, 576, 1204, Camera(vx=20))
    c = sea(320, 576, 1205)
    t = table(320, 576, 1206, Camera(vx=16))
    d2 = dunes(320, 576, 1207, Camera(vx=-30, x=400))
    g = (201, 1.5, 0.6)
    out = [
        edited("forest to night", "cut", [(f, 0, 30), (n, 0, 42)], 24, grain=g),
        edited("dune to dune", "cut", [(d, 0, 40), (d2, 0, 32)], 25, grain=g),
        edited("four shots, compressed", "cut", [(t, 0, 20), (c, 0, 20), (s, 0, 20), (f, 0, 20)], 24, crf=23),
        edited("day and night by turns", "quick cuts", [((d, n)[k % 2], k / 4, 7) for k in range(11)], 24, grain=g),
        edited("five frames each", "quick cuts", [((f, t, s, c, d, n)[k % 6], k / 3, 5) for k in range(15)], 25),
        edited("twelve frames each, compressed", "quick cuts", [((c, s, n)[k % 3], k / 3, 12) for k in range(7)], 30, crf=22),
        edited("long", "dissolve", [(f, 0, 56), (d, 0, 56)], 24, 36, grain=g),
        edited("very short, compressed", "dissolve", [(n, 0, 36), (t, 0, 36)], 24, 6, crf=21),
        edited("shelf to cartoon", "dissolve", [(s, 0, 44), (c, 0, 44)], 30, 16),
    ]
    fades = "fade"
    out += [
        harmless("dunes from white", fades, d, 25, 75, [Fade(lambda i: 1 - ramp(0, 30)(i), (255, 255, 255))], grain=g),
        harmless("forest to black, short", fades, f, 24, 70, [Fade(ramp(54, 63))], grain=g),
        harmless("down and up, twice, compressed", fades, t, 24, 90,
                 [Fade(lambda i: max(0.0, 1 - abs(i - 24) / 11, 1 - abs(i - 66) / 11))], crf=22),
    ]
    return out


def _light() -> list[Case]:
    out = []
    one, storm = "one flash", "lightning"
    gr = (211, 1.5, 0.6)
    out += [
        harmless("two frames in the forest", one, forest(480, 832, 1211), 16, 49, [Flash(480, 832, [(25, 0.75, 0.01), (26, 0.6, 0.01)])], grain=gr),
        harmless("camera flash at a table", one, table(448, 448, 1212), 30, 75, [Flash(448, 448, [(41, 0.95, 2.2)], 0.8, 0.2)], grain=gr),
        harmless("shot at night, compressed", one, night(320, 576, 1213, Camera(vx=22)), 24, 72,
                 [Flash(320, 576, [(33, 1.0, 0.6)], 0.62, 0.62, 0.16, (255, 214, 140))], crf=22),
    ]
    dim = lambda p, t: p * 0.4  # noqa: E731
    out += [
        harmless("four strokes over dunes", storm, dunes(448, 448, 1214, light=dim), 30, 90,
                 [Flash(448, 448, [(34, 0.5, 0.7), (37, 0.85, 0.6), (41, 0.4, 0.8), (46, 0.7, 3.5)], 0.3, 0.0, 0.9, (216, 224, 255))], grain=gr),
        harmless("city storm, compressed", storm, night(320, 576, 1215, Camera(vx=12)), 24, 80,
                 [Flash(320, 576, [(20, 0.6, 1.2), (24, 0.8, 2.0), (58, 0.7, 1.5)], 0.5, 0.0, 0.8, (210, 220, 255))], crf=21),
    ]
    g = "moving light"
    torch = moving_pool(320, 576, lambda t: (0.5 + 0.42 * math.sin(1.5 * t), 0.55), 0.17, 1.6, (1.0, 0.95, 0.8))
    rays = moving_pool(480, 832, lambda t: (0.15 + 0.16 * t, 0.3), 0.3, 0.4, (1.0, 0.96, 0.7))
    dusk = lambda p, t: p * np.array([1 - 0.02 * t, 1 - 0.035 * t, 1 - 0.03 * t], np.float32)  # noqa: E731
    out += [
        harmless("torch in a dark street", g, night(320, 576, 1216, light=torch), 24, 84, grain=gr),
        harmless("sun through trees", g, forest(480, 832, 1217, Camera(vx=15), light=rays), 16, 65, grain=gr),
        harmless("shade over fruit", g, table(400, 704, 1218, light=moving_pool(400, 704, lambda t: (-0.3 + 0.5 * t, 0.5), 0.3, -0.5, (1, 1, 1))), 25, 80, crf=21),
        harmless("sun goes down a little", g, dunes(448, 448, 1219, Camera(vx=10), light=dusk), 24, 72, grain=gr),
    ]
    g = "water shimmer"
    out += [
        harmless("sea of sand and glints", g, dunes(448, 448, 1220, light=Shimmer(448, 448, 0.6, 21, 70, 3.5, 30)), 24, 72, grain=gr),
        harmless("wet road", g, night(320, 576, 1221, Camera(vx=10), light=Shimmer(320, 576, 0.74, 22, 60, 3, 48)), 30, 78),
        harmless("cartoon water, compressed", g, sea(480, 480, 1222, light=Shimmer(480, 480, 0.68, 23, 50, 6, 26)), 24, 72, crf=22),
    ]
    return out


def _rhythms() -> list[Case]:
    gr = (221, 1.5, 0.6)
    twos, threes = "animation on twos", "animation on threes"
    a, b = "24 fps inside 30", "24 fps inside 60"
    slow = Camera(vx=45)
    return [
        harmless("boat", twos, sea(480, 480, 1231), 24, 76, times=rhythm(76, 12, (2,))),
        harmless("shelf, starts on the second half", twos, shelves(400, 704, 1232, slow), 30, 80, times=rhythm(81, 15, (2,))[1:], grain=gr),
        harmless("boat, compressed", twos, sea(480, 480, 1233, speed=85), 25, 74, times=rhythm(74, 12.5, (2,)), crf=22),
        harmless("boat", threes, sea(480, 480, 1234, speed=75), 24, 78, times=rhythm(78, 8, (3,)), crf=20),
        harmless("forest", threes, forest(576, 320, 1235, slow), 24, 75, times=rhythm(75, 8, (3,)), grain=gr),
        harmless("dunes", a, dunes(320, 576, 1236, Camera(vx=75)), 30, 88, times=rhythm(90, 24, (1, 2, 1, 1))[2:], grain=gr),
        harmless("shelf, compressed", a, shelves(400, 704, 1237, Camera(sway=7, vx=20, seed=16)), 30, 85, times=rhythm(85, 24, (2, 1, 1, 1)), crf=21),
        harmless("night", b, night(320, 576, 1238, Camera(vx=65)), 60, 130, times=rhythm(131, 24, (2, 3))[1:], grain=gr),
        harmless("forest, compressed", b, forest(576, 320, 1239, Camera(vx=55, sway=4, seed=17)), 60, 120, times=rhythm(120, 24, (3, 2)), crf=21),
    ]


def _stills() -> list[Case]:
    off, on = "still shot, no grain", "still shot with grain"
    return [
        harmless("night", off, night(320, 576, 1241), 24, 55, times=[0.0] * 55),
        harmless("fruit, compressed", off, table(400, 704, 1242), 25, 60, times=[0.0] * 60, crf=23),
        harmless("forest, coarse", on, forest(480, 832, 1243), 16, 45, times=[0.0] * 45, grain=(231, 5.0, 1.2), live_grain=True),
        harmless("dunes, fine", on, dunes(448, 448, 1244), 30, 60, times=[0.0] * 60, grain=(232, 2.5, 0.6), live_grain=True),
        harmless("night, noisy, compressed", on, night(320, 576, 1245), 24, 60, times=[0.0] * 60, grain=(233, 7.0, 0.8), live_grain=True, crf=24),
    ]


def _movement() -> list[Case]:
    gr = (241, 1.5, 0.6)
    out = []
    g = "passing object"
    out += [
        harmless("pillar goes by", g, shelves(400, 704, 1251, Camera(vx=20), extra=(pillar(400, 130, (216, 212, 204), -500, 470),)), 24, 66, grain=gr),
        harmless("dark pillar, fast", g, dunes(448, 448, 1252, extra=(pillar(448, 170, (30, 26, 30), 420, -760),)), 30, 60, grain=gr),
        harmless("bird over dunes", g, dunes(320, 576, 1253, extra=(bird(70, lambda t: (-330 + 230 * t, -70 + 14 * math.sin(4 * t), 1, 0.25 * math.sin(9 * t))),)), 24, 76),
        harmless("three posts, compressed", g, forest(480, 832, 1254, extra=tuple(pillar(480, 60, (222, 206, 150), -600 - 260 * k, 640) for k in range(3))), 16, 49, crf=22),
    ]
    g = "fast pan"
    out += [
        harmless("shelf, sharp", g, shelves(400, 704, 1255, Camera(vx=780)), 30, 62, grain=gr),
        harmless("forest, motion blur", g, forest(320, 576, 1256, Camera(vx=-560), shutter=0.021, samples=5), 24, 56, grain=gr, cost=3),
        harmless("swing and stop, compressed", g, dunes(320, 576, 1257, Camera(vx=18, path=lambda t: (700 * (1 - math.exp(-2.6 * max(0.0, t - 0.8))), 0)), shutter=0.018, samples=4), 24, 66, crf=22, cost=3),
    ]
    g = "hand-held shake"
    out += [
        harmless("table", g, table(448, 448, 1258, Camera(sway=6, roll=0.006, seed=31)), 30, 66, grain=gr, cost=1.6),
        harmless("walking in a forest", g, forest(320, 576, 1259, Camera(sway=13, roll=0.010, vx=40, seed=32)), 24, 66, grain=gr, cost=1.8),
        harmless("night, compressed", g, night(320, 576, 1260, Camera(sway=10, roll=0.007, seed=33)), 24, 66, crf=23, cost=1.8),
    ]
    g = "plain camera move"
    out += [
        harmless("forest, slow", g, forest(480, 832, 1261, Camera(vx=28)), 16, 49, grain=gr),
        harmless("pull-out", g, shelves(400, 704, 1262, Camera(zoom=1.22, vzoom=-0.06)), 24, 66, grain=gr),
        harmless("checked cloth, very slow", g, table(400, 704, 1263, Camera(vx=9)), 24, 72, grain=gr),
        harmless("low quality, many keyframes", g, forest(320, 576, 1264, Camera(vx=24)), 24, 84, grain=(242, 2.5, 0.7), crf=32, gop=10),
    ]
    g = "pan across bright and dark"

    def patchy(speed: float, seed: int) -> SceneMaker:
        plain = dunes(320, 576, seed, Camera(vx=speed))

        def make() -> Scene:
            s = plain()
            for part in s.parts[1:]:
                wide = part.tex.shape[1]
                tone = 0.7 + 0.3 * np.sin(np.arange(wide) * 2 * math.pi / wide * 3 + 1)
                part.tex[..., :3] *= tone[None, :, None].astype(np.float32)
            return s

        return make

    out += [
        harmless("dunes in patches", g, patchy(170, 1265), 24, 80, grain=gr),
        harmless("from lamp to lamp", g, night(320, 576, 1266, Camera(vx=150)), 24, 80, crf=21),
    ]
    return out


def _good_joins() -> list[Case]:
    g = "clean join"
    gr = (251, 1.5, 0.6)
    out = [
        joined("forest goes on", g, forest(480, 832, 1271, Camera(vx=45)), 16, 24, 24, grain=gr),
        joined("boat goes on", g, sea(480, 480, 1272, speed=70), 30, 40, 32),
        joined("shaky shelf goes on", g, shelves(400, 704, 1273, Camera(sway=9, seed=41)), 24, 32, 40, grain=gr, crf=22),
    ]
    g = "clean loop"
    out += [
        harmless("dunes swing", g, dunes(320, 576, 1274, Camera(vx=70, period=2.5)), 24, 60, mode="loop", crf=19, grain=gr),
        harmless("shelf swings slowly", g, shelves(400, 704, 1275, Camera(vx=18, period=3.0)), 24, 72, mode="loop", crf=22),
        harmless("forest, wide swing", g, forest(576, 320, 1276, Camera(vx=130, period=2.0)), 30, 60, mode="loop", crf=18, grain=gr),
    ]
    return out


def cases() -> list[Case]:
    faults = (
        _whole_frame_flicker() + _local_flicker() + _opposite_flicker() + _boiling() + _held_frames()
        + _broken_rhythm() + _joins() + _step_inside() + _drift() + _loops()
    )  # fmt: skip
    fine = _edits() + _light() + _rhythms() + _stills() + _movement() + _good_joins()
    return faults + fine
