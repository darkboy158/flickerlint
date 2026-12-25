"""Compares each frame with the one before it, after removing motion.

All brightness and colour values are percent of full scale (0 to 100), so limits read the same
for every video. The picture is measured on a small copy, split three ways:

    block   16 x 16 pixels   motion is found per block
    tile     8 x 8 pixels    brightness change is measured per tile
    cell     4 x 4 pixels    shows whether a change inside a tile is even, or detail moving about
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BLOCK, TILE, CELL = 16, 8, 4
#: Furthest motion that can be followed, in quarter-size pixels: 5 * 4 = 20 small pixels, about
#: 5 percent of the picture width per frame. Faster motion is treated as "not measured".
REACH = 5
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32) / 2.55
#: Rec. 709 colour differences, scaled so that full saturation reaches about 50.
_CB = (np.array([0, 0, 1], np.float32) / 2.55 - _LUMA) / 1.8556
_CR = (np.array([1, 0, 0], np.float32) / 2.55 - _LUMA) / 1.5748
_YCC = np.stack([_LUMA, _CB, _CR], axis=1).astype(np.float32)


@dataclass
class Look:
    """One small frame prepared for comparison."""

    luma: np.ndarray
    chroma: np.ndarray  # half size, 2 channels first
    detail: list[np.ndarray]  # local contrast at full, half and quarter size
    half: np.ndarray
    quarter: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray


@dataclass
class Step:
    """What changed from the frame before. Arrays are laid out like the picture."""

    change: np.ndarray  # tile: brightness change with motion removed
    tint: np.ndarray  # block, 2: colour change with motion removed
    uneven: np.ndarray  # tile: spread of the change between the cells around it
    rough: np.ndarray  # tile: pixel noise left after the best match
    miss: np.ndarray  # block: share of the picture detail that found no match, 0 to about 1.4
    moved: np.ndarray  # block, 2: motion in small pixels (down, right)
    plain: np.ndarray  # tile: change without removing motion, average size
    elsewhere: np.ndarray  # tile: True if something close by looked just like this a frame ago
    entered: np.ndarray  # tile: True if this part was outside the picture a frame ago


def _halve(a: np.ndarray) -> np.ndarray:
    rows = a[::2] + a[1::2]
    return (rows[:, ::2] + rows[:, 1::2]) * 0.25


def _blur(a: np.ndarray, r: int) -> np.ndarray:
    """Box average with radius r, edges repeated."""
    n = 2 * r + 1
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge")
    p[0, :] = 0
    p[:, 0] = 0
    c = p.cumsum(0, dtype=np.float64).cumsum(1)
    return ((c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)).astype(np.float32)


def _averages(size: int, part: int) -> np.ndarray:
    """A matrix that averages a flattened size x size patch over its part x part squares.

    A product with it gives the same numbers as reshape and mean, several times faster.
    """
    n = size // part
    square = np.arange(size) // part
    which = (square[:, None] * n + square[None, :]).ravel()
    return (which[:, None] == np.arange(n * n)).astype(np.float32) / (part * part)


_CELLS, _TILES = _averages(BLOCK, CELL), _averages(BLOCK, TILE)
_CELLS_IN_TILES = _averages(BLOCK // CELL, TILE // CELL)


def _spread(e: np.ndarray) -> np.ndarray:
    """Variance of each patch."""
    flat = e.reshape(len(e), -1)
    n = flat.shape[1]
    middle = flat.sum(1) / n
    return np.maximum(np.einsum("ij,ij->i", flat, flat) / n - middle * middle, 0)


def _by_grid(blocks: np.ndarray, gh: int, gw: int, k: int) -> np.ndarray:
    """(gh*gw, k, k) values per block to one (gh*k, gw*k) picture."""
    return blocks.reshape(gh, gw, k, k).transpose(0, 2, 1, 3).reshape(gh * k, gw * k)


class Comparer:
    def __init__(self, width: int, height: int):
        if width % BLOCK or height % BLOCK:
            raise ValueError("The working size must be a multiple of 16.")
        self.w, self.h = width, height
        self.gw, self.gh = width // BLOCK, height // BLOCK
        by, bx = np.mgrid[0:self.gh, 0:self.gw]
        self.by, self.bx = by.ravel(), bx.ravel()

    def look(self, rgb: np.ndarray) -> Look:
        ycc = rgb.reshape(-1, 3).astype(np.float32) @ _YCC
        ycc = ycc.reshape(self.h, self.w, 3)
        luma = np.ascontiguousarray(ycc[..., 0])
        chroma = np.stack([_halve(ycc[..., 1]), _halve(ycc[..., 2])])
        half = _halve(luma)
        quarter = _halve(half)
        # Taking away the local average makes the match blind to brightness changes, so flicker
        # cannot be mistaken for motion.
        detail = [luma - _blur(luma, 5), half - _blur(half, 4), quarter - _blur(quarter, 3)]
        p = np.pad(luma, 1, mode="edge")
        return Look(luma, chroma, detail, half, quarter,
                    (p[1:-1, 2:] - p[1:-1, :-2]) / 2, (p[2:, 1:-1] - p[:-2, 1:-1]) / 2)

    # -- motion ---------------------------------------------------------------------------------

    def _coarse(self, a: Look, b: Look) -> np.ndarray:
        """Whole-pixel motion per block on the quarter-size picture."""
        r, n = REACH, 2 * REACH + 1
        qh, qw = self.h // 4, self.w // 4
        prev = np.pad(a.detail[2], r, mode="edge")
        views = sliding_window_view(prev, (qh, qw))
        cost = np.abs(views - b.detail[2])
        cost = cost[..., ::4, :] + cost[..., 1::4, :] + cost[..., 2::4, :] + cost[..., 3::4, :]
        cost = cost[..., ::4] + cost[..., 1::4] + cost[..., 2::4] + cost[..., 3::4]
        cost = cost.reshape(n * n, self.gh, self.gw)
        # Neighbours vote too. A lone 4 x 4 patch fits too many places by chance.
        p = np.pad(cost, ((0, 0), (1, 1), (1, 1)), mode="edge")
        p = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
        cost = (p[:, :, :-2] + 2 * p[:, :, 1:-1] + p[:, :, 2:]) / 16
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        far = np.hypot(dy, dx).reshape(-1, 1, 1).astype(np.float32)
        # Flat areas fit everywhere. A small charge for distance keeps them still.
        best = (cost * (1 + 0.02 * far) + 0.15 * far).reshape(n * n, -1).argmin(0)
        return np.stack([best // n - r, best % n - r], axis=1)

    def _patches(self, picture: np.ndarray, y: np.ndarray, x: np.ndarray, size: int, pad: int) -> np.ndarray:
        p = np.pad(picture, pad, mode="edge")
        lim_y, lim_x = p.shape[0] - size, p.shape[1] - size
        return sliding_window_view(p, (size, size))[np.clip(y + pad, 0, lim_y), np.clip(x + pad, 0, lim_x)]

    def _refine_half(self, a: Look, b: Look, d: np.ndarray, by: np.ndarray, bx: np.ndarray) -> np.ndarray:
        """One pixel search on the half-size picture, then a guess between pixels."""
        size, m = 16, 4
        y, x = by * 8 - m, bx * 8 - m
        pad = m + 2 * REACH + 4
        cur = self._patches(b.detail[1], y, x, size, m)
        prev = self._patches(a.detail[1], y + d[:, 0] - 1, x + d[:, 1] - 1, size + 2, pad)
        cost = np.empty((3, 3, len(y)), np.float32)
        for i in range(3):
            for j in range(3):
                cost[i, j] = np.abs(prev[:, i:i + size, j:j + size] - cur).reshape(len(y), -1).mean(1)
        flat = cost.reshape(9, -1) + np.array([.03, .02, .03, .02, 0, .02, .03, .02, .03], np.float32)[:, None]
        k = flat.argmin(0)
        i, j, n = k // 3, k % 3, np.arange(len(y))

        def between(lo, mid, hi):
            bend = lo - 2 * mid + hi
            return np.where(bend > 1e-3, 0.5 * (lo - hi) / np.maximum(bend, 1e-3), 0).clip(-0.5, 0.5)

        fy = np.where(i == 1, between(cost[0, j, n], cost[1, j, n], cost[2, j, n]), 0)
        fx = np.where(j == 1, between(cost[i, 0, n], cost[i, 1, n], cost[i, 2, n]), 0)
        return np.stack([d[:, 0] + i - 1 + fy, d[:, 1] + j - 1 + fx], axis=1)

    def _shifted(self, picture, base_y, base_x, d, size, pad):
        """Patches of ``picture`` moved by a fraction of a pixel."""
        whole = np.floor(d).astype(int)
        f = (d - whole).astype(np.float32)
        p = self._patches(picture, base_y + whole[:, 0], base_x + whole[:, 1], size + 1, pad)
        fy, fx = f[:, 0, None, None], f[:, 1, None, None]
        rows = p[:, :-1] * (1 - fy) + p[:, 1:] * fy
        return rows[:, :, :-1] * (1 - fx) + rows[:, :, 1:] * fx

    def _follow(self, a: Look, b: Look, cur, d, y, x, size):
        """Least squares: motion between pixels and an even brightness change, solved together."""
        pad = size - BLOCK + 4 * REACH + 4
        sx, sy = self._patches(b.slope_x, y, x, size, 4), self._patches(b.slope_y, y, x, size, 4)
        sx = sx - sx.mean((1, 2), keepdims=True)
        sy = sy - sy.mean((1, 2), keepdims=True)
        n = size * size
        # The added constant stops flat, noisy blocks from inventing motion.
        xx = np.einsum("bij,bij->b", sx, sx) + 0.05 * n
        yy = np.einsum("bij,bij->b", sy, sy) + 0.05 * n
        xy = np.einsum("bij,bij->b", sx, sy)
        det = xx * yy - xy * xy
        limit = 4 * REACH + 3
        d = d.clip(-limit, limit)
        best = cur - self._shifted(a.luma, y, x, d, size, pad)
        best_var = _spread(best)
        for _ in range(2):
            ex, ey = np.einsum("bij,bij->b", sx, best), np.einsum("bij,bij->b", sy, best)
            step_x = ((yy * ex - xy * ey) / det).clip(-1.5, 1.5)
            step_y = ((xx * ey - xy * ex) / det).clip(-1.5, 1.5)
            trial = (d + np.stack([step_y, step_x], axis=1)).astype(np.float32).clip(-limit, limit)
            e = cur - self._shifted(a.luma, y, x, trial, size, pad)
            var = _spread(e)
            ok = var < best_var
            best[ok], d[ok] = e[ok], trial[ok]
            best_var = np.where(ok, var, best_var)
        return d, best, best_var

    # -- one step -------------------------------------------------------------------------------

    def step(self, a: Look, b: Look) -> Step:
        """The change from ``a`` to ``b``."""
        gh, gw, nb = self.gh, self.gw, self.gh * self.gw
        m, size = 4, BLOCK + 8
        y, x = self.by * BLOCK - m, self.bx * BLOCK - m
        cur = self._patches(b.luma, y, x, size, m)
        still = cur - self._patches(a.luma, y, x, size, m)
        still_var = _spread(still)
        d = np.zeros((nb, 2), np.float32)
        diff = still
        # Blocks where nothing but an even brightness change happened need no search.
        busy = np.nonzero(still_var > 1e-3)[0]
        if len(busy):
            diff = still.copy()
            coarse = 2 * self._coarse(a, b)[busy]
            start = 2 * self._refine_half(a, b, coarse, self.by[busy], self.bx[busy]).astype(np.float32)
            found, e, var = self._follow(a, b, cur[busy], start, y[busy], x[busy], size)
            # Motion must beat standing still clearly, or noise would make still areas wander.
            moves = still_var[busy] > var * 1.1 + 0.01
            diff[busy[moves]] = e[moves]
            d[busy[moves]] = found[moves]

        inner = diff[:, m:m + BLOCK, m:m + BLOCK].reshape(nb, -1)
        cells = inner @ _CELLS
        tiles = cells @ _CELLS_IN_TILES
        # Spread of the cells around the tile, but not a smooth slope across the block, which is what
        # a soft-edged flicker looks like.
        left = cells - tiles @ (_CELLS_IN_TILES.T * 4)
        uneven = np.sqrt((left * left) @ _CELLS_IN_TILES)
        fine = inner - cells @ (_CELLS.T * CELL * CELL)
        rough = np.sqrt((fine * fine) @ _TILES)

        now = cur[:, m:m + BLOCK, m:m + BLOCK]
        texture = np.sqrt(_spread(now - now[:, :1, :1]))  # near zero, where float32 is exact
        miss = np.sqrt(_spread(inner)) / (texture + 0.5)

        half = d / 2
        go = np.nonzero(d.any(1))[0]
        cy, cx = self.by[go] * 8, self.bx[go] * 8
        tint = np.empty((nb, 2), np.float32)
        for c in range(2):
            tint[:, c] = _halve(_halve(_halve(b.chroma[c] - a.chroma[c]))).ravel()
            if len(go):
                old = self._shifted(a.chroma[c], cy, cx, half[go], 8, 2 * REACH + 4)
                tint[go, c] = (self._patches(b.chroma[c], cy, cx, 8, 0) - old).mean((1, 2))

        plain = np.abs(still[:, m:m + BLOCK, m:m + BLOCK].reshape(nb, -1) @ _CELLS) @ _CELLS_IN_TILES

        change = _by_grid(tiles, gh, gw, 2)
        return Step(change=change, tint=tint.reshape(gh, gw, 2), uneven=_by_grid(uneven, gh, gw, 2),
                    rough=_by_grid(rough, gh, gw, 2), miss=miss.reshape(gh, gw), moved=d.reshape(gh, gw, 2),
                    plain=_by_grid(plain, gh, gw, 2), elsewhere=self._elsewhere(a, b, change),
                    entered=self._entered(d.reshape(gh, gw, 2)))

    def _entered(self, d: np.ndarray) -> np.ndarray:
        """Tiles at the border that a camera move has just brought into the picture."""
        gh, gw = self.gh, self.gw
        out = np.zeros((gh * 2, gw * 2), bool)
        ty, tx = np.arange(gh * 2) * TILE, np.arange(gw * 2) * TILE
        # New content often finds no match at the border, so the block next to it, further inside,
        # has a say too.
        inward = d.copy()
        inward[0], inward[-1] = d[min(1, gh - 1)], d[max(gh - 2, 0)]
        inward[:, 0], inward[:, -1] = inward[:, min(1, gw - 1)].copy(), inward[:, max(gw - 2, 0)].copy()
        for way in (d, inward):
            dy = np.repeat(np.repeat(way[..., 0], 2, 0), 2, 1)
            dx = np.repeat(np.repeat(way[..., 1], 2, 0), 2, 1)
            y, x = ty[:, None] + dy, tx[None, :] + dx
            out |= (y < -0.5) | (x < -0.5) | (y > self.h - TILE + 0.5) | (x > self.w - TILE + 0.5)
        return out

    def _elsewhere(self, a: Look, b: Look, change: np.ndarray) -> np.ndarray:
        """Where a changed tile looks just like something close by in the frame before.

        A passing object also changes the brightness of a fixed spot. Its picture was next door one
        frame earlier, while real flicker shows a brightness that was not there at all.
        """
        out = np.zeros(change.shape, bool)
        ty, tx = np.nonzero(np.abs(change) > 0.5)
        if not len(ty):
            return out
        r, size = REACH + 1, 4
        y, x = ty * 2 - 1, tx * 2 - 1  # a 4 x 4 patch on the quarter picture, centred on the tile
        now = self._patches(b.quarter, y, x, size, 1)
        near = self._patches(a.quarter, y - r, x - r, size + 2 * r, r + 1)
        spots = 2 * r + 1
        gap = np.zeros((len(ty), spots, spots), np.float32)
        for i in range(size):
            for j in range(size):
                gap += np.abs(near[:, i:i + spots, j:j + spots] - now[:, i, j, None, None])
        gap /= size * size
        # "Just like" means at least four times closer than the change itself.
        out[ty, tx] = gap.reshape(len(ty), -1).min(1) < 0.25 * np.abs(change[ty, tx])
        return out


class Track:
    """Everything measured from one clip, frame by frame. Only small numbers are kept, no pictures.

    Index t of a "step" array holds the change from frame t - 1 to frame t. Index 0 is all zero.
    """

    _STEP = ("change", "tint", "uneven", "rough", "miss", "moved", "plain", "elsewhere", "entered")

    def __init__(self) -> None:
        self.times: list[float] | np.ndarray = []
        self.keys: list[bool] | np.ndarray = []
        self._rows: dict[str, list[np.ndarray]] = {k: [] for k in (*self._STEP, "_level", "texture", "clip")}
        self._comparer: Comparer | None = None
        self._last: Look | None = None

    def add(self, image: np.ndarray, time: float, keyframe: bool = False) -> None:
        if self._comparer is None:
            self._comparer = Comparer(image.shape[1], image.shape[0])
        c = self._comparer
        now = c.look(image)
        step = c.step(self._last if self._last is not None else now, now)
        h, w = c.gh * 2, c.gw * 2
        level = np.empty((h, w, 3), np.float32)
        tiles = now.luma.reshape(h, TILE, w, TILE)
        level[..., 0] = tiles.mean((1, 3))
        level[..., 1:] = now.chroma.reshape(2, h, TILE // 2, w, TILE // 2).mean((2, 4)).transpose(1, 2, 0)
        rows = self._rows
        # Whole numbers in steps of 1/256 percent keep precision at half the memory.
        rows["_level"].append(np.round(level * 256).astype(np.int16))
        rows["texture"].append(tiles.std((1, 3)).astype(np.float16))
        rows["clip"].append(np.array([(now.luma > 99.0).mean(), (now.luma < 0.4).mean()], np.float32))
        for k in self._STEP:
            v = getattr(step, k)
            rows[k].append(v if v.dtype == bool else v.astype(np.float16))
        self.times.append(float(time))
        self.keys.append(bool(keyframe))
        self._last = now

    def finish(self) -> "Track":
        for k in list(self._rows):
            setattr(self, k, np.stack(self._rows.pop(k)))  # frees each list before the next is stacked
        self._last = self._comparer = None
        self.times = np.asarray(self.times)
        self.keys = np.asarray(self.keys)
        return self

    def __len__(self) -> int:
        return len(self.times)

    def level(self, a: int, b: int) -> np.ndarray:
        """Brightness and two colour differences per tile for frames a to b - 1, in percent."""
        return self._level[a:b].astype(np.float32) / 256

    def light(self, a: int, b: int) -> np.ndarray:
        """Only the brightness of ``level``, at a third of the memory."""
        return self._level[a:b, ..., 0].astype(np.float32) / 256


def in_parts(n: int, work, size: int = 1000) -> np.ndarray:
    """Joins ``work(slice)`` for all parts of ``n`` steps, so that long shots need no huge copies."""
    parts = [work(slice(a, min(n, a + size))) for a in range(0, n, size)]
    return np.concatenate(parts)
