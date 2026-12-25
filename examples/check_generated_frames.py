"""Check frames straight from a video model, before anything is saved.

    python examples/check_generated_frames.py
"""

import numpy as np

from flickerlint import check_frames
from flickerlint.report import render_text


def generate(seed: int, frames: int = 48) -> np.ndarray:
    """Stands in for your model. Returns frames, height, width, RGB as 8-bit numbers. Seed 0 flickers."""
    dots = np.random.default_rng(seed).normal(0, 1, (30, 80)).repeat(9, axis=0).repeat(9, axis=1)
    clip = []
    for i in range(frames):
        light = 18 if seed == 0 and 12 <= i < 36 and i % 2 else 0
        view = 120 + 25 * dots[:, 3 * i:3 * i + 480] + light  # the camera moves 3 pixels per frame
        clip.append(np.stack([view, view * 0.92, view * 0.8 + 16], axis=-1))
    return np.clip(clip, 0, 255).astype(np.uint8)


for seed in range(3):
    report = check_frames(generate(seed), fps=24, source=f"seed {seed}")
    print(render_text(report))
    if report.verdict == "PASS":
        print(f"Keeping seed {seed}. Now look at it yourself: PASS only covers what was measured.")
        break
