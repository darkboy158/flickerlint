"""Hand-made reports and frames for the output tests, so they do not depend on what the engine finds."""

import numpy as np

from flickerlint.model import Finding, Lookalike, Report, Shot

FPS = 24.0


def finding(kind="flicker", level="fail", start=24, end=47, measured=3.84, limit=1.2, evidence=(23, 25, 27, 48), **more):
    more.setdefault("unit", "% of full brightness")
    more.setdefault("message", "A small area gets brighter and darker 6 times in one second.")
    return Finding(kind=kind, level=level, start_frame=start, end_frame=end, start_time=start / FPS,
                   end_time=end / FPS, measured=measured, limit=limit, evidence_frames=list(evidence), **more)


def report(findings=None, **more):
    if findings is None:
        findings = [
            finding("drift", "review", 72, 131, 7.9, 4, (72, 102, 131), shot=1, message="The shot gets brighter."),
            finding(region=(0.6, 0.6, 0.2, 0.25)),
            finding("hold", "fail", 96, 104, 8, 1, (95, 97, 104, 105), shot=1, unit="repeated frames",
                    message="The picture stops for 8 frames."),
            finding("clipping", "note", 110, 131, 2.1, 1, (131,), shot=1, unit="% of the frame", message="Flat white."),
        ]
    values = dict(
        source="/home/someone/private/cabin.mp4", version="0.1.0", width=320, height=180, fps=FPS, frames=144,
        duration=6.0, shots=[Shot(0, 0, 71, 0.0, 3.0), Shot(1, 72, 143, 3.0, 6.0)], findings=findings,
        lookalikes=[Lookalike("cut", 72, 72, 3.0, 3.0, "The whole picture changes at once."),
                    Lookalike("fade", 132, 143, 5.5, 6.0, "It gets darker steadily.")],
        not_measured=["The edges, because the camera moves."], settings={"ignore": [], "max_drift": None},
        media={"codec": "h264", "bit_depth": 8})
    values.update(more)
    return Report(**values)


def picture(i, height=180, width=320):
    """A gradient with a small lamp that is bright on odd frames. Frames 97 to 104 are identical."""
    i = 97 if 97 <= i <= 104 else i
    y, x = np.mgrid[0:height, 0:width]
    img = np.stack([60 + 90 * x / width, 70 + 80 * y / height, 120 - 60 * x / width], axis=-1) + (i % 97) * 0.3
    img[int(height * 0.65):int(height * 0.8), int(width * 0.65):int(width * 0.75)] += 60 if i % 2 else 20
    return np.clip(img, 0, 255).astype(np.uint8)


def pictures(numbers, height=180, width=320):
    return {i: picture(i, height, width) for i in numbers}
