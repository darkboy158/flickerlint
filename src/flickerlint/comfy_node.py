"""ComfyUI node "Flickerlint: Check Video".

ComfyUI already brings numpy and PyAV, which is all flickerlint needs, so nothing has to be installed.
"""

from __future__ import annotations

import numpy as np

from . import engine, report as out
from .model import Report
from .settings import Settings

CELL = 448
MAX_STRIPS = 12


def _rgb(image) -> np.ndarray:
    """One ComfyUI image (height, width, channels, 0 to 1) as 8-bit RGB."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().float().numpy()
    image = np.asarray(image, dtype=np.float32)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    return (np.clip(np.nan_to_num(image[..., :3]), 0, 1) * 255 + 0.5).astype(np.uint8)


def _write(canvas: np.ndarray, words: list[tuple[int, int, int, str]]) -> np.ndarray:
    """Put text on a picture: x, y, size, words. ComfyUI always has Pillow. Without it the text is left out."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return canvas
    picture = Image.fromarray(canvas)
    pen = ImageDraw.Draw(picture)
    for x, y, size, text in words:
        try:
            font = ImageFont.load_default(size)
        except (TypeError, OSError):  # Pillow before 10.1 has one fixed size
            font = ImageFont.load_default()
        # The built-in font may lack letters that a message uses.
        pen.text((x, y), text.encode("latin-1", "replace").decode("latin-1"), fill=(255, 255, 255), font=font)
    return np.asarray(picture)


def evidence_strips(report: Report, frames: dict[int, np.ndarray]) -> np.ndarray:
    """One picture per finding, all the same size: up to three frames and their boosted difference."""
    strips = []
    height, width = next(iter(frames.values())).shape[:2]
    scale = CELL / max(width, height)
    cell_w, cell_h = max(2, round(width * scale)), max(2, round(height * scale))
    head, foot, gap = 40, 30, 8
    size = (head + cell_h + foot, 4 * cell_w + 3 * gap, 3)
    for n, f in out.by_importance(report)[:MAX_STRIPS]:
        proof = [i for i in out.evidence(report, f) if i in frames]
        if not proof:
            continue
        # Three frames fit next to the difference. The two that are compared must be among them.
        pair = out.compared_pair(report, f, frames)
        shown = sorted(list(dict.fromkeys([*(pair or ()), *proof]))[:3])
        canvas = np.full(size, 24, np.uint8)
        words = [(8, 8, int(min(22, size[1] / 64)), f"{n}. {out.LEVEL_NAMES.get(f.level, f.level)}: {out.KIND_NAMES.get(f.kind, f.kind)}, "
                  f"{out.span(f.start_time, f.end_time)}. {out.measured_words(f)}".rstrip())]
        crop = out.crop_box(f.region, width, height)

        def view(i):
            return frames[i] if crop is None else frames[i][crop[1]:crop[3], crop[0]:crop[2]]

        cells = [(f"{out.role(f, i)}, {out.frame_name(f, i)}" + (", close-up" if crop else ""), view(i)) for i in shown]
        if pair:
            picture, gain = out.difference(view(pair[0]), view(pair[1]))
            cells.append((f"Difference {pair[0]} to {pair[1]}, {out.boost_words(gain)}", picture))
        for k, (label, rgb) in enumerate(cells):
            x = k * (cell_w + gap)
            small = out.resize(rgb, cell_w, enlarge=True)[:cell_h, :cell_w]
            canvas[head:head + small.shape[0], x:x + small.shape[1]] = small
            words.append((x + 8, head + cell_h + 5, 16, label))
        strips.append(_write(canvas, words))
    if not strips:
        canvas = np.full(size, 24, np.uint8)
        strips = [_write(canvas, [(24, head, 34, f"{report.verdict}: no findings"),
                                  (24, head + 52, 20, out.MEANING["PASS"])])]
    return np.stack(strips)


def run(images, fps: float, max_drift: float = 0.0) -> tuple[Report, str, np.ndarray]:
    """The node's work without ComfyUI: the result, the text report, and the evidence as 8-bit pictures."""
    settings = Settings(max_drift=max_drift if max_drift > 0 else None)
    # One frame at a time, so a long batch is never copied as a whole.
    result = engine.check_frames((_rgb(image) for image in images), float(fps), settings, source="IMAGE batch")
    want = {i for _, f in out.by_importance(result)[:MAX_STRIPS] for i in out.evidence(result, f) if 0 <= i < len(images)}
    frames = {i: out.resize(_rgb(images[i]), 960) for i in sorted(want) or [0]}
    return result, out.render_text(result), evidence_strips(result, frames)


class FlickerlintCheckVideo:
    CATEGORY = "video"
    DESCRIPTION = ("Finds faults over time in a video: flicker, held or repeated frames, brightness and colour drift. "
                   "The images pass through unchanged. PASS means no limit was crossed in the parts measured. "
                   "It does not mean the video is good.")
    FUNCTION = "check"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN", "IMAGE")
    RETURN_NAMES = ("images", "report", "passed", "evidence")
    OUTPUT_TOOLTIPS = (
        "The same images, unchanged.",
        "The full report as text. Connect it to Preview as Text.",
        "True only for PASS. False for FAIL and also for REVIEW, where a person should look.",
        "One picture per finding: the frames before, during and after, and the boosted difference.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames of one video, in order."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                  "tooltip": "Frames per second of the video. It is used for timecodes and for "
                                             "judging how fast something repeats."}),
            },
            "optional": {
                "max_drift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1,
                                        "tooltip": "Fail when brightness or colour drifts by more than this percent "
                                                   "of full brightness within a shot. 0 only marks drift for review."}),
            },
        }

    def check(self, images, fps, max_drift=0.0):
        import torch  # only here, so that the module loads without it

        result, text, evidence = run(images, fps, max_drift)
        proof = torch.from_numpy(evidence.astype(np.float32) / 255.0)
        return {"ui": {"text": [text]}, "result": (images, text, result.verdict == "PASS", proof)}


NODE_CLASS_MAPPINGS = {"FlickerlintCheckVideo": FlickerlintCheckVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"FlickerlintCheckVideo": "Flickerlint: Check Video"}
