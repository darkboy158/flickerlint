"""Every limit flickerlint uses, in one place.

Brightness and colour are percent of full scale: 0 is black, 100 is white.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Settings:
    #: Time ranges in seconds that the user marked as intended, such as a strobe or a cut-out.
    ignore: list[tuple[float, float]] = field(default_factory=list)
    #: Fail when drift passes this many percent. None keeps drift at review. The limits below still say
    #: from where drift is worth a look.
    max_drift: float | None = None

    #: Whole-frame flicker counts from this swing. People start to notice an even flicker of the
    #: whole picture at about one percent.
    flicker_frame: float = 0.8
    #: Flicker in one area counts from this swing. Small areas are harder to see than a whole frame.
    flicker_area: float = 1.5
    #: Ups and downs in a row that make a fail. Six are three full cycles. Lightning and camera
    #: flashes have fewer.
    flicker_swings: int = 6
    #: One up or down may take at most this many seconds. Slower change is moving light or drift.
    flicker_swing_seconds: float = 0.2
    #: One single jump of the whole frame, up and back down, is worth a look from this size.
    single_flash: float = 2.0

    #: Extra repeated frames inside motion that make a fail. One repeated frame is a review.
    hold_frames: int = 2

    #: Slow change of brightness over one shot that is worth a look.
    drift_brightness: float = 2.0
    #: Slow change of colour over one shot that is worth a look.
    drift_colour: float = 1.2
    #: Slow change of contrast over one shot, in percent of the contrast at its start.
    drift_contrast: float = 7.0

    #: Step in brightness between two clips, or inside a shot, that is worth a look or a fail.
    join_brightness: float = 1.2
    #: The same for colour.
    join_colour: float = 0.8

    #: A check has to cover at least this many percent of the clip. Below that, a clean result says too
    #: little, and the clip is marked for review.
    covered: float = 50.0

    #: Share of the picture that is fully white, in percent, before it is mentioned.
    clipped_area: float = 5.0

    #: Frame rate to assume for a folder of images.
    image_fps: float = 24.0
    #: Longest side of the small copy that is measured. Larger is slower and finds smaller areas.
    working_size: int = 384

    def __post_init__(self) -> None:
        self.ignore = [_time_range(r) for r in self.ignore]
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "ignore" or (f.name == "max_drift" and v is None):
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"The setting {f.name} must be a number above zero.")
        if not 128 <= self.working_size <= 1024:
            raise ValueError("The setting working_size must be between 128 and 1024.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError("Unknown setting: " + ", ".join(unknown) + ".")
        return cls(**data)


def _time_range(value) -> tuple[float, float]:
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError("A time range to ignore needs a start and an end in seconds.") from None
    if not (0 <= a < b) or not math.isfinite(b):
        raise ValueError("A time range to ignore must start at 0 or later and end after it starts.")
    return a, b
