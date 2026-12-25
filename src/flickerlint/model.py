"""Shared result types. Every part of flickerlint speaks in these."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FAIL = "fail"
REVIEW = "review"
NOTE = "note"
LEVELS = (FAIL, REVIEW, NOTE)

#: "incomplete" is about the check itself: the file ends early, or too little of it could be measured.
KINDS = ("flicker", "hold", "drift", "join", "clipping", "banding", "incomplete")

#: Things that look like faults to a simple checker and are reported as harmless.
LOOKALIKES = ("cut", "fade", "flash", "cadence", "still", "marked")


@dataclass
class Finding:
    """One problem, with enough detail for a person to check it."""

    kind: str
    level: str
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    measured: float
    limit: float
    unit: str
    message: str
    shot: int = 0
    #: x, y, width, height as fractions of the frame. None means the whole frame.
    region: tuple[float, float, float, float] | None = None
    #: Frames to show as proof, in order: usually before, during, after.
    evidence_frames: list[int] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Lookalike:
    """Something seen and judged harmless, with the reason."""

    kind: str
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    message: str


@dataclass
class Shot:
    index: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float


@dataclass
class Report:
    source: str
    version: str
    width: int
    height: int
    fps: float
    frames: int
    duration: float
    shots: list[Shot] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    lookalikes: list[Lookalike] = field(default_factory=list)
    #: Plain sentences about anything that could not be measured.
    not_measured: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    media: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        levels = {f.level for f in self.findings}
        if FAIL in levels:
            return "FAIL"
        return "REVIEW" if REVIEW in levels else "PASS"

    @property
    def exit_code(self) -> int:
        """0 for pass, 1 for fail, 2 for review. Usage and read errors use 3."""
        return {"PASS": 0, "FAIL": 1, "REVIEW": 2}[self.verdict]

    def sort(self) -> None:
        """Findings by weight, then by place."""
        self.findings.sort(key=lambda f: (LEVELS.index(f.level), f.start_frame))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["verdict"] = self.verdict
        return out
