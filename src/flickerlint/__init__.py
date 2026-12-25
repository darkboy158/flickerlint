"""flickerlint: finds faults over time in AI-generated video."""

from .engine import VERSION as __version__
from .engine import check, check_frames, check_join, check_loop
from .model import Finding, Lookalike, Report, Shot
from .settings import Settings
from .video import ReadError, read_frames

__all__ = [
    "Finding", "Lookalike", "ReadError", "Report", "Settings", "Shot", "__version__",
    "check", "check_frames", "check_join", "check_loop", "read_frames",
]
