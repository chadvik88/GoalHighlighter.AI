"""CPU soccer highlight clipper driven by the broadcast scoreboard."""

from goalhighlighter.scoreboard import GoalEvent, Reading, TrackResult, read_frame, track_video

__all__ = ["GoalEvent", "Reading", "TrackResult", "read_frame", "track_video"]
__version__ = "0.1.0"
