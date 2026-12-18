"""Perception channels (ADR 0002 S2): each turns one raw source — the
rendered screen, a tail of some store — into Jobs and bus events.
Channels only perceive; deciding, pacing and sending belong to the core."""
from .screen import ScreenChannel, SeenSet

__all__ = ["ScreenChannel", "SeenSet"]
