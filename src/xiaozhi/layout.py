"""Pixel layout of the WeChat 4.x Linux main window, relative to its top-left corner.

Measured on a 917x667 window. The bot resizes the window to this size at start, so the
offsets stay valid. A wrong size is a recoverable error, not a silent misclick.
"""
from __future__ import annotations

from dataclasses import dataclass

from .screen import Rect

EXPECTED_W, EXPECTED_H = 917, 667


@dataclass(frozen=True)
class Layout:
    win: Rect

    def abs(self, rx: int, ry: int) -> tuple[int, int]:
        return self.win.x + rx, self.win.y + ry

    def region(self, rx0: int, ry0: int, rx1: int, ry1: int) -> tuple[int, int, int, int]:
        return self.win.x + rx0, self.win.y + ry0, self.win.x + rx1, self.win.y + ry1

    # --- regions (relative) ---
    @property
    def messages(self) -> tuple[int, int, int, int]:  # scrolling chat history, banner excluded
        return self.region(316, 128, 914, 518)

    @property
    def header(self) -> tuple[int, int, int, int]:  # chat title
        return self.region(324, 43, 760, 80)

    @property
    def search_box(self) -> tuple[int, int]:
        return self.abs(169, 60)

    @property
    def input_box(self) -> tuple[int, int]:
        return self.abs(560, 550)

    @property
    def input_top(self) -> int:  # first pixel row of the input box
        return self.win.y + 520

    @property
    def file_button(self) -> tuple[int, int]:
        return self.abs(420, 634)

    # --- native voice message (click-to-record), measured live 2026-12-12 ---
    # ONE click on the toolbar horn starts recording immediately: the input row
    # turns into a timer pill flanked by a gray cancel X and a green send
    # circle. There is no hold-to-talk on this build (holding was verified to
    # never open a capture stream); the previous mic-toggle model pointed at
    # the ASR voice-input mic, a different feature.
    @property
    def voice_horn_button(self) -> tuple[int, int]:
        """Toolbar horn icon: ONE click starts recording."""
        return self.abs(814, 634)

    @property
    def voice_cancel_button(self) -> tuple[int, int]:
        """Gray circle with an X, left of the timer pill while recording."""
        return self.abs(665, 629)

    @property
    def voice_send_button(self) -> tuple[int, int]:
        """Green circle with an up arrow, right of the timer pill while
        recording: ONE click submits the message."""
        return self.abs(876, 630)

    @property
    def voice_send_region(self) -> tuple[int, int, int, int]:
        """Pixel band the green send circle must occupy while recording
        (measured bbox rel x863-889 y617-643, plus margin)."""
        return self.region(857, 611, 895, 649)

    @property
    def search_results(self) -> tuple[int, int, int, int]:
        # Tall enough to reach the Group Chats rows: web suggestions (5 rows)
        # sit above the 'Group Chats' header, pushing the real chat rows to
        # rel-y ≈ 250-330; the old bottom (330) cut them off entirely, so
        # _real_hits only ever saw the header and never a clickable row.
        return self.region(64, 75, 410, 470)

    @property
    def chat_list(self) -> tuple[int, int, int, int]:
        """Left sidebar: the recent-chat rows (group cards). The search panel
        overlays this exact area, so rows read here are chat rows either way."""
        return self.region(64, 100, 410, 600)

    @property
    def whole(self) -> tuple[int, int, int, int]:
        return self.region(0, 0, self.win.w, self.win.h)

    @property
    def watch_region(self) -> tuple[int, int, int, int]:
        """Message area plus the unread-pill band above it: the pill appearing is the
        only on-screen signal of new messages when the view is not scrolled to the
        bottom, so change detection must cover it too."""
        return self.region(316, 82, 914, 518)

    @property
    def input_region(self) -> tuple[int, int, int, int]:
        """The text input box, used to verify a paste actually landed there
        (a modal dialog steals focus and swallows ctrl+v silently)."""
        return self.region(316, 518, 914, 618)
