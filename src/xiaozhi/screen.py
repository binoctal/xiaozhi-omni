"""Screen access for the isolated display (never the user's desktop)."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from PIL import Image, ImageGrab


def grab(display: str) -> Image.Image:
    return ImageGrab.grab(xdisplay=display).convert("RGB")


def xenv(display: str) -> dict[str, str]:
    env = dict(os.environ)
    env["DISPLAY"] = display
    env.pop("WAYLAND_DISPLAY", None)
    return env


def run(display: str, *cmd: str, input: bytes | None = None, check: bool = True) -> str:
    out = subprocess.run(
        cmd, env=xenv(display), input=input, capture_output=True, check=check, timeout=30
    )
    return out.stdout.decode("utf-8", "ignore").strip()


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h


def main_window(display: str) -> tuple[str, Rect] | None:
    """(window id, geometry) of the largest visible window named exactly 'Weixin'."""
    try:
        ids = run(display, "xdotool", "search", "--onlyvisible", "--name", "^Weixin$").split()
    except subprocess.CalledProcessError:
        return None
    best: tuple[str, Rect] | None = None
    for wid in ids:
        geo = run(display, "xdotool", "getwindowgeometry", "--shell", wid)
        vals = dict(line.split("=") for line in geo.splitlines() if "=" in line)
        r = Rect(int(vals["X"]), int(vals["Y"]), int(vals["WIDTH"]), int(vals["HEIGHT"]))
        if best is None or r.w * r.h > best[1].w * best[1].h:
            best = (wid, r)
    return best
