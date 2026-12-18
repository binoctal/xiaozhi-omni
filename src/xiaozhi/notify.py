"""Desktop notification for the operator.

The bot drives WeChat on a headless Xvfb display that has no notification
daemon, so a stopped bot is invisible until someone reads the log. Alerts go
to the operator's own desktop session instead: the `notify` section of
config/bot.yaml names that session's display and D-Bus address.
"""
from __future__ import annotations

import logging
import os
import subprocess

log = logging.getLogger("notify")

APP = "xiaozhi-omni"


def _env(display: str, bus: str) -> dict[str, str]:
    """The bot's environment, pointed at the operator's session."""
    env = dict(os.environ)
    env["DISPLAY"] = display
    env["DBUS_SESSION_BUS_ADDRESS"] = bus
    return env


def desktop(title: str, body: str, display: str | None, bus: str | None,
            timeout: float = 5.0) -> bool:
    """Show a persistent critical notification on the operator's desktop.
    True when notify-send accepted it. Unconfigured or failing notifications
    are logged and swallowed: an alert must never take the bot down."""
    if not display or not bus:
        log.debug("notify not configured; alert only in the log: %s", title)
        return False
    try:
        done = subprocess.run(
            ["notify-send", "-u", "critical", "-t", "0", "-a", APP, title, body],
            env=_env(display, bus), timeout=timeout, check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("notify-send failed: %s", e)
        return False
    if done.returncode != 0:
        log.warning("notify-send exited %d; alert only in the log: %s",
                    done.returncode, title)
        return False
    return True
