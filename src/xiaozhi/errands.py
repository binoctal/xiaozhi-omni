"""Small errands asked for in the group: web lookup or one short piece of writing."""
from __future__ import annotations

import re

# The server-side search tool shape verified against the live endpoint on
# 2026-12-13. Omitting `name` makes the endpoint answer HTTP 400.
SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}

TOO_LONG = "这个太长，群里发不了"
WONT_DO = "这个我不帮着做"

_MD_LINK = re.compile(r"\[([^\[\]]+)\]\((?:https?://|www\.)[^\s)]+\)", re.IGNORECASE)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\[\]()（）「」『』，。！？；、一-鿿]+", re.IGNORECASE)


def finish(text: str) -> str:
    """Strip links from an errand answer; an empty answer becomes a plain miss."""
    out = _MD_LINK.sub(r"\1", text)
    out = _URL.sub("", out).strip()
    return out or "没查到"


class Limiter:
    """In-memory per-person errand pacing. Restarting resets it on purpose."""

    def __init__(self, limit: int = 2, window: float = 600) -> None:
        self.limit = int(limit)
        self.window = float(window)
        self.hits: dict[str, list[float]] = {}

    def allow(self, who: str, now: float) -> bool:
        times = [t for t in self.hits.get(who, []) if now - t < self.window]
        if len(times) >= self.limit:
            self.hits[who] = times
            return False
        times.append(now)
        self.hits[who] = times
        return True
