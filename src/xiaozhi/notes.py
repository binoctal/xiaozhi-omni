"""Per-person group notes and transcripts for recall.

The files are memory the group asked the bot to keep, not instructions. Access
is deliberately narrow: only configured group keys are ever read or written.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable


class Notes:
    """One JSON file per group: {username: [{"note": ..., "at": unix}, ...]}."""

    def __init__(self, dir: str | Path, allowed_groups: Iterable[str] = (),
                 per_person: int = 5, max_note_chars: int = 40) -> None:
        self.dir = Path(dir)
        self.allowed_groups = set(allowed_groups)
        self.per_person = per_person
        self.max_note_chars = max_note_chars

    def allow(self, group_keys: Iterable[str]) -> None:
        """Replace the groups this store may touch (talkers resolve after boot)."""
        self.allowed_groups = set(group_keys)

    def _allowed(self, group_key: str) -> bool:
        return bool(group_key) and group_key in self.allowed_groups

    def _path(self, group_key: str) -> Path:
        return self.dir / f"{group_key}.json"

    def _ensure_dir(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)

    def _read_map(self, group_key: str) -> dict[str, list[dict]]:
        if not self._allowed(group_key):
            return {}
        try:
            raw = json.loads(self._path(group_key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, list[dict]] = {}
        for username, entries in raw.items():
            if isinstance(username, str) and isinstance(entries, list):
                out[username] = [x for x in entries if isinstance(x, dict)]
        return out

    def _write_map(self, group_key: str, data: dict[str, list[dict]]) -> None:
        self._ensure_dir()
        path = self._path(group_key)
        fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=self.dir)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
                fh.write("\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
            os.chmod(path, 0o600)  # belt and braces: os.replace already carries tmp's mode
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def of(self, group_key: str, username: str) -> list[str]:
        """The notes kept for `username` in this group, oldest first."""
        entries = self._read_map(group_key).get(username, [])
        return [str(x.get("note", "")) for x in entries if str(x.get("note", ""))]

    def add(self, group_key: str, username: str, note: str, now: float) -> bool:
        """Append one note. False when the person's five-note allowance is full;
        nothing is written then."""
        if not self._allowed(group_key) or not username:
            return False
        data = self._read_map(group_key)
        entries = data.setdefault(username, [])
        if len(entries) >= self.per_person:
            return False
        entries.append({"note": str(note).strip()[: self.max_note_chars], "at": int(now)})
        self._write_map(group_key, data)
        return True

    def forget(self, group_key: str, username: str) -> int:
        """Clear this person's notes and return how many were removed."""
        if not self._allowed(group_key) or not username:
            return 0
        data = self._read_map(group_key)
        count = len(data.get(username, []))
        if count:
            data[username] = []
            self._write_map(group_key, data)
        return count


def midnight(now: float | None = None) -> float:
    """Local midnight of the day `now` falls in (default: today)."""
    lt = time.localtime(time.time() if now is None else now)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))


def transcript(messages: list, name_of: Callable[[str], str], since: float | None = None) -> str:
    """Recent text messages as 'HH:MM name: text' lines, oldest first.

    Only public text sent by other people is included: no pictures/app rows,
    nothing the bot itself sent. `messages` is MessageReader.tail's newest-first
    list; every output line is capped at 110 characters.

    `since` bounds the record in time, not in rows (user call 2026-12-17: a
    summary of the group is about TODAY). The last N rows of a quiet room
    reach back days, and with no time on a line nothing told the model that
    the GPT promo it was summarizing was yesterday's — so a row older than
    `since` is left out, and every line that stays carries its own time.
    """
    from .bot import split_group_sender  # local import: bot.py imports this module

    lines: list[str] = []
    for m in reversed(messages):
        if getattr(m, "type", None) != 1 or getattr(m, "is_me", False):
            continue
        at = float(getattr(m, "create_time", 0) or 0)
        if since is not None and at < since:
            continue
        body, shown = split_group_sender(str(getattr(m, "content", "") or ""))
        text = " ".join(body.split())
        if not text:
            continue
        username = str(getattr(m, "sender_username", "") or "")
        name = name_of(username) if username else ""
        name = name or shown or username or "?"
        when = time.strftime("%H:%M ", time.localtime(at)) if at else ""
        lines.append(f"{when}{name}: {text}"[:110])
    return "\n".join(lines)
