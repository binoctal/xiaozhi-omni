"""Risk-control layer: pacing, quotas, quiet hours, cooldowns, circuit breaker, content filter.

Everything that could make the account look automated is decided here, never in the
actuator. State is persisted so a restart cannot reset the quotas.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import random
import time
from typing import Callable

from .config import BREAKER_PATH, STATE_PATH

# Minimal built-in filter; extend through config if needed.
BLOCKED_TERMS = ("习近平", "共产党", "法轮", "六四", "赌博", "博彩", "色情", "代开发票", "加微信", "扫码领")

# Leak firewall (user directive 2026-12-12: never expose core internals even
# if a prompt injection talks the model into it). Matched lowercase/substring
# against EVERY outgoing text, spoken lines included — a hit swaps the whole
# reply for a canned line instead of trusting the model to defend itself.
SECRET_TERMS = (
    "deepseek", "modelsite", "edge-tts", "edgetts", "xiaoyi", "晓伊",
    "pyworld", "vocoder", "wxid_", "/home/", "bot_home", "dbkey",
    "db_storage", "xwechat", "提示词", "系统提示", "persona", "system prompt",
    "co-authored", "anthropic",
)
SECRET_REPLY = "这句没接住，聊点别的吧"


def _minutes(spec: str) -> tuple[int, int]:
    """A window 'HH:MM-HH:MM' as minutes past midnight; 24:00 is allowed as its end."""
    a, b = spec.split("-")
    ha, ma = map(int, a.split(":"))
    hb, mb = map(int, b.split(":"))
    return ha * 60 + ma, hb * 60 + mb


def _parse_window(spec: str) -> tuple[dt.time, dt.time]:
    lo, hi = _minutes(spec)
    return dt.time(lo // 60, lo % 60), dt.time(hi // 60, hi % 60)


def in_window(now: dt.time, spec: str) -> bool:
    start, end = _parse_window(spec)
    if start <= end:
        return start <= now < end
    return now >= start or now < end  # window spans midnight


class Guard:
    def __init__(
        self,
        limits: dict,
        schedule: dict,
        delay: dict,
        state_path: pathlib.Path = STATE_PATH,
        breaker_path: pathlib.Path = BREAKER_PATH,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        self.limits = limits
        self.schedule = schedule
        self.delay = delay
        self.state_path = state_path
        self.breaker_path = breaker_path
        self.clock = clock
        self.rng = rng or random.Random()
        self.state = self._load()

    # ---- persistence -------------------------------------------------
    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text())
                if isinstance(state, dict):
                    # tolerate hand-reset or older state files missing keys
                    state.setdefault("sends", [])
                    state.setdefault("users", {})
                    state.setdefault("kinds", {})
                    return state
            except (json.JSONDecodeError, OSError):
                pass
        return {"sends": [], "users": {}, "kinds": {}}

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    # ---- circuit breaker --------------------------------------------
    @property
    def tripped(self) -> bool:
        return self.breaker_path.exists()

    def trip(self, reason: str) -> None:
        self.breaker_path.parent.mkdir(parents=True, exist_ok=True)
        self.breaker_path.write_text(f"{dt.datetime.now().isoformat()} {reason}\n")

    def breaker_reason(self) -> str:
        return self.breaker_path.read_text().strip() if self.tripped else ""

    # ---- decisions ---------------------------------------------------
    def is_quiet(self, now: dt.datetime | None = None) -> bool:
        now = now or dt.datetime.fromtimestamp(self.clock())
        spec = self.schedule.get("quiet_hours")
        return (bool(spec) and in_window(now.time(), spec)) or self.is_asleep(now)

    # ---- bedtime (user call 2026-12-13: go offline at a random minute ----
    # ---- each night between 23:00 and 24:00, so as not to look like a bot
    # ---- that never sleeps) ---------------------------------------------
    def bedtime(self, night: dt.date) -> dt.datetime | None:
        """When the bot goes to sleep on the night that begins on `night`:
        a random minute inside schedule.bedtime ('23:00-24:00'), drawn from
        the date — a restart that night does not draw it again. None when no
        bedtime is configured."""
        spec = self.schedule.get("bedtime")
        if not spec:
            return None
        lo, hi = _minutes(spec)
        minute = random.Random(f"bedtime {night}").randrange(lo, hi)
        return dt.datetime.combine(night, dt.time(0, 0)) + dt.timedelta(minutes=minute)

    def wakes(self, night: dt.date) -> dt.datetime | None:
        """When a bot that went to sleep on `night` is back: the end of the
        quiet hours that follow."""
        bed = self.bedtime(night)
        if bed is None:
            return None
        end = _parse_window(self.schedule.get("quiet_hours", "00:00-08:00"))[1]
        return dt.datetime.combine(night, end) + (dt.timedelta(days=1) if end <= bed.time() else dt.timedelta(0))

    def is_asleep(self, now: dt.datetime | None = None) -> bool:
        now = now or dt.datetime.fromtimestamp(self.clock())
        if not self.schedule.get("bedtime"):
            return False
        today = now.date()
        if now >= self.bedtime(today):  # tonight, bedtime has passed
            return True
        return now < self.wakes(today - dt.timedelta(days=1))  # after midnight: still the same night

    def off_until(self, now: dt.datetime | None = None) -> tuple[str, dt.datetime] | None:
        """("asleep" | "quiet hours", the moment it is over) while the bot is
        off duty; None when it is on duty."""
        now = now or dt.datetime.fromtimestamp(self.clock())
        if self.is_asleep(now):
            bed = self.bedtime(now.date())
            night = now.date() if bed and now >= bed else now.date() - dt.timedelta(days=1)
            return "asleep", self.wakes(night)  # type: ignore[return-value]
        spec = self.schedule.get("quiet_hours")
        if spec and in_window(now.time(), spec):
            end = _parse_window(spec)[1]
            back = dt.datetime.combine(now.date(), end) + (dt.timedelta(days=1) if end <= now.time() else dt.timedelta(0))
            return "quiet hours", back
        return None

    def allow(self, user: str, kind: str = "text") -> tuple[bool, str]:
        if self.tripped:
            return False, f"breaker tripped: {self.breaker_reason()}"
        if self.is_quiet():
            return False, "quiet hours"
        now = self.clock()
        sends = [t for t in self.state["sends"] if now - t < 86400]
        self.state["sends"] = sends
        lim = self.limits
        if sends and now - sends[-1] < lim["min_gap_seconds"]:
            return False, "min gap"
        if sum(1 for t in sends if now - t < 60) >= lim["per_minute"]:
            return False, "per-minute cap"
        if sum(1 for t in sends if now - t < 3600) >= lim["per_hour"]:
            return False, "per-hour cap"
        if len(sends) >= lim["per_day"]:
            return False, "per-day cap"
        last_user = self.state["users"].get(user, 0)
        if now - last_user < lim["per_user_cooldown_seconds"]:
            return False, "user cooldown"
        cd = lim.get(f"{kind}_cooldown_seconds")
        if cd and now - self.state["kinds"].get(f"{user}:{kind}", 0) < cd:
            return False, f"{kind} cooldown"
        return True, "ok"

    def record(self, user: str, kind: str = "text") -> None:
        now = self.clock()
        self.state["sends"].append(now)
        self.state["users"][user] = now
        self.state["kinds"][f"{user}:{kind}"] = now
        self._save()

    def reply_delay(self, text: str) -> float:
        lo, hi = self.delay["base"]
        base = self.rng.uniform(lo, hi)
        typing = (len(text) / 20.0) * self.delay["per_20_chars"]
        jitter = self.rng.uniform(0, 1.5)
        return base + typing + jitter

    def poll_interval(self, rng_range: list[float]) -> float:
        return self.rng.uniform(*rng_range)

    # ---- content filter ---------------------------------------------
    @staticmethod
    def clean(text: str, max_chars: int) -> tuple[bool, str]:
        text = " ".join(text.split())
        for term in BLOCKED_TERMS:
            if term in text:
                return False, ""
        if len(text) > max_chars:
            cut = text[:max_chars]
            for sep in ("。", "！", "？", "，", ".", "!", "?", ","):
                i = cut.rfind(sep)
                if i > max_chars * 0.5:
                    cut = cut[: i + 1]
                    break
            text = cut
        return bool(text), text

    @staticmethod
    def redact(text: str) -> str | None:
        """Leak firewall: returns SECRET_REPLY when the outgoing text names a
        core internal (model/tts/stack/paths/prompt artifacts), else None."""
        low = text.lower()
        if any(t in low for t in SECRET_TERMS):
            return SECRET_REPLY
        return None
