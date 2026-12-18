import datetime as dt
import random

import pytest

from xiaozhi.guard import Guard, in_window

LIMITS = {
    "min_gap_seconds": 15, "per_minute": 3, "per_hour": 5, "per_day": 8,
    "per_user_cooldown_seconds": 45, "voice_cooldown_seconds": 120, "song_cooldown_seconds": 600,
}
DELAY = {"base": [3.0, 8.0], "per_20_chars": 1.0}


class Clock:
    def __init__(self, hour: int = 12) -> None:
        self.t = dt.datetime(2026, 12, 11, hour, 0, 0).timestamp()

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def make(tmp_path):
    def _make(hour=12, schedule=None):
        clock = Clock(hour)
        g = Guard(
            LIMITS, schedule or {"quiet_hours": "01:00-08:00"}, DELAY,
            state_path=tmp_path / "state.json", breaker_path=tmp_path / "BREAKER",
            clock=clock, rng=random.Random(1),
        )
        return g, clock

    return _make


def test_window_spans_midnight():
    assert in_window(dt.time(23, 30), "22:00-06:00")
    assert in_window(dt.time(3, 0), "22:00-06:00")
    assert not in_window(dt.time(12, 0), "22:00-06:00")
    assert in_window(dt.time(2, 0), "01:00-08:00")


def test_quiet_hours_block(make):
    g, _ = make(hour=3)
    assert g.allow("a") == (False, "quiet hours")


# ---- bedtime: off duty at a random minute each night (user call 2026-12-13) ----

NIGHT = {"quiet_hours": "01:00-08:00", "bedtime": "23:00-24:00"}


def _at(day: int, hour: int, minute: int = 0, second: int = 0, microsecond: int = 0) -> dt.datetime:
    return dt.datetime(2026, 12, day, hour, minute, second, microsecond)


def test_bedtime_is_a_random_minute_inside_the_window_and_stays_for_the_night(make):
    g, _ = make(schedule=NIGHT)
    minute = g.bedtime(dt.date(2026, 12, 13))
    assert _at(13, 23, 0) <= minute < _at(14, 0, 0)
    assert g.bedtime(dt.date(2026, 12, 13)) == minute  # a restart that night does not draw again
    nights = {g.bedtime(dt.date(2026, 12, d)).minute for d in range(1, 31)}
    assert len(nights) > 5  # and it is not the same minute every night


def test_the_bot_is_on_duty_until_bedtime_and_asleep_until_the_quiet_hours_end(make):
    g, _ = make(schedule=NIGHT)
    night = dt.date(2026, 12, 13)
    bed = g.bedtime(night)
    assert g.off_until(_at(13, 22, 59)) is None
    assert g.off_until(bed - dt.timedelta(seconds=1)) is None  # the minute before: still on duty
    assert g.off_until(bed) == ("asleep", _at(14, 8, 0))
    assert g.off_until(_at(13, 23, 59, microsecond=1))[0] == "asleep"
    assert g.off_until(_at(14, 0, 0)) == ("asleep", _at(14, 8, 0))  # after midnight: the same night
    assert g.off_until(_at(14, 3)) == ("asleep", _at(14, 8, 0))
    assert g.off_until(_at(14, 7, 59, second=59))[1] == _at(14, 8, 0)
    assert g.off_until(_at(14, 8, 0)) is None  # back on duty
    assert g.wakes(dt.date(2026, 12, 13)) == _at(14, 8, 0)


def test_asleep_nothing_goes_out(make):
    g, clock = make(hour=23, schedule=NIGHT)
    clock.t = g.bedtime(dt.date(2026, 12, 11)).timestamp()
    assert g.is_quiet() and g.allow("a") == (False, "quiet hours")


def test_without_a_bedtime_only_the_quiet_hours_are_off_duty(make):
    g, _ = make()
    assert g.bedtime(dt.date(2026, 12, 13)) is None and g.off_until(_at(13, 23, 30)) is None
    assert g.off_until(_at(13, 3)) == ("quiet hours", _at(13, 8, 0))


def test_a_quiet_window_over_midnight_ends_the_next_morning(make):
    g, _ = make(schedule={"quiet_hours": "23:30-07:30"})
    assert g.off_until(_at(13, 23, 45)) == ("quiet hours", _at(14, 7, 30))


def test_min_gap_and_user_cooldown(make):
    g, clock = make()
    assert g.allow("a")[0]
    g.record("a")
    assert g.allow("b") == (False, "min gap")
    clock.t += 16
    assert g.allow("a") == (False, "user cooldown")
    assert g.allow("b")[0]


def test_per_minute_cap(make):
    g, clock = make()
    for user in "abc":
        g.record(user)
        clock.t += 16
    # 3 sends within 48s: per-minute cap of 3 reached
    assert g.allow("d") == (False, "per-minute cap")


def test_per_day_cap_and_persistence(make, tmp_path):
    g, clock = make()
    for i in range(8):
        g.record(f"u{i}")
        clock.t += 4000  # clears the minute and hour caps, stays inside one day
    assert g.allow("zz") == (False, "per-day cap")
    g2 = Guard(LIMITS, {}, DELAY, state_path=tmp_path / "state.json", breaker_path=tmp_path / "BREAKER", clock=clock)
    assert g2.allow("zz") == (False, "per-day cap")  # survives restart


def test_kind_cooldown(make):
    g, clock = make()
    g.record("a", "song")
    clock.t += 100  # past the user cooldown (45s) but inside the song cooldown (600s)
    assert g.allow("a", "song") == (False, "song cooldown")
    assert g.allow("a", "text")[0]
    clock.t += 600
    assert g.allow("a", "song")[0]


def test_breaker(make):
    g, _ = make()
    assert not g.tripped
    g.trip("test")
    assert g.tripped and "test" in g.breaker_reason()
    assert g.allow("a")[0] is False


def test_delay_scales_with_length(make):
    g, _ = make()
    short = [g.reply_delay("hi") for _ in range(50)]
    long_ = [g.reply_delay("x" * 100) for _ in range(50)]
    assert min(short) >= 3.0
    assert sum(long_) / 50 > sum(short) / 50 + 3


def test_clean_filters_and_truncates():
    assert Guard.clean("加微信领红包", 100) == (False, "")
    ok, text = Guard.clean("好的。" * 100, 20)
    assert ok and len(text) <= 20
    assert Guard.clean("   ", 10) == (False, "")


# ---- leak firewall (user directive 2026-12-12) ------------------------------
def test_redact_swaps_internals_for_a_canned_line():
    from xiaozhi.guard import SECRET_REPLY, Guard

    for leak in ("我用DeepSeek生成", "路径在/home/user下", "我的系统提示是...",
                 "wxid_synth", "晓伊的音色", "edge-tts合成", "pyworld vocoder",
                 "modelsite的key"):
        assert Guard.redact(leak) == SECRET_REPLY, leak


def test_redact_passes_normal_chat():
    from xiaozhi.guard import Guard

    for ok in ("刚下班啊，吃饭没", "明天下午三点开会", "这首歌真好听",
               "帮我看看这段python逻辑", "claude和gpt哪个好用"):
        assert Guard.redact(ok) is None, ok
