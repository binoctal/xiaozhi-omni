"""VoiceInput orchestration with every external command stubbed: click-to-
record ordering, abort-on-failure via the cancel button, too-long audio
refusal, stream-binding checks."""
from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from xiaozhi import voiceinput
from xiaozhi.voiceinput import MAX_SECONDS, VoiceInput, VoiceInputError


class ScriptedVoice(VoiceInput):
    """Patches subprocess/pulse/plays with an ordered log; to_wav/_duration
    return fixed paths and lengths so no ffmpeg/ffprobe runs."""

    def __init__(self, seconds: float = 3.0, streams=((), [{"index": 42, "source": 28961}], [])):
        self.calls: list[str] = []
        self.seconds = seconds
        # what each _record_streams() poll returns, in order
        self.stream_frames = [list(f) for f in streams]
        act = MagicMock()
        lay = act.layout.return_value
        lay.voice_horn_button = (814, 634)
        lay.voice_cancel_button = (665, 629)
        lay.voice_send_button = (876, 630)
        lay.voice_send_region = (0, 0, 10, 10)
        act.snap.return_value = Image.new("RGB", (10, 10), (7, 193, 96))
        super().__init__(act, Path("/tmp/xiaozhi-voice-test"))

    def _pactl(self, *args):
        self.calls.append("pactl " + " ".join(args))
        # ensure_sink must see both our sink and its monitor as present
        return f"{self.sink} 28960 PipeWire\n{self.monitor} 28961 PipeWire\n"

    def to_wav(self, mp3):
        self.calls.append(f"to_wav {Path(mp3).name}")
        return Path("/tmp/xiaozhi-voice-test/tts.wav")

    def _duration(self, wav):
        return self.seconds

    def _record_streams(self):
        if self.stream_frames:
            return self.stream_frames.pop(0)
        return []

    def _monitor_index(self):
        return 28961

    def _play_into_sink(self, wav, seconds):
        self.calls.append(f"paplay {wav.name}")


def _wire(v: ScriptedVoice):
    clicks: list[tuple[int, int]] = []
    v.act.click = lambda x, y, **k: clicks.append((x, y))
    v.act.snap_debug = lambda tag: v.calls.append(f"snap {tag}")
    return clicks


def test_speak_clicks_horn_then_send_and_never_escapes():
    v = ScriptedVoice(streams=((), [{"index": 42, "source": 28961}]))
    clicks = _wire(v)
    v.speak("/tmp/x.mp3")
    order = v.calls
    # horn click -> stream bind -> audio -> green-check -> send click
    assert clicks[0] == (814, 634)
    assert order.index("paplay tts.wav") < order.index("snap after-voice-send")
    assert clicks[-1] == (876, 630)
    assert (665, 629) not in clicks  # no cancel on the happy path
    # nothing global was touched
    assert not any("set-default-source" in c for c in order)


def test_no_stream_after_horn_cancels_and_raises():
    v = ScriptedVoice(streams=((),))
    # keep polls empty forever
    v.stream_frames = [[]] * 50
    clicks = _wire(v)
    with pytest.raises(VoiceInputError, match="no wechat capture stream"):
        v.speak("/tmp/x.mp3")
    assert clicks[-1] == (665, 629)  # cancel was clicked
    assert (876, 630) not in clicks  # send never happened


def test_stream_on_wrong_source_cancels_and_raises():
    v = ScriptedVoice(streams=((),))

    def wrong():
        wrong.n = getattr(wrong, "n", 0) + 1
        return [] if wrong.n == 1 else [{"index": 42, "source": 52}]

    v._record_streams = wrong
    clicks = _wire(v)
    with pytest.raises(VoiceInputError, match="not wxbot_voice.monitor"):
        v.speak("/tmp/x.mp3")
    assert clicks[-1] == (665, 629)


def _proc_with(proc: Path, *environs: dict[str, str]) -> str:
    """A fake /proc holding one wechat process per environ; returns the pid list."""
    pids = []
    proc.mkdir()
    for env in environs:
        d = proc / str(100 + len(pids))
        d.mkdir()
        (d / "environ").write_bytes("".join(f"{k}={v}\0" for k, v in env.items()).encode())
        pids.append(d.name)
    return " ".join(pids)


def _seeing_wechat_pids(monkeypatch, pids: str) -> None:
    """pgrep answers `pids` (the only command the launch check runs)."""
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, f"{pids}\n", ""))


def _voice_on(display: str) -> VoiceInput:
    v = VoiceInput.__new__(VoiceInput)
    v.act = MagicMock()
    v.act.display = display
    v.monitor = "wxbot_voice.monitor"
    return v


def test_a_wechat_started_with_the_source_at_birth_is_fine(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    pids = _proc_with(proc, {"DISPLAY": ":99", "PULSE_SOURCE": "wxbot_voice.monitor"})
    monkeypatch.setattr(voiceinput, "PROC", proc)
    _seeing_wechat_pids(monkeypatch, pids)
    assert voiceinput.wechat_environ(":99") == [{"DISPLAY": ":99", "PULSE_SOURCE": "wxbot_voice.monitor"}]
    assert _voice_on(":99").launch_problem() is None


def test_a_wechat_started_without_the_source_is_named_before_anything_is_clicked(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    # first process is the user's own WeChat on another display
    pids = _proc_with(proc, {"DISPLAY": ":1", "PULSE_SOURCE": "other"}, {"DISPLAY": ":99"})
    monkeypatch.setattr(voiceinput, "PROC", proc)
    _seeing_wechat_pids(monkeypatch, pids)
    assert voiceinput.wechat_environ(":99") == [{"DISPLAY": ":99"}]  # not ours is not looked at
    why = _voice_on(":99").launch_problem()
    assert "started without PULSE_SOURCE=wxbot_voice.monitor" in why
    assert "deploy/start-isolated.sh" in why  # the way out, not only what is wrong

    # a wechat that went away between pgrep and the read is skipped, not fatal
    (proc / pids.split()[1] / "environ").unlink()
    assert _voice_on(":99").launch_problem() is None


def test_a_wechat_that_still_records_from_the_mic_is_refused_with_the_way_out():
    # first poll sees nothing running, the next one sees the capture on the mic
    frames = [[], [{"index": 42, "source": 53}]]
    v = ScriptedVoice(streams=((),))
    v._record_streams = lambda: frames.pop(0) if frames else [{"index": 42, "source": 53}]
    clicks = _wire(v)
    with pytest.raises(VoiceInputError, match="restart it with deploy/start-isolated.sh"):
        v.speak("/tmp/x.mp3")
    assert clicks[-1] == (665, 629)


def test_missing_green_button_cancels_instead_of_blind_send():
    v = ScriptedVoice()
    clicks = _wire(v)
    v.act.snap.return_value = Image.new("RGB", (10, 10), (240, 240, 240))
    with pytest.raises(VoiceInputError, match="green send"):
        v.speak("/tmp/x.mp3")
    assert clicks[-1] == (665, 629)
    assert (876, 630) not in clicks


def test_play_failure_cancels_and_raises():
    v = ScriptedVoice()
    clicks = _wire(v)

    def boom(wav, seconds):
        raise VoiceInputError("paplay failed")

    v._play_into_sink = boom
    with pytest.raises(VoiceInputError, match="paplay failed"):
        v.speak("/tmp/x.mp3")
    assert clicks[-1] == (665, 629)


def test_stale_recording_is_cancelled_before_starting():
    v = ScriptedVoice(streams=([{"index": 42, "source": 28961}], [],
                                [{"index": 43, "source": 28961}]))
    clicks = _wire(v)
    v.speak("/tmp/x.mp3")
    assert clicks[0] == (665, 629)  # cancel the stale one first
    assert clicks[1] == (814, 634)  # then the horn
    assert clicks[-1] == (876, 630)


def test_too_long_audio_refused_before_touching_audio_system():
    v = ScriptedVoice(seconds=MAX_SECONDS)
    with pytest.raises(VoiceInputError, match="too long"):
        v.speak("/tmp/x.mp3")
    assert all(not c.startswith("pactl") for c in v.calls)


def test_green_mask_matches_wechat_send_green():
    # the pixel predicate itself: brand green counts, background gray does not
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[2:6, 2:6] = (7, 193, 96)
    img = Image.fromarray(frame)
    crop = np.asarray(img.crop((0, 0, 10, 10)), dtype=np.int16)
    hit = ((np.abs(crop[:, :, 0] - 7) < 60) & (np.abs(crop[:, :, 1] - 193) < 60)
           & (np.abs(crop[:, :, 2] - 96) < 60))
    assert int(hit.sum()) >= 16


# ---------- a whole song leaves as several messages ----------

def test_parts_are_cut_where_the_song_goes_quiet():
    rms = np.ones(1200)          # 120 s, one frame per 100 ms
    rms[500] = rms[1010] = 0.01  # the quietest moments land at 50.0 s and 101.0 s
    assert VoiceInput.part_cuts(rms) == [50.0, 101.0]


def test_a_song_short_enough_for_one_message_is_not_cut():
    assert VoiceInput.part_cuts(np.ones(400)) == []


def test_a_wall_of_noise_still_cuts_within_the_limits():
    cuts = VoiceInput.part_cuts(np.ones(1200))
    # every part but the tail no longer than the cap and not absurdly short;
    # the tail is whatever the song had left
    bounds = [0.0, *cuts, 120.0]
    spans = [b - a for a, b in zip(bounds, bounds[1:])]
    assert all(voiceinput.PART_MIN <= s <= voiceinput.PART_MAX for s in spans[:-1])
    assert spans[-1] <= voiceinput.PART_MAX


def _song(v: ScriptedVoice, cuts: list[float], monkeypatch):
    """A recording of `seconds` that splits at `cuts`; no ffmpeg runs."""
    seconds = cuts[-1] + 10 if cuts else 40.0
    v.seconds = seconds
    v._energy_frames = lambda wav: np.ones(int(seconds * 10))
    made = [v.tmp / f"tts.p{i:02d}.wav" for i in range(len(cuts) + 1)]
    for p in made:
        p.write_bytes(b"part")
    v._write_part = lambda wav, a, b, out: out
    v.part_cuts = staticmethod(lambda rms: list(cuts))
    v.split_parts = lambda wav, total: made
    # every recording: the stale-check sees nothing, then the stream binds
    polls = {"n": 0}

    def streams():
        polls["n"] += 1
        return [] if polls["n"] % 2 else [{"index": 42, "source": 28961}]

    v._record_streams = streams
    monkeypatch.setattr(voiceinput.time, "sleep", lambda s: None)
    return made


def test_a_short_recording_leaves_as_one_message(tmp_path, monkeypatch):
    v = ScriptedVoice(seconds=12.0)
    clicks = _wire(v)
    monkeypatch.setattr(voiceinput.time, "sleep", lambda s: None)
    v.deliver("/tmp/x.mp3")
    assert [c for c in v.calls if c.startswith("paplay")] == ["paplay tts.wav"]
    assert clicks.count((814, 634)) == 1  # one recording, not a split


def test_a_whole_song_leaves_as_parts_cut_at_the_quiet(tmp_path, monkeypatch):
    v = ScriptedVoice()
    clicks = _wire(v)
    parts = _song(v, [50.0, 101.0], monkeypatch)
    v.deliver("/tmp/x.mp3")
    assert clicks.count((876, 630)) == 3  # every part sent, in order
    assert sum(c.startswith("paplay tts.p") for c in v.calls) == 3
    assert not any(p.exists() for p in parts)  # the pieces do not linger


def test_a_part_that_fails_once_is_tried_again(tmp_path, monkeypatch):
    v = ScriptedVoice()
    clicks = _wire(v)
    _song(v, [50.0, 101.0], monkeypatch)
    runs = []

    def flaky(wav, seconds):
        if wav.name.endswith("p01.wav") and len(runs) == 0:
            runs.append(1)
            raise VoiceInputError("green send button vanished")
        runs.append(1)

    v._play_into_sink = flaky
    v.deliver("/tmp/x.mp3")
    assert clicks.count((876, 630)) == 3  # the song still went out whole


def test_a_part_lost_after_others_left_is_hopeless_not_repeated(tmp_path, monkeypatch):
    v = ScriptedVoice()
    _wire(v)
    _song(v, [50.0, 101.0], monkeypatch)

    def boom(wav, seconds):
        if wav.name.endswith("p01.wav"):
            raise VoiceInputError("send failed")
        v.calls.append(f"paplay {wav.name}")

    v._play_into_sink = boom
    with pytest.raises(VoiceInputError) as e:
        v.deliver("/tmp/x.mp3")
    assert getattr(e.value, "hopeless", False) is True
    # the third part never went out after the second was lost
    assert not any(c.startswith("paplay") and "p02" in c for c in v.calls)


def test_a_first_part_lost_with_nothing_sent_is_not_hopeless(tmp_path, monkeypatch):
    v = ScriptedVoice()
    _wire(v)
    _song(v, [50.0, 101.0], monkeypatch)

    def boom(wav, seconds):
        raise VoiceInputError("send failed")

    v._play_into_sink = boom
    with pytest.raises(VoiceInputError) as e:
        v.deliver("/tmp/x.mp3")
    assert getattr(e.value, "hopeless", False) is False  # nothing left the chat yet
