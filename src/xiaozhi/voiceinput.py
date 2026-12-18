"""Native voice messages via WeChat's click-to-record input.

Route (verified live end to end twice on 2026-12-12 17:59, db rows
voicelength=60000/4060): WeChat is launched with
PULSE_SOURCE=wxbot_voice.monitor (deploy/start-isolated.sh and
tools/capture_passphrase.py), so the RecordStream it opens when recording
starts binds to our null-sink's monitor from birth:

    click toolbar horn   -> recording starts; a wechat RecordStream appears
                            on wxbot_voice.monitor within ~10 ms
    paplay tts.wav       -> audio flows through the monitor into the capture
        -d wxbot_voice
    click green circle   -> the voice message leaves with a wall-clock length

Nothing global is touched (no default-source switching, the user's desktop
keeps its real devices). WeChat reads PULSE_SOURCE once, at birth: one that
was started without it records from the real microphone, so every voice
message is cancelled at the horn. launch_problem() says so before the first
click instead of after the first dropped reply.
The gray X circle cancels a running recording.
Escape is never keyed: on this tray-less display it raises the logout
dialog. WeChat caps recordings at 60 s and shows a frozen timer; we keep
audio under that with a margin and always finish well before the cap.
A whole song runs past any one message, so it leaves as several voice
messages cut at the song's quietest moments near every PART_TARGET seconds
(user call 2026-12-14: 一律唱整首, delivered in parts).
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np

from .actuator import Actuator, ActuatorError
from .layout import Layout

log = logging.getLogger("voiceinput")

SINK = "wxbot_voice"
MONITOR = SINK + ".monitor"
# WeChat voice messages cap at 60 s; leave a margin for lead/tail/clicks.
MAX_SECONDS = 55.0
# A song longer than one message is cut at the quietest moment near every
# PART_TARGET seconds: a pause between lines, never mid-word. No part may
# run past MAX_SECONDS (lead and tail sit inside the recording too), and none
# is cut shorter than PART_MIN unless the song's tail is what is left.
PART_TARGET = 50.0
PART_MAX = 53.0
PART_MIN = 35.0
PART_HUNT = 3.0    # seconds on either side of the target searched for quiet
PART_GAP = 1.0     # between two parts: one message settles, the next begins
LEAD_SILENCE = 0.3   # capture stream settles after the click
TAIL_SILENCE = 0.35  # do not clip the last word on send
STREAM_TIMEOUT = 3.0
# WeChat send-button green ~ #07c160, matched loosely to survive antialiasing.
_GREEN = (7, 193, 96)
_GREEN_TOL = 60
_GREEN_MIN_PX = 80
PROC = Path("/proc")


class VoiceInputError(RuntimeError):
    pass


def wechat_environ(display: str, proc: Path | None = None) -> list[dict[str, str]]:
    """Parsed environ of each WeChat process on our display. The user's own
    WeChat (another display) is never looked at."""
    proc = proc or PROC
    out = subprocess.run(["pgrep", "-x", "wechat"], capture_output=True, text=True, timeout=10)
    found = []
    for pid in out.stdout.split():
        try:
            raw = (proc / pid / "environ").read_bytes()
        except OSError:  # gone already, or not ours to read
            continue
        env = dict(item.split("=", 1) for item in raw.decode(errors="replace").split("\0") if "=" in item)
        if env.get("DISPLAY") == display:
            found.append(env)
    return found


class VoiceInput:
    def __init__(self, actuator: Actuator, tmp_dir: Path | str,
                 sink: str = SINK) -> None:
        self.act = actuator
        self.tmp = Path(tmp_dir)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.sink = sink
        self.monitor = f"{sink}.monitor"
        self._sink_loaded = False

    # ---- pulseaudio plumbing (nothing global: our modules only) -----------
    def _pactl(self, *args: str) -> str:
        out = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            raise VoiceInputError(f"pactl {' '.join(args)} failed: {out.stderr.strip()}")
        return out.stdout

    def ensure_sink(self) -> None:
        """Create the null-sink once per process. It must exist BEFORE WeChat
        opens its RecordStream: PULSE_SOURCE points at its monitor, and a
        missing source would make the capture fall back to the real mic."""
        if self._sink_loaded:
            return
        loaded = self._pactl("list", "short", "sinks")
        if self.sink not in loaded:
            self._pactl("load-module", "module-null-sink", f"sink_name={self.sink}",
                        f"sink_properties=device.description={self.sink}")
        if self.monitor not in self._pactl("list", "short", "sources"):
            raise VoiceInputError(f"{self.monitor} missing after loading {self.sink}")
        self._sink_loaded = True

    def launch_problem(self) -> str | None:
        """Why no voice message can leave, known without clicking anything;
        None when nothing is wrong or no WeChat is up on our display yet."""
        for env in wechat_environ(self.act.display):
            if env.get("PULSE_SOURCE") != self.monitor:
                return (f"wechat on display {self.act.display} was started without "
                        f"PULSE_SOURCE={self.monitor} (it has {env.get('PULSE_SOURCE')!r}): "
                        "it records from the real microphone, so every voice message "
                        "will be dropped. Restart it with deploy/start-isolated.sh.")
        return None

    def _monitor_index(self) -> int:
        for s in json.loads(self._pactl("-f", "json", "list", "sources")):
            if s.get("name") == self.monitor:
                return int(s["index"])
        raise VoiceInputError(f"{self.monitor} not found in pulse sources")

    def _record_streams(self) -> list[dict]:
        """WeChat-owned source-outputs only (a remap-source module also shows
        up here with no application binary and must not be confused with a
        capture)."""
        out = [s for s in json.loads(self._pactl("-f", "json", "list", "source-outputs"))
               if s.get("properties", {}).get("application.process.binary", "").lower()
               in {"wechat", "weixin"}]
        return out

    def _await_stream(self) -> int:
        """Recording must open a stream on our monitor, else abort."""
        deadline = time.monotonic() + STREAM_TIMEOUT
        while time.monotonic() < deadline:
            streams = self._record_streams()
            if len(streams) > 1:
                raise VoiceInputError(f"ambiguous wechat capture streams: {streams}")
            if streams:
                s = streams[0]
                if int(s.get("source", -1)) != self._monitor_index():
                    raise VoiceInputError(
                        f"capture bound to source {s.get('source')}, not {self.monitor}: "
                        f"wechat was started without PULSE_SOURCE={self.monitor}; "
                        "restart it with deploy/start-isolated.sh")
                return int(s["index"])
            time.sleep(0.05)
        raise VoiceInputError("no wechat capture stream appeared after clicking the horn")

    # ---- audio prep ----------------------------------------------------------
    def to_wav(self, mp3: Path | str) -> Path:
        """paplay takes wav/opus, not mp3. Mono 48 kHz matches the monitor the
        capture reads. The wav is scratch under the bot home (chat content
        must not linger in /tmp)."""
        mp3 = Path(mp3)
        wav = self.tmp / (mp3.stem + ".wav")
        # An input that already IS the output path (sing renders straight into
        # tmp/*.wav) cannot be converted in place; ffmpeg would refuse. Route
        # it through a sibling scratch name instead.
        dest = (mp3.parent / (mp3.stem + ".conv.wav")
                if mp3.suffix.lower() == ".wav" and mp3.resolve() == wav.resolve()
                else wav)
        out = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(mp3),
             "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dest)],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode != 0 or not dest.exists():
            raise VoiceInputError(f"wav conversion failed: {out.stderr.strip()}")
        return dest

    def _duration(self, wav: Path) -> float:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(wav)],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        return float(out or 0)

    # ---- WeChat UI ------------------------------------------------------------
    def _recording_ui_up(self, lay: Layout) -> bool:
        """The green send circle is the recording toolbar's signature; refuse
        to click blind when it is not there (a missing toolbar is not
        permission to click the normal text Send button)."""
        frame = self.act.snap()
        reg = lay.voice_send_region
        crop = np.asarray(frame.crop(reg), dtype=np.int16)
        hit = ((np.abs(crop[:, :, 0] - _GREEN[0]) < _GREEN_TOL)
               & (np.abs(crop[:, :, 1] - _GREEN[1]) < _GREEN_TOL)
               & (np.abs(crop[:, :, 2] - _GREEN[2]) < _GREEN_TOL))
        return int(hit.sum()) >= _GREEN_MIN_PX

    def _abort(self, lay: Layout, why: str) -> None:
        """Cancel the running recording without sending. Best effort: the X
        sits in the input row, so a click cannot leave the chat window."""
        log.warning("aborting voice recording: %s", why)
        try:
            self.act.snap_debug("voice-abort")
            self.act.click(*lay.voice_cancel_button)
            time.sleep(0.8)
            self.act.snap_debug("voice-aborted")
        except Exception as e:  # cleanup must never mask the real error
            log.error("cancel click failed: %s", e)

    def _play_into_sink(self, wav: Path, seconds: float) -> None:
        out = subprocess.run(
            ["paplay", "--device", self.sink, "--latency-msec=50", str(wav)],
            capture_output=True, text=True, timeout=int(seconds + 10),
        )
        if out.returncode != 0:
            raise VoiceInputError(f"paplay failed: {out.stderr.strip()}")

    # ---- one voice message ----------------------------------------------------
    def _record_and_send(self, wav: Path, seconds: float) -> None:
        """Record `wav` live into the open chat and send it as one native
        voice message. Cancels the recording (gray X, never Escape) on any
        failure."""
        self.ensure_sink()
        lay = self.act.layout()
        if self._record_streams():
            # a stale recording would swallow the horn click (it toggles
            # nothing while already recording); cancel it first
            self._abort(lay, "stale wechat capture before speak")
            if self._record_streams():
                raise VoiceInputError("a wechat capture is already running and would not stop")
        self.act.snap_debug("before-voice")
        try:
            self.act.click(*lay.voice_horn_button)
            self._await_stream()
            time.sleep(LEAD_SILENCE)
            self._play_into_sink(wav, seconds)
            time.sleep(TAIL_SILENCE)
            if not self._recording_ui_up(lay):
                raise VoiceInputError("recording toolbar (green send) vanished before send")
            self.act.click(*lay.voice_send_button)
        except (VoiceInputError, ActuatorError) as e:
            self._abort(lay, str(e))
            raise
        time.sleep(1.0)  # let the send settle (bubble render, db write)
        self.act.snap_debug("after-voice-send")

    def speak(self, mp3: Path | str) -> None:
        """Send `mp3` as one native voice message in the OPEN chat."""
        wav = self.to_wav(mp3)
        seconds = self._duration(wav)
        if seconds <= 0:
            raise VoiceInputError("empty audio")
        if seconds + LEAD_SILENCE + TAIL_SILENCE > MAX_SECONDS:
            raise VoiceInputError(f"audio {seconds:.1f}s too long for a voice message")
        self._record_and_send(wav, seconds)

    # ---- a whole song, in parts ----------------------------------------------
    def _energy_frames(self, wav: Path) -> np.ndarray:
        """The recording's loudness in 100 ms frames (16 kHz mono), for finding
        where it falls quiet."""
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(wav), "-f", "f32le",
             "-ac", "1", "-ar", "16000", "-"], capture_output=True, timeout=120,
        ).stdout
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        frame = 1600
        n = len(x) // frame
        if n < 1:
            raise VoiceInputError("audio too short to split")
        return np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)

    @staticmethod
    def part_cuts(rms: np.ndarray) -> list[float]:
        """Where a long recording splits, in seconds: the quietest frame near
        every PART_TARGET seconds, each part no longer than PART_MAX and no
        shorter than PART_MIN. `rms` is one frame per 100 ms."""
        total = len(rms) / 10.0
        cuts, cursor = [], 0.0
        while total - cursor > PART_MAX:
            lo = max(cursor + PART_TARGET - PART_HUNT, cursor + PART_MIN)
            hi = min(cursor + PART_TARGET + PART_HUNT, cursor + PART_MAX)
            if hi <= lo:
                cut = cursor + PART_MAX
            else:
                a, b = int(lo * 10), int(hi * 10)
                cut = (a + int(np.argmin(rms[a:b]))) / 10.0
            cuts.append(round(cut, 2))
            cursor = cut
        return cuts

    def _write_part(self, wav: Path, start: float, end: float, out: Path) -> Path:
        fade = 0.02  # a hard cut can pop; a whisper of fade cannot be heard
        done = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, start):.3f}",
             "-t", f"{end - start:.3f}", "-i", str(wav),
             "-af", f"afade=t=in:st=0:d={fade},"
                    f"afade=t=out:st={max(0.0, end - start - fade):.3f}:d={fade}",
             "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(out)],
            capture_output=True, text=True, timeout=60)
        if done.returncode != 0 or not out.exists():
            raise VoiceInputError(f"part cut failed: {done.stderr.strip()}")
        return out

    def split_parts(self, wav: Path, seconds: float) -> list[Path]:
        """The recording as song-length voice messages, cut where it is
        quietest."""
        cuts = self.part_cuts(self._energy_frames(wav))
        bounds = [0.0, *cuts, seconds]
        return [self._write_part(wav, a, b, self.tmp / f"{wav.stem}.p{i:02d}.wav")
                for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]

    def deliver(self, mp3: Path | str) -> None:
        """Send audio as native voice messages in the OPEN chat: one message
        when it fits, a whole song in parts when it does not. A part that
        fails is tried once more; one that fails after earlier parts have
        already left is hopeless — the delivery stops there rather than send
        the whole song twice."""
        wav = self.to_wav(mp3)
        seconds = self._duration(wav)
        if seconds <= 0:
            raise VoiceInputError("empty audio")
        if seconds + LEAD_SILENCE + TAIL_SILENCE <= MAX_SECONDS:
            self._record_and_send(wav, seconds)
            return
        rms = self._energy_frames(wav)
        cuts = self.part_cuts(rms)
        parts = self.split_parts(wav, seconds)
        log.info("song of %.0fs leaves as %d voice messages, cut at %s",
                 seconds, len(parts), ", ".join(f"{c:.0f}s" for c in cuts) or "one")
        try:
            for i, part in enumerate(parts):
                span = self._duration(part)
                for attempt in (1, 2):
                    try:
                        self._record_and_send(part, span)
                        break
                    except (VoiceInputError, ActuatorError) as e:
                        if attempt == 2:
                            if i:
                                e.hopeless = True  # earlier parts are out already
                            raise
                        log.warning("part %d/%d failed (%s); trying it once more",
                                    i + 1, len(parts), e)
                        time.sleep(1.0)
                time.sleep(PART_GAP)
        finally:
            for part in parts:
                part.unlink(missing_ok=True)
