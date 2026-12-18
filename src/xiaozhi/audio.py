"""Speech and 'singing' audio (TTS output; delivered as native voice messages
via voiceinput.VoiceInput hold-to-talk — no more mp3 file sends)."""
from __future__ import annotations

import asyncio
import pathlib
import subprocess
import time

import edge_tts

from .config import BOT_HOME, Settings


class AudioError(RuntimeError):
    pass


class Audio:
    def __init__(self, settings: Settings) -> None:
        cfg = settings.section("audio")
        self.voice = cfg.get("voice", "zh-CN-XiaoxiaoNeural")
        self.max_seconds = float(cfg.get("max_seconds", 45))
        self.out_dir = pathlib.Path(cfg.get("out_dir", str(BOT_HOME / "out")))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Speech pacing: default edge-tts pace reads a touch stiff for chat;
        # a small nudge makes it sound more like talking (AI 味 feedback).
        self.rate = str(cfg.get("voice_rate", "+8%"))

    def _path(self, prefix: str) -> pathlib.Path:
        return self.out_dir / f"{prefix}-{int(time.time())}.mp3"

    def duration(self, path: pathlib.Path) -> float:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        return float(out or 0)

    async def _synth(self, text: str, path: pathlib.Path, rate: str, pitch: str) -> None:
        await edge_tts.Communicate(text, self.voice, rate=rate, pitch=pitch).save(str(path))

    def _tts(self, text: str, prefix: str, rate: str = "+0%", pitch: str = "+0Hz") -> pathlib.Path:
        path = self._path(prefix)
        try:
            asyncio.run(self._synth(text, path, rate, pitch))
        except Exception as e:  # network or service failure
            raise AudioError(f"TTS failed: {e}") from e
        if not path.exists() or path.stat().st_size < 1000:
            raise AudioError("TTS produced no audio")
        if self.duration(path) > self.max_seconds:
            raise AudioError("audio too long")
        return path

    def speech(self, text: str) -> pathlib.Path:
        return self._tts(text, "voice", rate=self.rate)

    def song(self, lyrics: str) -> pathlib.Path:
        """Sung-style rendering: slower, higher-pitched TTS of the lyrics.

        This is stylised speech, not real singing. A real singing-voice provider can be
        swapped in here without touching the rest of the bot.
        """
        return self._tts(lyrics, "song", rate="-18%", pitch="+8Hz")

    def sing_song(self, name: str) -> pathlib.Path:
        """Really sing a built-in track (melody.py) through the WORLD pipeline.
        Returns a wav (what VoiceInput wants); raises AudioError for an
        unknown track so the caller can fall back to a spoken reply."""
        from .melody import find_song

        track = find_song(name)
        if track is None:
            raise AudioError(f"no melody for {name!r}")
        from .sing import sing

        out = self.out_dir / f"song-{track.name}-{int(time.time())}.wav"
        # singing stays on Xiaoyi: the pipeline's voicing thresholds are tuned
        # to her per-char takes, and a slightly sweeter sung timbre beside the
        # spoken voice is natural anyway
        sing(track.notes, track.bpm, out, voice="zh-CN-XiaoyiNeural")
        if self.duration(out) > self.max_seconds:
            raise AudioError("song too long")
        return out
