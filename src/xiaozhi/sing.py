"""Real singing: per-character analysis for exact alignment, parameter-domain
splicing for seamlessness (Xiaoyi's timbre is preserved — only pitch and
timing move).

Why this shape: analyzing the whole phrase at once sounds natural but the
syllable nuclei merge in connected speech (14 chars -> 10 voiced runs for the
test line), so F0 lands on the wrong syllable and notes go audibly flat.
Synthesizing per character keeps every nucleus exactly located, but splicing
audio clips clicks and timbre jumps. The fix is both:

  per-char edge-tts -> per-char WORLD analysis (exact nucleus location)
  -> remap each char onto its note (consonant compressed, nucleus stretched)
  -> splice the SPECTRAL parameters (sp/ap) with a short crossfade, never the
     waveforms -> write one continuous singer F0 contour (onset glides,
     declination, delayed vibrato, preparation slides) -> ONE synthesize().

The single resynthesis means no phase discontinuity anywhere; the crossfaded
spectra glide across syllable seams like one voice.
"""
from __future__ import annotations

import asyncio
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyworld

from .config import Settings

FRAME_PERIOD = 5.0  # ms
SAMPLE_RATE = 48000
SPLICE_FADE_FRAMES = 8  # 40 ms: formant tracks need this long to read as legato
# a 15 ms seam cut the spectra between syllables and the take buzzed like a
# vocoder demo (live feedback 2026-12-12: "有点机器声音")


@dataclass
class Note:
    char: str          # one Chinese character (one syllable)
    midi: int          # MIDI note number (69 = A4)
    beats: float       # note length in beats
    slide_to: int | None = None  # unused by the contour (kept for callers)


def midi_to_hz(m: int) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _tts_char(char: str, voice: str, tmp: Path) -> Path:
    """One-character wav via edge-tts; 48k mono s16."""
    mp3 = tmp / f"c-{ord(char)}.mp3"
    wav = tmp / f"c-{ord(char)}.wav"

    async def run() -> None:
        import edge_tts
        await edge_tts.Communicate(char, voice, rate="-10%").save(str(mp3))

    asyncio.run(run())
    if not mp3.exists():
        raise RuntimeError(f"tts produced nothing for {char!r}")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3),
         "-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16", str(wav)],
        check=True, capture_output=True,
    )
    return wav


def _read_wav(path: Path) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "s16le",
         "-ar", str(SAMPLE_RATE), "-ac", "1", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float64) / 32768.0


def _resample_1d(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr.astype(np.float64)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(arr)), arr)


def _resample_2d(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr.astype(np.float64)
    out = np.empty((n, arr.shape[1]))
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, n)
    for col in range(arr.shape[1]):
        out[:, col] = np.interp(x_new, x_old, arr[:, col])
    return out


def _analyze(char: str, voice: str, tmp: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wav = _read_wav(_tts_char(char, voice, tmp))
    f0, t = pyworld.dio(wav, SAMPLE_RATE, f0_floor=71.0, f0_ceil=800.0,
                        frame_period=FRAME_PERIOD)
    f0 = pyworld.stonemask(wav, f0, t, SAMPLE_RATE)
    sp = pyworld.cheaptrick(wav, f0, t, SAMPLE_RATE)
    ap = pyworld.d4c(wav, f0, t, SAMPLE_RATE)
    return f0, sp, ap


def _nucleus(f0: np.ndarray) -> tuple[int, int]:
    """Frame range of the syllable nucleus: the longest voiced run."""
    best, start = (0, 0), None
    for i, v in enumerate(list(f0) + [0]):
        if v > 0 and start is None:
            start = i
        elif v <= 0 and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best == (0, 0):  # fully unvoiced take (e.g. 'shi' read dry): whole char
        return 0, len(f0)
    return best


def _contour(prev_hz: float, note: int, nf: int, next_hz: float | None,
             rng: random.Random) -> np.ndarray:
    """F0 for one note's nucleus: onset glide in, slight declination, delayed
    vibrato when held, preparation slide out. Vibrato rate/phase and a ±2-cent
    detune are jittered per note: a perfectly regular 5.2 Hz sweep on every
    syllable was itself a machine-tell (live feedback 2026-12-12)."""
    base = midi_to_hz(note) * (1.0 + rng.uniform(-0.0012, 0.0012))
    f0 = np.full(nf, base)
    on = max(int(nf * 0.15), 2)
    start = prev_hz if prev_hz > 0 else base * 0.96
    f0[:on] = np.linspace(start, base, on)
    if next_hz is not None and abs(12 * np.log2(next_hz / base)) >= 2:
        off = max(int(nf * 0.10), 2)
        f0[-off:] = np.linspace(base, next_hz * 0.97, off)
    f0 *= np.linspace(1.0, 0.997, nf)
    hold_s = nf * FRAME_PERIOD / 1000.0
    if hold_s >= 0.40:
        vib_start = nf // 2
        m = nf - vib_start
        depth = 0.005 * np.linspace(0, 1, m)
        vib_hz = rng.uniform(4.8, 5.6)
        phase = rng.uniform(0.0, 2 * np.pi) \
            + np.arange(m) * FRAME_PERIOD / 1000.0 * 2 * np.pi * vib_hz
        f0[vib_start:] *= 1.0 + depth * np.sin(phase)
    return f0


def _splice(arrs: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Concatenate frame matrices with a raised-cosine crossfade at each seam;
    spectra glide across syllable borders instead of cutting. Returns the
    joined matrix and each segment's start offset in it (the fade overlaps
    segments, so offsets differ from the naive cumulative sum)."""
    out = arrs[0]
    starts = [0]
    for a in arrs[1:]:
        base = len(out)
        f = min(SPLICE_FADE_FRAMES, len(out), len(a))
        if f:
            w = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f)))[:, None]  # 1→0
            out[-f:] = out[-f:] * w + a[:f] * (1.0 - w)
            out = np.vstack([out, a[f:]])
            starts.append(base - f)
        else:
            out = np.vstack([out, a])
            starts.append(base)
    return out, starts


def sing(notes: list[Note], bpm: float, out_wav: Path, voice: str,
         gap: float = 0.0) -> Path:
    """Render a sung phrase as one continuous take (48k mono s16 wav)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sing-", dir=str(out_wav.parent)))

    note_frames = [max(int(n.beats * 60.0 / bpm * 1000 / FRAME_PERIOD), 8)
                   for n in notes]

    sps, aps, masks = [], [], []
    for note, nf in zip(notes, note_frames):
        f0, sp, ap = _analyze(note.char, voice, tmp)
        ns, ne = _nucleus(f0)
        cons_src, nucl_src = ns, max(ne - ns, 1)
        cons_dst = min(int(cons_src * nf / max(cons_src + nucl_src, 1)),
                       max(nf // 4, 1)) if cons_src else 0
        nucl_dst = nf - cons_dst

        sps.append(np.vstack([
            _resample_2d(sp[:ns], cons_dst) if cons_dst else np.zeros((0, sp.shape[1])),
            _resample_2d(sp[ns:ne], nucl_dst),
        ]))
        aps.append(np.vstack([
            _resample_2d(ap[:ns], cons_dst) if cons_dst else np.zeros((0, ap.shape[1])),
            _resample_2d(ap[ns:ne], nucl_dst),
        ]))
        masks.append(np.concatenate([
            np.zeros(cons_dst, dtype=bool),
            _resample_1d((f0[ns:ne] > 0).astype(np.float64), nucl_dst) > 0.5,
        ]))
        # A take that reads as (almost) all unvoiced — 'shi' said dry has no
        # measurable nucleus — would come out as a whispered syllable
        # mid-song. Force a soft-voiced note: keep edges for the consonant,
        # damp aperiodicity so the vocoder buzzes instead of hissing.
        m = masks[-1]
        if m.mean() < 0.25:
            edge = max(len(m) // 7, 1)
            m[:] = False
            m[edge:len(m) - edge or None] = True
            if len(m) <= 2 * edge:
                m[:] = True
            aps[-1] = aps[-1] * 0.3

    sp_all, starts = _splice(sps)
    ap_all, _ = _splice(aps)

    f0_all = np.zeros(len(sp_all))
    prev_hz = 0.0
    rng = random.Random(sum(n.midi for n in notes) + len(notes))
    for k, note in enumerate(notes):
        m = masks[k]
        nucl_idx = np.where(m)[0]
        if not len(nucl_idx):
            continue
        v0, v1 = int(nucl_idx[0]), int(nucl_idx[-1]) + 1
        next_hz = (midi_to_hz(notes[k + 1].midi) if k + 1 < len(notes) else None)
        seg = _contour(prev_hz, note.midi, v1 - v0, next_hz, rng)
        f0_all[starts[k] + v0:starts[k] + v1] = seg
        prev_hz = midi_to_hz(note.midi)

    y = pyworld.synthesize(f0_all, sp_all, ap_all, SAMPLE_RATE, FRAME_PERIOD)

    edge = int(0.05 * SAMPLE_RATE)
    env = np.ones(len(y))
    env[:edge] = np.linspace(0, 1, edge)
    env[-edge:] = np.linspace(1, 0, edge)
    y = y * env

    # Bone-dry vocoder output reads as "machine voice": a light room tail
    # (two early reflections, fast decay) puts the voice in a space and hides
    # the remaining seam texture. Done in the same ffmpeg pass that writes wav.
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE),
         "-ac", "1", "-i", "-",
         "-af", "aecho=0.8:0.9:22|44:0.22|0.11",
         str(out_wav)],
        input=(np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes(),
        check=True, capture_output=True,
    )
    return out_wav


def default_voice(settings: Settings) -> str:
    return str(settings.section("audio").get("voice", "zh-CN-XiaoyiNeural"))
