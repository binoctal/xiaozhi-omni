"""DiffSinger ONNX singing synthesis: a plain-phoneme rhythmizer spreads the
phonemes of each note over its span, a dsvariance pair (linguistic encoder +
variance predictor) predicts frame-wise voicing/breathiness in dB, the qixuan
acoustic model (Muon1 sampler) turns tokens+durations+f0+those curves into a
mel, and an NSF-HiFiGAN vocoder makes the waveform.

The models count tokens in TWO DIFFERENT spaces and are mapped by name,
never by id: the rhythmizer indexes 3 reserved slots then plain opencpop
names; the qixuan table has 4 plain reserved names (AP/EP/GS/SP) plus
language-prefixed phonemes (zh/, en/, ja/). The acoustic model exposes 10
inputs — tokens, languages, durations, f0, breathiness, voicing, gender,
velocity, depth, steps — and no speedup. Units (verified against OpenUtau's
DiffSingerRenderer.cs): acoustic f0 in Hz, variance pitch in semitones
(MIDI scale), voicing/breathiness in dB clamped to [-96, 0] where 0 is
fully voiced / no breath.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import BOT_HOME

SAMPLE_RATE = 44100
HOP = 512
FRAME = HOP / SAMPLE_RATE
LANG_ZH = 3  # qixuan languages.json: en=1, ja=2, zh=3
RESERVED = {"AP", "EP", "GS", "SP"}  # plain names carry NO language: OpenUtau's
# PhonemeLanguage() returns "" for them and languageIds.GetValueOrDefault("", 0)
# yields 0 — silence must not be told it is Chinese (live 2026-12-15).
PEAK = 0.95


@dataclass
class SvsPaths:
    root: str = str(BOT_HOME / "diffsinger")
    dictionary: str = ("DiffSingerMiniEngine/assets/dictionaries/opencpop-strict.txt")
    rhythmizer: str = ("DiffSingerMiniEngine/assets/rhythmizer/"
                       "1214_opencpop_ds1000_fix_label.rhythmizer.onnx")
    acoustic: str = ("qixuan-unpacked/Qixuan_v2.7.0_DiffSinger_OpenUtau/"
                     "0101_qixuan_muon1_acoustic.qixuan.onnx")
    phonemes: str = ("qixuan-unpacked/Qixuan_v2.7.0_DiffSinger_OpenUtau/"
                     "0101_qixuan_muon1_acoustic.phonemes.json")
    linguistic: str = ("qixuan-unpacked/Qixuan_v2.7.0_DiffSinger_OpenUtau/dsvariance/"
                       "0102_qixuan_muon1_multivar.qixuan.linguistic.onnx")
    variance: str = ("qixuan-unpacked/Qixuan_v2.7.0_DiffSinger_OpenUtau/dsvariance/"
                     "0102_qixuan_muon1_multivar.qixuan.variance.onnx")
    vocoder: str = "pcvocoder/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx"

    def full(self, key: str) -> str:
        return str(Path(self.root) / getattr(self, key))


@dataclass
class AcousticControls:
    """Per-frame and sampler controls. voicing/breathiness are dB-scale
    fallbacks (0 dB = fully voiced / no breath) used only when variance
    prediction is off; the sampler pair is open to tuning by ear."""
    voicing: float = 1.0
    velocity: float = 1.0
    gender: float = 0.0
    breathiness: float = 0.0
    depth: float = 0.6  # dsconfig max_depth: OpenUtau clamps to this
    steps: int = 60
    variance: bool = True  # predict voicing/breathiness frame-wise (dsvariance)


# ---------- dictionary and token tables (pure) ----------

def load_dictionary(path: str) -> dict[str, list[str]]:
    """opencpop-strict.txt: `ni\tn i` per line -> {'ni': ['n', 'i']}."""
    rules = [ln.strip().split("\t") for ln in open(path, encoding="utf8")]
    return {r[0]: r[1].split() for r in rules if len(r) == 2}


def build_plain(dictionary: dict[str, list[str]]) -> list[str | None]:
    """The rhythmizer's name->token list: 3 reserved slots, then sorted names."""
    names = {"AP", "SP"} | {ph for seq in dictionary.values() for ph in seq}
    return [None] * 3 + sorted(names)


def vowels_of(dictionary: dict[str, list[str]]) -> set[str]:
    """A syllable's vowel: its second phoneme (first when it stands alone)."""
    out = {"AP", "SP"}
    for seq in dictionary.values():
        if seq and seq[0] not in ("AP", "SP"):
            out.add(seq[1] if len(seq) > 1 else seq[0])
    return out


# ---------- rhythm (pure; the ONNX call is injectable) ----------

def expand_notes(notes: list[dict], plain: list[str | None]):
    """Notes (server shape: key/duration/slur/phonemes) -> per-phoneme
    parallel arrays; a slur note reuses the previous syllable's vowel."""
    index = {n: i for i, n in enumerate(plain)}
    ph_seq: list[str] = []
    midi: list[int] = []
    mdur: list[float] = []
    slur: list[bool] = []
    last = "SP"
    for n in notes:
        if not n["slur"]:
            for ph in n["phonemes"]:
                ph_seq.append(ph)
                midi.append(n["key"])
                mdur.append(n["duration"])
                slur.append(False)
            last = n["phonemes"][-1]
        else:
            ph_seq.append(last)
            midi.append(n["key"])
            mdur.append(n["duration"])
            slur.append(True)
    toks = [index[p] for p in ph_seq]
    return toks, ph_seq, midi, mdur, slur


def fix_vowels(ph_seq: list[str], ph_dur: list[float],
               mdur: list[float], vowels: set[str]) -> list[float]:
    """A vowel owns the note minus the consonant that follows it; a final
    vowel owns the whole note."""
    for i in range(len(ph_dur)):
        if ph_seq[i] in vowels:
            if i < len(ph_dur) - 1 and ph_seq[i + 1] not in vowels:
                ph_dur[i] = mdur[i] - ph_dur[i + 1]
                if ph_dur[i] < 0:
                    ph_dur[i] = 0
                    ph_dur[i + 1] = mdur[i]
            else:
                ph_dur[i] = mdur[i]
    return ph_dur


def merge_slurs(ph_seq, midi, mdur, slur, ph_dur):
    """Fold slur tokens back into the note they extend."""
    i = 0
    while i < len(ph_seq):
        if slur[i]:
            ph_dur[i - 1] += ph_dur[i]
            for seq in (ph_seq, midi, mdur, slur, ph_dur):
                seq.pop(i)
        else:
            i += 1
    return ph_seq, midi, mdur, ph_dur


# ---------- acoustic inputs (pure) ----------

def qixuan_tokens(ph_seq: list[str], table: dict[str, int]) -> list[int]:
    """Plain reserved names keep their own ids; everything else is looked up
    under the zh/ prefix."""
    out = []
    for p in ph_seq:
        tok = table.get(p, table.get("zh/" + p))
        if tok is None:
            raise ValueError(f"no qixuan token for phoneme {p!r}")
        out.append(tok)
    return out


def durations_to_frames(ph_dur: list[float]) -> np.ndarray:
    """Seconds per phoneme -> integer frames, rounding at the boundaries."""
    acc = np.around(np.add.accumulate(ph_dur) / FRAME + 0.5).astype(np.int64)
    return np.diff(acc, prepend=0)


def key_track(midi: list[int], frames: np.ndarray, ramp: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """Note key per phoneme -> (semitones per frame, voiced mask) with linear
    glides between adjacent voiced notes. OpenUtau feeds the models a smooth
    portamento curve built from the note grid; a stair-step f0 is out of
    distribution for models trained on real vocals. Rests carry the last key
    (the variance model's pitch axis has no zeros); `voiced` marks where the
    acoustic f0 actually sounds."""
    n = int(frames.sum())
    keys = np.empty(n, np.float32)
    voiced = np.zeros(n, bool)
    pos = 0
    last = 60.0
    for i, m in enumerate(midi):
        k = float(m) if m > 0 else last
        keys[pos:pos + int(frames[i])] = k
        if m > 0:
            voiced[pos:pos + int(frames[i])] = True
            last = k
        pos += int(frames[i])
    w = max(1, int(ramp / FRAME / 2))
    for b in np.flatnonzero(keys[1:] != keys[:-1]) + 1:
        if not (voiced[b - 1] and voiced[b]):
            continue  # into or out of a rest: keep the step
        i0, i1 = max(0, b - w), min(n, b + w)
        seg = keys[i0:i1]
        keep = voiced[i0:i1]
        if keep.all():
            keys[i0:i1] = np.linspace(keys[i0], keys[i1 - 1], i1 - i0,
                                      dtype=np.float32)
        else:  # ramp clipped by a rest inside: glide only the voiced part
            keys[i0:i1] = np.where(keep, np.linspace(
                keys[i0], keys[i1 - 1], i1 - i0, dtype=np.float32), seg)
    return keys, voiced


def f0_track(midi: list[int], frames: np.ndarray) -> np.ndarray:
    """Hz per frame from the gliding key curve; rests are silent (0 Hz)."""
    keys, voiced = key_track(midi, frames)
    hz = 440.0 * 2.0 ** ((keys - 69.0) / 12.0)
    return np.where(voiced, hz, 0.0).astype(np.float32)


def pitch_track(midi: list[int], frames: np.ndarray) -> np.ndarray:
    """Semitones per frame: the variance model's pitch axis (OpenUtau feeds
    cents*0.01, i.e. MIDI-note scale), rests carrying the last key."""
    return key_track(midi, frames)[0]


def languages_of(ph_seq: list[str]) -> np.ndarray:
    """zh for real phonemes, 0 for the reserved silences (see RESERVED)."""
    return np.array([0 if p in RESERVED else LANG_ZH for p in ph_seq], np.int64)


# ---------- the chain ----------

@dataclass
class Engine:
    paths: SvsPaths = field(default_factory=SvsPaths)
    controls: AcousticControls = field(default_factory=AcousticControls)
    _sessions: dict = field(default_factory=dict)

    def session(self, key: str):
        import onnxruntime as ort
        if key not in self._sessions:
            self._sessions[key] = ort.InferenceSession(
                self.paths.full(key), providers=["CPUExecutionProvider"])
        return self._sessions[key]

    def tables(self):
        dictionary = load_dictionary(self.paths.full("dictionary"))
        table = json.load(open(self.paths.full("phonemes"), encoding="utf8"))
        return dictionary, build_plain(dictionary), vowels_of(dictionary), table

    def predict_variance(self, tokens: np.ndarray, languages: np.ndarray,
                         frames: np.ndarray, pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Frame-wise voicing/breathiness (dB) from the dsvariance pair, the
        way OpenUtau's DiffSingerVariance feeds it: zero initial curves,
        retake everywhere, then clamp the prediction to [-96, 0]. Constant
        curves instead had turned consonants and rests into a vowel hum —
        the "呀呀呀/啊啊啊" unreadable render (live 2026-12-15)."""
        n_frames = int(frames.sum())
        enc = self.session("linguistic").run(["encoder_out"], {
            "tokens": tokens[None],
            "languages": languages[None],
            "ph_dur": frames.astype(np.int64)[None],
        })[0]
        out = self.session("variance").run(["voicing_pred", "breathiness_pred"], {
            "encoder_out": enc.astype(np.float32),
            "ph_dur": frames.astype(np.int64)[None],
            "pitch": pitch[None],
            "breathiness": np.zeros(n_frames, np.float32)[None],
            "voicing": np.zeros(n_frames, np.float32)[None],
            "retake": np.ones((1, n_frames, 2), bool),
            "steps": np.array(self.controls.steps, np.int64),
        })
        voicing = np.clip(np.asarray(out[0][0], np.float32), -96.0, 0.0)
        breathiness = np.clip(np.asarray(out[1][0], np.float32), -96.0, 0.0)
        return voicing, breathiness

    def sing(self, notes: list[dict]) -> np.ndarray:
        """Notes -> waveform at 44.1 kHz mono, peak-normalized. `notes` are
        server-shaped dicts: {"key", "duration", "slur", "phonemes"}."""
        dictionary, plain, vowels, table = self.tables()
        toks, ph_seq, midi, mdur, slur = expand_notes(notes, plain)
        ph_dur = self.session("rhythmizer").run(["ph_dur"], {
            "tokens": np.array(toks, np.int64)[None],
            "midi": np.array(midi, np.int64)[None],
            "midi_dur": np.array(mdur, np.float32)[None],
            "is_slur": np.array(slur, np.bool_)[None],
        })[0][0].astype(np.float64).tolist()
        ph_dur = fix_vowels(ph_seq, ph_dur, mdur, vowels)
        ph_seq, midi, mdur, ph_dur = merge_slurs(ph_seq, midi, mdur, slur, ph_dur)
        c = self.controls
        frames = durations_to_frames(ph_dur)
        n_frames = int(frames.sum())
        f0 = f0_track(midi, frames)
        tokens = np.array(qixuan_tokens(ph_seq, table), np.int64)
        languages = languages_of(ph_seq)
        if c.variance:
            voicing, breathiness = self.predict_variance(tokens, languages, frames,
                                                         pitch_track(midi, frames))
        else:
            voicing = np.full(n_frames, c.voicing, np.float32)
            breathiness = np.full(n_frames, c.breathiness, np.float32)
        mel = self.session("acoustic").run(["mel"], {
            "tokens": tokens[None],
            "languages": languages[None],
            "durations": frames[None],
            "f0": f0[None],
            "voicing": voicing[None],
            "velocity": np.full(n_frames, c.velocity, np.float32)[None],
            "gender": np.full(n_frames, c.gender, np.float32)[None],
            "breathiness": breathiness[None],
            "depth": np.array(c.depth, np.float32),
            "steps": np.array(c.steps, np.int64),
        })[0]
        wav = self.session("vocoder").run(["waveform"], {"mel": mel, "f0": f0[None]})[0][0]
        wav = np.asarray(wav, np.float32)
        peak = float(np.abs(wav).max()) or 1.0
        return wav * (PEAK / peak)
