"""Unit tests for the adaptation pipeline's pure pieces and the SVS engine's
input contract. The ONNX models themselves are not loaded here: sessions are
stubbed, and the rhythm/token tables come from small files in tmp_path."""
from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from xiaozhi import adapt, cover, svs


# ---------- svs: dictionary and token tables ----------

@pytest.fixture
def dict_env(tmp_path):
    d = tmp_path / "opencpop-strict.txt"
    d.write_text("ni\tn i\nhao\th ao\nsha\tsh a\nxiang\tx iang\n", encoding="utf8")
    ph = tmp_path / "phonemes.json"
    ph.write_text('{"AP": 1, "EP": 2, "GS": 3, "SP": 4, "zh/n": 8, "zh/i": 9,'
                  ' "zh/h": 10, "zh/ao": 11, "zh/sh": 12, "zh/a": 13}', encoding="utf8")
    dictionary = svs.load_dictionary(str(d))
    return dictionary, svs.build_plain(dictionary), svs.vowels_of(dictionary), str(ph)


def test_build_plain_puts_three_reserved_slots_first(dict_env):
    _dictionary, plain, _v, _p = dict_env
    assert plain[:3] == [None, None, None]
    assert plain[3] == sorted(plain[3:])[0]
    assert {"AP", "SP", "n", "i", "h", "ao"} <= set(plain[3:])


def test_vowels_of_takes_the_second_phoneme(dict_env):
    _d, _p, vowels, _ph = dict_env
    assert vowels == {"AP", "SP", "i", "ao", "a", "iang"}


def test_expand_notes_and_slur_reuse(dict_env):
    _d, plain, _v, _p = dict_env
    notes = [
        {"key": 0, "duration": 0.4, "slur": False, "phonemes": ["SP"]},
        {"key": 69, "duration": 0.6, "slur": False, "phonemes": ["n", "i"]},
        {"key": 71, "duration": 0.3, "slur": True},
        {"key": 66, "duration": 0.9, "slur": False, "phonemes": ["h", "ao"]},
    ]
    toks, ph_seq, midi, mdur, slur = svs.expand_notes(notes, plain)
    assert ph_seq == ["SP", "n", "i", "i", "h", "ao"]  # the slur sings 'i' again
    assert midi == [0, 69, 69, 71, 66, 66]
    assert slur == [False, False, False, True, False, False]
    ph_seq2, midi2, _md, dur2 = svs.merge_slurs(
        ph_seq[:], midi[:], mdur[:], slur[:], [0.4, 0.1, 0.3, 0.2, 0.2, 0.6])
    assert ph_seq2 == ["SP", "n", "i", "h", "ao"]
    assert midi2 == [0, 69, 69, 66, 66]
    assert dur2 == [0.4, 0.1, 0.5, 0.2, 0.6]  # slur folded into its note


def test_fix_vowels_gives_the_consonant_its_share(dict_env):
    _d, _p, vowels, _p2 = dict_env
    ph_seq = ["n", "i", "h", "ao"]
    ph_dur = svs.fix_vowels(ph_seq, [0.15, 0.15, 0.2, 0.7], [0.6, 0.6, 0.9, 0.9], vowels)
    assert [round(v, 6) for v in ph_dur] == [0.15, 0.4, 0.2, 0.9]  # 'i' yields to the next note's 'h'


def test_qixuan_tokens_maps_by_name(dict_env):
    _d, _p, _v, ph_path = dict_env
    import json
    table = json.load(open(ph_path))
    assert svs.qixuan_tokens(["SP", "n", "i"], table) == [4, 8, 9]
    with pytest.raises(ValueError):
        svs.qixuan_tokens(["zz"], table)


def test_durations_to_frames_rounds_at_boundaries():
    frames = svs.durations_to_frames([0.5, 0.5, 0.25])
    assert frames.sum() == round(1.25 / svs.FRAME)


def test_f0_track_rests_on_key_zero():
    f0 = svs.f0_track([0, 69], np.array([100, 100]))
    assert len(f0) == 200
    assert f0[0] == 0.0
    assert f0[200 - 1] == pytest.approx(440.0, rel=1e-3)


# ---------- svs: the engine's ONNX contract ----------

class _FakeSession:
    def __init__(self, *outs):
        self.outs = outs
        self.feeds = None

    def run(self, names, feeds):
        self.feeds = feeds
        return list(self.outs)


def test_engine_sing_feeds_ten_acoustic_inputs(dict_env, monkeypatch):
    dictionary, plain, vowels, ph_path = dict_env
    n_frames = 50
    engine = svs.Engine(paths=svs.SvsPaths(
        dictionary="opencpop-strict.txt", phonemes="phonemes.json",
        rhythmizer="r.onnx", acoustic="a.onnx", vocoder="v.onnx",
        linguistic="l.onnx", variance="var.onnx"),
        _sessions={
            "rhythmizer": _FakeSession(np.array([[0.1, 0.4]], np.float32)),
            "linguistic": _FakeSession(np.zeros((1, 2, 256), np.float32)),
            "variance": _FakeSession(np.full((1, 12), -30.0, np.float32),
                                     np.full((1, 12), -40.0, np.float32)),
            "acoustic": _FakeSession(np.zeros((1, n_frames, 128), np.float32)),
            "vocoder": _FakeSession(np.full((1, n_frames * 512 + 1), 0.5, np.float32)),
        })

    def real_tables(_self):
        return dictionary, plain, vowels, __import__("json").load(open(ph_path))

    monkeypatch.setattr(svs.Engine, "tables", real_tables)
    wav = engine.sing([
        {"key": 69, "duration": 0.6, "slur": False, "phonemes": ["n", "i"]}])
    aco = engine._sessions["acoustic"].feeds
    assert set(aco) == {"tokens", "languages", "durations", "f0", "voicing",
                        "velocity", "gender", "breathiness", "depth", "steps"}
    assert aco["tokens"].shape == (1, 2)
    assert aco["languages"].tolist() == [[3, 3]]
    assert aco["durations"].sum() == n_frames or aco["f0"].shape[1] == aco["durations"].sum()
    # voicing/breathiness are the predicted dB curves, not constants
    assert aco["voicing"].flatten()[0] == -30.0 and aco["breathiness"].flatten()[0] == -40.0
    var = engine._sessions["variance"].feeds
    assert set(var) == {"encoder_out", "ph_dur", "pitch", "breathiness", "voicing",
                        "retake", "steps"}
    assert var["retake"].all() and var["retake"].shape[2] == 2
    assert var["pitch"].flatten()[0] == 69.0  # semitones, not Hz
    assert not var["voicing"].any()  # zero initial curves, as OpenUtau feeds
    voc = engine._sessions["vocoder"].feeds
    assert set(voc) == {"mel", "f0"}
    assert abs(np.abs(wav).max() - svs.PEAK) < 0.01  # normalized


def test_engine_without_variance_feeds_constant_curves(dict_env, monkeypatch):
    dictionary, plain, vowels, ph_path = dict_env
    engine = svs.Engine(paths=svs.SvsPaths(
        dictionary="opencpop-strict.txt", phonemes="phonemes.json",
        rhythmizer="r.onnx", acoustic="a.onnx", vocoder="v.onnx"),
        controls=svs.AcousticControls(variance=False),
        _sessions={
            "rhythmizer": _FakeSession(np.array([[0.1, 0.4]], np.float32)),
            "acoustic": _FakeSession(np.zeros((1, 50, 128), np.float32)),
            "vocoder": _FakeSession(np.full((1, 50 * 512 + 1), 0.5, np.float32)),
        })

    def real_tables(_self):
        return dictionary, plain, vowels, __import__("json").load(open(ph_path))

    monkeypatch.setattr(svs.Engine, "tables", real_tables)
    engine.sing([{"key": 69, "duration": 0.6, "slur": False, "phonemes": ["n", "i"]}])
    aco = engine._sessions["acoustic"].feeds
    assert aco["voicing"].flatten()[0] == 1.0 and aco["breathiness"].flatten()[0] == 0.0


def test_languages_of_gives_silence_id_zero():
    # OpenUtau's PhonemeLanguage() returns "" for plain names, and the
    # language lookup defaults to 0 — SP must not claim to be Chinese
    langs = svs.languages_of(["SP", "n", "i", "AP"])
    assert langs.tolist() == [0, 3, 3, 0]


def test_key_track_glides_between_adjacent_voiced_notes():
    frames = np.array([500, 500], np.int64)  # ~5.8s total, ramp window fits
    keys, voiced = svs.key_track([60, 64], frames, ramp=0.12)
    assert voiced.all()
    assert keys[0] == 60.0 and keys[-1] == 64.0
    mid = keys[len(keys) // 2]
    assert 60.0 < mid < 64.0          # portamento, not a stair-step
    assert np.all(np.diff(keys) >= -0.01)  # monotone non-decreasing (float32)


def test_key_track_keeps_step_at_rest_boundaries():
    frames = np.array([500, 200, 500], np.int64)
    keys, voiced = svs.key_track([60, 0, 72], frames, ramp=0.12)
    assert voiced[:500].all() and not voiced[500:700].any()
    assert keys[699] == 60.0          # carried through the rest
    assert keys[700] == 72.0          # hard step into the note, no ramp


def test_pitch_track_is_semitones_and_rests_carry():
    frames = np.array([2, 3, 4], np.int64)
    p = svs.pitch_track([69, 0, 72], frames)  # note, rest, note
    assert p.tolist() == [69.0] * 2 + [69.0] * 3 + [72.0] * 4  # the rest keeps the key


# ---------- adapt: text handling ----------

def test_expand_digits_and_hanzi_count():
    assert adapt.expand_digits("2002 年") == "二零零二 年"
    assert len(adapt.hanzi("2002 年的第一场雪")) == 10


# ---------- adapt: the rewrite contract ----------

def _rw(responses):
    calls = []

    def call(system, user, max_tokens):
        calls.append(user)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    return adapt.Rewriter(call), calls


def test_rewriter_accepts_the_right_count():
    rw, _c = _rw(["二零二六年的第一场雪"])
    got = rw.line("2002 年的第一场雪", "年份改成2026")
    assert got["ok"] and got["new"] == "二零二六年的第一场雪"


def test_rewriter_retries_then_keeps_the_original():
    rw, calls = _rw(["字数不对的回答", "还是不对"])
    got = rw.line("比以往时候来的更晚一些", "改")
    assert not got["ok"]
    assert got["new"] == "比以往时候来的更晚一些"
    assert len(calls) == 2


def test_rewriter_refuses_raw_digits():
    rw, _c = _rw(["2026年的第一场雪", "二零二六年的第一场雪"])
    got = rw.line("2002 年的第一场雪", "年份改成2026")
    assert got["ok"] and got["new"] == "二零二六年的第一场雪"


# ---------- adapt: timing ----------

def test_char_spans_use_whisper_when_counts_match():
    lines = [(30.0, "二零零二年的雪")]
    words = [(3.0, 3.5, "二零零二"), (3.5, 5.0, "年的雪")]  # 4 + 3 = 7
    spans = adapt.char_spans(lines, words, cut_start=27.0)
    assert len(spans) == 7
    assert spans[0]["start"] == pytest.approx(3.0)
    assert spans[4]["start"] == pytest.approx(3.5)  # 5th char begins the 2nd word
    assert spans[-1]["end"] == pytest.approx(5.0)


def test_char_spans_spread_evenly_when_whisper_disagrees():
    lines = [(30.0, "九个字的句子呀")]
    words = [(3.0, 4.0, "完全不同的听")]  # 6 heard vs 7 chars
    spans = adapt.char_spans(lines, words, cut_start=30.0)
    assert len(spans) == 7
    assert spans[0]["start"] == pytest.approx(0.0)  # t0 = 30 - 30
    assert spans[-1]["end"] == pytest.approx(6.0)


def test_char_spans_reanchor_when_lrc_clock_is_off():
    # the B-side audio's vocals sit ~2s past NetEase's LRC line time
    lines = [(30.0, "二零二六年的第一场雪")]
    words = [(3.2, 4.2, "20"), (4.2, 4.9, "22"), (4.9, 5.5, "年的"),
             (5.5, 6.3, "第一"), (6.3, 6.9, "场"), (6.9, 7.5, "雪")]
    spans = adapt.char_spans(lines, words, cut_start=30.0)
    assert len(spans) == 10
    assert spans[0]["start"] == pytest.approx(3.2)   # digits count as syllables
    assert spans[4]["start"] == pytest.approx(4.9)   # 5th char begins 年的
    assert spans[-1]["end"] == pytest.approx(7.5)    # not the LRC 6.0 fallback


def test_char_spans_windows_stay_ordered_across_lines():
    # line 2's LRC prior sits early; the naive closest window would reach
    # back into line 1's words — order must win
    lines = [(30.0, "二零二六年的第一场雪"), (33.6, "比以往时候来的更晚一些")]
    words = [(3.2, 4.2, "20"), (4.2, 4.9, "22"), (4.9, 5.5, "年的"),
             (5.5, 6.3, "第一"), (6.3, 6.9, "场"), (6.9, 7.5, "雪"),
             (7.5, 8.0, "比"), (8.0, 8.4, "以往"), (8.4, 8.8, "时候"),
             (8.8, 9.2, "来的"), (9.2, 9.6, "更晚"), (9.6, 10.2, "一些")]
    spans = adapt.char_spans(lines, words, cut_start=30.0)
    assert len(spans) == 21
    line1 = [s for s in spans if s["line"] == 1]
    assert line1[0]["start"] == pytest.approx(7.5)   # 比, after line 0's end
    assert line1[-1]["end"] == pytest.approx(10.2)


def test_char_pitch_corrects_octave_jumps_to_line_median():
    sr = 16000
    t = np.arange(sr * 3) / sr
    # one octave-doubled detection among two true pitches
    x = np.concatenate([np.sin(2 * np.pi * 220.0 * t[:sr]),
                        np.sin(2 * np.pi * 440.0 * t[sr:2 * sr]),
                        np.sin(2 * np.pi * 220.0 * t[2 * sr:])]).astype(np.float64)
    spans = [{"char": "一", "line": 0, "start": 0.05, "end": 0.5},
             {"char": "二", "line": 0, "start": 1.05, "end": 1.5},
             {"char": "三", "line": 0, "start": 2.05, "end": 2.5}]

    class _Lead:
        def __str__(self):
            return "lead"

    orig = adapt.cover.read_mono
    adapt.cover.read_mono = lambda _p, sr=16000: x
    try:
        adapt.char_pitch(_Lead(), spans)  # type: ignore[arg-type]
    finally:
        adapt.cover.read_mono = orig
    assert spans[0]["midi"] == 57       # 220 Hz
    assert spans[1]["midi"] == 57       # 440 Hz pulled down an octave
    assert spans[2]["midi"] == 57


def test_pitch_reads_autocorr_and_falls_back():
    sr = 16000
    t = np.arange(sr * 2) / sr
    x = np.sin(2 * np.pi * 220.0 * t).astype(np.float64)
    spans = [{"char": "一", "start": 0.05, "end": 0.45},   # A3 = 220 Hz = midi 57
             {"char": "二", "start": 0.55, "end": 0.7}]    # too short: inherits
    adapt.char_pitch.__wrapped__ if hasattr(adapt.char_pitch, "__wrapped__") else None
    # read_mono is bypassed: feed the array through the same code path
    class _Lead:  # stand-in Path whose read returns our sine
        def __str__(self):
            return "lead"

    orig = adapt.cover.read_mono
    adapt.cover.read_mono = lambda _p, sr=16000: x
    try:
        adapt.char_pitch(_Lead(), spans)  # type: ignore[arg-type]
    finally:
        adapt.cover.read_mono = orig
    assert spans[0]["midi"] == 57
    assert spans[1]["midi"] == 57


def test_build_notes_fill_gaps_with_sp():
    dictionary = {"ni": ["n", "i"], "hao": ["h", "ao"]}
    spans = [
        {"char": "你", "start": 0.5, "end": 0.8, "midi": 69},
        {"char": "好", "start": 1.1, "end": 1.5, "midi": 66},
    ]
    notes = adapt.build_notes(spans, dictionary, total=2.2)
    assert notes[0]["phonemes"] == ["SP"] and notes[0]["duration"] == pytest.approx(0.5)
    mids = [n["key"] for n in notes]
    assert mids == [0, 69, 0, 66, 0]  # lead SP, sing, gap SP, sing, tail SP
    assert sum(n["duration"] for n in notes) == pytest.approx(2.2, abs=0.05)
    with pytest.raises(adapt.cover.CoverError):
        adapt.build_notes([{"char": "呣", "start": 0.1, "end": 0.4, "midi": 60}],
                          dictionary, total=1.0)


# ---------- adapt: filing the finished cover where the queue reads it ----------

def test_file_artifact_files_an_adaptation_where_covers_are_looked_for(tmp_path):
    import numpy as np

    src = tmp_path / "adapted-cover.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000, np.int16).tobytes())  # one second
    full = adapt.file_artifact(tmp_path, src, "2002年的第一场雪", "年份改成2026")
    assert full == tmp_path / "excerpt" / "full.wav"
    assert full.read_bytes() == src.read_bytes()
    report = json.loads((tmp_path / "excerpt" / "report.json").read_text(encoding="utf8"))
    assert report["song"] == "2002年的第一场雪（年份改成2026）"
    assert report["scope"] == cover.SCOPE_EXCERPT
    assert report["seconds"] == 1.0
