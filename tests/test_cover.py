"""The cover pipeline's rules: lead only, in sync, the whole song, clearly
sung, and no cover.wav unless every rule passes."""
import json
import subprocess
import wave

import numpy as np
import pytest
from pathlib import Path

from xiaozhi import cover

SR = 16000


def _wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    pcm = (x * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return path


def _low(seconds=8.0, seed=1):
    """Bass-like: slow random pulses, nothing above ~150 Hz."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    return 0.5 * np.sin(2 * np.pi * 70 * t) * (rng.random(len(t) // 1600)[: len(t) // 1600]
                                                .repeat(1600)[: len(t)])


def _mid(seconds=8.0, seed=2):
    """Voice-like: a 600 Hz tone whose loudness changes every 300 ms."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    gain = rng.uniform(0.05, 1.0, len(t) // 4800 + 1).repeat(4800)[: len(t)]
    return 0.4 * np.sin(2 * np.pi * 600 * t) * gain


# ---------- lyrics and plan ----------

def test_lrc_keeps_real_lines_only():
    lines = cover.parse_lrc(
        "[ti:歌名]\n" + "".join(f"[00:{i:02d}.50]这是第{i}句\n" for i in range(1, 12))
        + "[00:20.20]啊\n[00:25]\n我深深的脑海里")
    # timed lines only: no title tag, no untimed line, no bare interjection
    assert lines[0] == (1.5, "这是第1句") and lines[-1] == (11.5, "这是第11句")
    assert len(lines) == 11


def test_the_credit_line_is_not_a_lyric():
    # QQ opens with '[00:00.00]七里香 - 周杰伦 (Jay Chou)' and '[00:06.93]词：方文山':
    # read as the first lines they dragged 18s of intro into the verse (live 2026-12-15)
    lines = cover.parse_lrc("[00:00.00]七里香 - 周杰伦 (Jay Chou)\n[00:06.93]词：方文山\n"
                            + "".join(f"[00:{i:02d}.50]窗外的麻雀多嘴{i}\n" for i in range(1, 12)))
    assert lines[0] == (1.5, "窗外的麻雀多嘴1")
    # a dash or a colon sung mid-song is still a lyric
    assert any(" - " in text for _t, text in
               cover.parse_lrc("".join(f"[01:{i:02d}.50]歌词 - 带破折号{i}\n"
                                       for i in range(10, 30))))
    assert any(text.startswith("你说：") for _t, text in
               cover.parse_lrc("".join(f"[01:{i:02d}.50]你说：这是第{i}句\n"
                                       for i in range(10, 30))))


def test_sparse_lrc_is_rejected():
    with pytest.raises(cover.CoverError):
        cover.parse_lrc("[00:01]只有一句")


def test_the_whole_song_is_sung_from_its_first_line():
    lines = [(37.7, "剩下的只是回忆"), (42.3, "你存在"), (46.0, "我深深的脑海里"),
             (50.0, "副歌三"), (63.0, "下一句"), (140.0, "尾")]
    cut = cover.plan_cut(lines, whole=True)
    # the conversion's rough head falls on intro music, not on the first word
    assert cut.start == pytest.approx(37.4)
    assert cut.end == pytest.approx(140.0 + 12.0)  # the last line's tail too
    assert cut.mix_start == 0.0  # the whole cut is the song


def test_the_first_line_at_zero_still_gets_its_headroom():
    cut = cover.plan_cut([(0.1, "first"), (90.0, "last")], whole=True)
    assert cut.start == 0.0


def test_lyrics_that_do_not_span_a_song_are_refused():
    # a fragment would wear a whole song's name
    with pytest.raises(cover.CoverError, match="does not span"):
        cover.plan_cut([(i * 4, f"第{i}句") for i in range(12)], whole=True)


def test_an_excerpt_takes_the_opening_verse():
    verse = [(20.0 + i * 4, f"主歌第{i}句") for i in range(6)]
    chorus = [(50.0 + i * 4, f"副歌句{i}一二三") for i in range(4)]
    tail = [(100.0 + i * 4, f"结尾{i}句词") for i in range(3)]
    # the chorus repeats after the bridge, as choruses do
    lines = verse + chorus + tail + [(140.0 + i * 4, f"副歌句{i}一二三") for i in range(4)]
    cut = cover.plan_cut(lines)
    # the verse opens the excerpt, on its first line's breath
    assert cut.entry == pytest.approx(20.0)
    assert cut.start == pytest.approx(20.0 - cover.HEADROOM)
    # the verse stops before the chorus climbs (50.0 - 2.0), not at the
    # VERSE_SECONDS allowance (user call 2026-12-15: 不唱副歌，唱主歌)
    assert cut.end == pytest.approx(48.0 + 0.5)
    assert cut.mix_start == pytest.approx(0.0)  # opens at the head of the cut


def test_a_verse_without_a_chorus_runs_its_seconds():
    lines = [(10.0 + i * 4, f"只有一句{i}的歌词") for i in range(20)]
    cut = cover.plan_cut(lines)
    # nothing repeats to measure against: the verse sings its whole allowance
    assert cut.entry == pytest.approx(10.0)
    assert cut.end == pytest.approx(10.0 + cover.VERSE_SECONDS + 0.5)
    # and asking for the chorus changes nothing: there is none to locate
    assert cover.plan_cut(lines, prefer="chorus") == cut


def test_an_excerpt_tries_the_chorus_first():
    verse = [(20.0 + i * 4, f"主歌第{i}句") for i in range(6)]
    chorus = [(50.0 + i * 4, f"副歌句{i}一二三") for i in range(4)]
    tail = [(100.0 + i * 4, f"结尾{i}句词") for i in range(3)]
    # the chorus repeats after the bridge, as choruses do
    lines = verse + chorus + tail + [(140.0 + i * 4, f"副歌句{i}一二三") for i in range(4)]
    cut = cover.plan_cut(lines, prefer="chorus")
    # the chorus opens on its own first line, the warmup line before it in the
    # bargain, and runs to the next section (user call 2026-12-16: whether to
    # sing the chorus is judged by the whole take, not assumed either way)
    assert cut.entry == pytest.approx(50.0)
    assert cut.start == pytest.approx(40.0 - cover.HEADROOM)
    assert cut.end == pytest.approx(100.0 + 0.5)


# ---------- long conversions go stretch by stretch ----------

def test_long_audio_is_cut_on_the_quetest_window():
    """A word every 5s (0.8s long); every cut must fall in the pauses."""
    sr = SR
    x = np.zeros(int(75.5 * sr))
    for t in np.arange(5.0, 75.0, 5.0):
        x[int(t * sr):int((t + 0.8) * sr)] = 0.5
    cuts = cover._quiet_splits(x, sr)
    assert cuts[0] == 0 and cuts[-1] == len(x)
    span = int((cover.SEGMENT_SECONDS + 3.5) * sr)
    for a, b in zip(cuts[:-1], cuts[1:]):
        assert 0 < b - a <= span                      # no stretch runs long
    for c in cuts[1:-1]:
        around = x[c - int(0.2 * sr):c + int(0.2 * sr)]
        assert float(np.max(np.abs(around))) < 0.05   # cut between words


def test_short_audio_is_not_cut():
    n = int(20 * SR)
    assert cover._quiet_splits(np.zeros(n), SR) == [0, n]


def test_parts_are_stitched_on_the_source_timeline(tmp_path):
    s = cover.SR_STITCH
    p0 = _wav(tmp_path / "p0.wav", np.full(int(1.0 * s), 0.25), s)
    # part 1 lands short of its span (Seed-VC trims a little tail): the
    # shortfall reads as silence, never as a shift of what follows
    p1 = _wav(tmp_path / "p1.wav", np.full(int(1.3 * s), 0.5), s)
    out = cover._stitch([p0, p1], [(2.0, 3.0), (5.0, 6.5)], 7.0,
                        tmp_path / "st.wav")
    y = cover.read_mono(out, s)
    assert len(y) == int(7.0 * s)                             # the source's length
    assert np.all(y[:int(2 * s)] == 0)                        # silence before
    assert np.allclose(y[int(2 * s):int(3 * s)], 0.25, atol=5e-4)   # part 0 in its span
    assert np.all(y[int(3 * s):int(5 * s)] == 0)              # silence between
    assert np.allclose(y[int(5 * s):int(6.3 * s)], 0.5, atol=5e-4)  # part 1 in its span
    assert np.all(y[int(6.3 * s):] == 0)                      # its shortfall: silence


# ---------- source lookup ----------

@pytest.mark.parametrize("raw, want", [("3:37", 217), ("1:02:03", 3723), (200, 200), (None, 0), ("x", 0)])
def test_duration_forms(raw, want):
    assert cover.parse_duration(raw) == want


def test_source_must_be_a_whole_song():
    results = [{"bvid": "clip", "duration": "0:55"}, {"bvid": "medley", "duration": "12:00"},
               {"bvid": "song", "duration": "4:14"}]
    assert cover.pick_source(results) == ["song"]
    with pytest.raises(cover.CoverError):
        cover.pick_source(results[:2])


class _FakeBili:
    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def open(self, req, timeout=None):
        self.asked.append(req.full_url)

        class R:
            def read(self_inner):
                key = "wbi" if "/wbi/" in req.full_url else "plain"
                return json.dumps(self.answers[key]).encode()

            __enter__ = lambda self_inner: self_inner
            __exit__ = lambda self_inner, *a: False
        return R()


def test_search_falls_back_when_an_endpoint_answers_nothing():
    bili = _FakeBili({"plain": {"data": {"result": []}},
                      "wbi": {"data": {"result": [{"bvid": "BV1", "duration": "3:37"}]}}})
    assert cover.bili_search("我的歌声里", bili) == ["BV1"]
    assert "wbi/search" in bili.asked[1] and "wbi/search" not in bili.asked[0]


def test_search_takes_the_first_working_endpoint():
    bili = _FakeBili({"plain": {"data": {"result": [{"bvid": "BV1", "duration": "3:37"}]}}})
    assert cover.bili_search("x", bili) == ["BV1"]
    assert len(bili.asked) == 1


def test_the_song_as_qq_names_it_is_written_as_a_person_writes_it():
    assert cover.shown("错位时空 艾辰") == "艾辰的《错位时空》"
    assert cover.shown("我的歌声里 曲婉婷") == "曲婉婷的《我的歌声里》"
    assert cover.shown("七里香") == "《七里香》"


def test_a_source_that_says_nobody_sings_ranks_last():
    sheet = {"bvid": "sheet", "duration": "3:28", "title": "【sky光遇-瞳】光遇琴谱 错位时空 sky studio"}
    stage = {"bvid": "stage", "duration": "3:30", "title": "错位时空 Live"}
    other = {"bvid": "other", "duration": "3:27", "title": "某歌 录音棚"}
    song = {"bvid": "song", "duration": "3:27", "title": "艾辰《错位时空》录音棚 Hi-res"}
    clip = {"bvid": "clip", "duration": "0:55", "title": "错位时空 片段"}
    # clean first, in the order found; among the clean, those naming the song
    assert cover.pick_source([sheet, other, stage, clip, song], "错位时空") == [
        "song", "other", "sheet", "stage"]
    # the same hits without the song's name: clean ones still come first
    assert cover.pick_source([stage, sheet, song]) == ["song", "stage", "sheet"]
    with pytest.raises(cover.CoverError, match="no suitable bilibili source"):
        cover.pick_source([clip])


def test_the_song_is_asked_for_under_qqs_name_with_its_title_kept(tmp_path, monkeypatch):
    done = _stubs(monkeypatch, sync={})
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: ("mid", "错位时空 艾辰"))
    asked = {}
    monkeypatch.setattr(cover, "bili_search",
                        lambda query, opener, title="": asked.update(query=query, title=title) or ["BV1"])
    cover.render("艾辰的错位时空", tmp_path / "out")
    assert asked == {"query": "错位时空 艾辰", "title": "错位时空"}  # not as typed
    assert done[-1] == "finish"


def test_a_source_without_singing_costs_one_download_not_the_render(tmp_path, monkeypatch):
    done = _stubs(monkeypatch, sync={})
    monkeypatch.setattr(cover, "bili_search", lambda q, o, title="": ["BV1", "BV2", "BV3"])
    stem = Path("/s/vocals.wav")
    monkeypatch.setattr(cover, "separate", lambda cut, out, tc: (
        out / "sep").mkdir(exist_ok=True) or (stem, Path("/s/no_vocals.wav")))
    checked = []

    def check_source(vocals, backing):
        checked.append(vocals.name)
        if len(checked) == 1:
            raise cover.CoverError("the source has no singing: its vocal stem sits 64 dB under the backing")
        return -3.0
    monkeypatch.setattr(cover, "check_source", check_source)
    cover.render("错位时空 艾辰", tmp_path / "out")
    assert len(checked) == 2 and done[-1] == "finish"  # on to the next source, not out
    assert not (tmp_path / "out" / "sep").exists()  # the first source's stems were not this one's

def test_no_source_singing_is_said_in_so_many_words(tmp_path, monkeypatch):
    _stubs(monkeypatch)
    monkeypatch.setattr(cover, "bili_search", lambda q, o, title="": ["BV1", "BV2"])
    monkeypatch.setattr(cover, "check_source", lambda v, b: (_ for _ in ()).throw(
        cover.CoverError("the source has no singing: its vocal stem sits 64 dB under the backing")))
    with pytest.raises(cover.CoverError, match="no source with singing among 2 tried"):
        cover.render("错位时空 艾辰", tmp_path / "out")


def test_silence_taken_for_singing_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(cover, "read_mono", lambda p, sr=16000: (
        np.full(16000, 1e-6) if str(p).startswith("vocals") else np.full(16000, 0.1)))
    assert cover.vocal_share("vocals.wav", "no_vocals.wav") < -60
    with pytest.raises(cover.CoverError, match="no singing"):
        cover.check_source("vocals.wav", "no_vocals.wav")
    loud, soft = np.ones(16000) * 0.5, np.ones(16000) * 0.25
    monkeypatch.setattr(cover, "read_mono",
                        lambda p, sr=16000: loud if str(p).startswith("vocals") else soft)
    assert cover.check_source("vocals.wav", "no_vocals.wav") == pytest.approx(6.02, abs=0.01)  # four times the power


def test_a_source_without_accompaniment_is_caught(tmp_path, monkeypatch):
    # a cappella, or a separation that collapsed into one stem: the vocal
    # towers over the backing and the cover would sing over near-silence
    loud, soft = np.ones(16000) * 0.5, np.ones(16000) * 0.01
    monkeypatch.setattr(cover, "read_mono",
                        lambda p, sr=16000: loud if str(p).startswith("vocals") else soft)
    with pytest.raises(cover.CoverError, match="no accompaniment"):
        cover.check_source("vocals.wav", "no_vocals.wav")


def test_each_source_keeps_its_own_download(tmp_path, monkeypatch):
    ran = []
    wrote = []

    def run(argv, env, stage):
        ran.append(argv[0])
        if argv[0] == "ffmpeg":
            wrote.append(argv[-1])
    monkeypatch.setattr(cover, "_run", run)
    cover.download_audio("BV1", tmp_path)
    cover.download_audio("BV2", tmp_path)
    assert ran == ["yt-dlp", "ffmpeg"] * 2  # each source downloads and converts on its own
    assert wrote == [str(tmp_path / "raw.BV1.wav"), str(tmp_path / "raw.BV2.wav")]
    monkeypatch.setattr(cover, "_run", lambda *a: pytest.fail("a finished download is kept"))
    (tmp_path / "raw.BV1.wav").write_bytes(b"x")
    assert cover.download_audio("BV1", tmp_path) == tmp_path / "raw.BV1.wav"


def test_cleanup_takes_every_download_of_a_song(tmp_path):
    for name in ("raw.BV1.m4a", "raw.BV1.wav", "raw.BV9.wav", "full.wav"):
        (tmp_path / name).write_bytes(b"x")
    assert cover.cleanup(tmp_path) == ["raw.BV1.m4a", "raw.BV1.wav", "raw.BV9.wav"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full.wav"]


# ---------- the mix ----------

def test_mix_cuts_both_stems_at_the_same_instant_and_never_delays():
    graph = cover.mix_filter(4.9, 24.9)
    trims = [part.split(",")[0] for part in graph.split("[") if part.startswith("0:a") or part.startswith("1:a")]
    assert trims == ["0:a]atrim=4.900", "1:a]atrim=4.900"]
    assert "adelay" not in graph
    assert f"afade=t=out:st={24.9 - 4.9 - cover.FADE:.3f}" in graph


def test_mix_never_fades_in_more_than_it_has():
    assert "afade=t=out:st=0.000" in cover.mix_filter(4.9, 5.2)


# ---------- rule 1: lead only ----------

def test_lead_must_be_the_main_vocal(tmp_path):
    vocals, lead, harm = (_low(4.0, s) for s in (1, 1, 3))
    harm = harm * 0.1
    paths = [_wav(tmp_path / f"{n}.wav", x) for n, x in (("v", vocals), ("l", lead), ("h", harm))]
    assert cover.check_lead(*paths) == pytest.approx(-20, abs=1.5)


def test_harmony_handed_back_as_lead_is_rejected(tmp_path):
    vocals, other = _low(4.0, 1), _low(4.0, 5) * 0.1
    paths = [_wav(tmp_path / f"{n}.wav", x) for n, x in (("v", vocals), ("l", other), ("h", vocals))]
    with pytest.raises(cover.CoverError, match="neither output to be the singer"):
        cover.check_lead(*paths)


def test_the_main_singer_is_found_by_measurement_not_by_the_output_name(tmp_path):
    vocals, singer, residue = _low(4.0, 1), _low(4.0, 1), _low(4.0, 7) * 0.05
    v = _wav(tmp_path / "v.wav", vocals)
    s = _wav(tmp_path / "s.wav", singer)
    r = _wav(tmp_path / "r.wav", residue)
    # named as the separator names them: "Vocals" holds the singer
    lead, harmony, swapped = cover.order_stems(v, s, r)
    assert (lead, harmony, swapped) == (s, r, False)
    # 七里香, 2026-12-13: the singer came out under "Instrumental"
    lead, harmony, swapped = cover.order_stems(v, r, s)
    assert (lead, harmony, swapped) == (s, r, True)
    assert cover.check_lead(v, lead, harmony) == pytest.approx(-26, abs=1.5)


# ---------- rule 2: in sync ----------

def _bursts(seconds, band, every, seed):
    """Onsets a lag can be read from: sung-like notes inside `band` (15 ms
    attack, short release, a noise floor under everything) at irregular
    times — a regular pulse train looks the same at every period."""
    rng = np.random.default_rng(seed)
    x = 0.003 * rng.standard_normal(int(seconds * SR))
    attack, release = int(0.015 * SR), int(0.04 * SR)
    t = 0.05
    while t < seconds - 0.3:
        n = int(SR * rng.uniform(0.1, 0.2))
        env = np.ones(n)
        env[:attack] = 0.5 - 0.5 * np.cos(np.pi * np.arange(attack) / attack)
        env[-release:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(release) / release)
        f = rng.uniform(*band)
        s = int(t * SR)
        x[s:s + n] += rng.uniform(0.3, 0.9) * np.sin(2 * np.pi * f * np.arange(n) / SR) * env
        t += every * rng.uniform(0.6, 1.4)
    return x


def _backing(seconds=20.0):
    return _bursts(seconds, (60, 110), 0.33, 11)


def _voice(seconds=20.0, seed=12):
    return _bursts(seconds, (200, 900), 0.22, seed)


def _mix(backing, vocal, start=1.2, latency=80, noise=0.003, seed=5):
    """The mix as the filter graph makes it: both chains cut at `start`,
    summed, and everything delayed by the limiter's look-ahead."""
    b, v = int(start * SR), int(start * SR)
    n = len(backing) - b
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    out[latency:] += 0.8 * backing[b:n - latency + b] + 1.1 * vocal[v:n - latency + v]
    return out + noise * rng.standard_normal(n)


def _lead_of(converted, shift=0, noise=0.003):
    """What the original singer sounded like: the converted stem, `shift`
    samples earlier in the file, under a little noise."""
    n = len(converted)
    rng = np.random.default_rng(9)
    return np.roll(converted, shift) + noise * rng.standard_normal(n)


def _files(tmp_path, mixed, backing, converted, lead):
    return tuple(_wav(tmp_path / f"{name}.wav", x) for name, x in
                 (("mix", mixed), ("backing", backing), ("converted", converted), ("lead", lead)))


def test_in_sync_mix_passes_all_three_chains(tmp_path):
    backing, converted = _backing(), _voice()
    mixed = _mix(backing, converted)
    report = cover.check_sync(*_files(tmp_path, mixed, backing, converted, converted), 1.2)
    assert set(report) == {"backing", "vocal", "conversion"}
    for chain, verdict in report.items():
        assert len(verdict["lags_s"]) >= cover.MIN_SYNC_WINDOWS, chain
        assert max(abs(lag) for lag in verdict["lags_s"]) <= 0.01, (chain, verdict)
        assert verdict["off"] == []


@pytest.mark.parametrize("latency", [0, 80, 192])
def test_limiters_lookahead_is_found_and_does_not_count_as_a_lag(tmp_path, latency):
    backing, converted = _backing(), _voice()
    mixed = _mix(backing, converted, latency=latency)
    left, delay = cover._without_backing(cover.read_mono(_wav(tmp_path / "m.wav", mixed)),
                                         cover.read_mono(_wav(tmp_path / "b.wav", backing[int(1.2 * SR):])), SR)
    assert delay == latency


def test_vocal_late_in_the_mix_is_rejected(tmp_path):
    backing, converted = _backing(), _voice()
    late = np.concatenate([np.zeros(int(0.2 * SR)), converted])[: len(converted)]
    with pytest.raises(cover.CoverError, match="vocal is not provably in sync.*read off.*0.2"):
        cover.check_sync(*_files(tmp_path, _mix(backing, late), backing, converted, converted), 1.2)


def test_backing_late_in_the_mix_is_rejected(tmp_path):
    backing, converted = _backing(), _voice()
    late = np.concatenate([np.zeros(int(0.15 * SR)), backing])[: len(backing)]
    with pytest.raises(cover.CoverError, match="backing is not provably in sync.*read off"):
        cover.check_sync(*_files(tmp_path, _mix(late, converted), backing, converted, converted), 1.2)


def test_vocal_that_keeps_its_lead_in_is_rejected(tmp_path):
    """The first cover's bug: the vocal kept the lines before the chorus while
    the backing started at it, about 5 s apart."""
    backing, converted = _backing(), _voice()
    chorus = int(1.2 * SR)
    mixed = _mix(backing, converted)
    mixed[80:] += 1.1 * (converted[: len(mixed) - 80] - converted[chorus:len(mixed) - 80 + chorus])
    with pytest.raises(cover.CoverError, match="vocal is not provably in sync"):
        cover.check_sync(*_files(tmp_path, mixed, backing, converted, converted), 1.2)


def test_silent_vocal_chain_is_rejected(tmp_path):
    backing, converted = _backing(), _voice()
    with pytest.raises(cover.CoverError, match="vocal is not provably in sync"):
        cover.check_sync(*_files(tmp_path, _mix(backing, converted * 0), backing, converted, converted), 1.2)


@pytest.mark.parametrize("shift, passes", [(int(0.06 * SR), True), (int(0.3 * SR), False)])
def test_conversion_may_sit_a_little_ahead_of_the_singer_but_not_a_lot(tmp_path, shift, passes):
    backing, converted = _backing(), _voice()
    files = _files(tmp_path, _mix(backing, converted), backing, converted, _lead_of(converted, shift))
    if passes:
        assert max(abs(l) for l in cover.check_sync(*files, 1.2)["conversion"]["lags_s"]) <= 0.07
    else:
        with pytest.raises(cover.CoverError, match="converted singing is not provably in sync.*read off.*0.3"):
            cover.check_sync(*files, 1.2)


def test_a_cover_too_short_to_measure_is_rejected(tmp_path):
    backing, converted = _backing(3.0), _voice(3.0)
    with pytest.raises(cover.CoverError, match="too short"):
        cover.check_sync(*_files(tmp_path, _mix(backing, converted), backing, converted, converted), 1.2)


def test_a_short_excerpt_is_judged_over_what_it_has():
    # a verse excerpt is often 8-12s: shorter than the 15s window, still sung.
    # It is judged in one window over the whole cut, not rejected whole (live
    # 2026-12-15: 告白气球's 8.8s excerpt died at its own diction check).
    assert cover.judge_plan(int(4.0 * SR), SR) is None  # too little singing at all
    starts, width = cover.judge_plan(int(8.8 * SR), SR)
    assert width == int(8.8 * SR) and starts == [0]
    starts, width = cover.judge_plan(int(40.0 * SR), SR)
    assert width == int(15.0 * SR) and len(starts) == 8
    assert starts[0] == 0 and starts[-1] == int(25.0 * SR)  # spread over the slack


def test_correlation_is_normalized_and_sharp():
    backing, converted = _backing(), _voice()
    mixed = _mix(backing, converted, noise=0.0)
    rows = cover.lag_windows(mixed, backing, 1.2 + 80 / SR, 40, 160)
    assert rows and all(-1 <= peak <= 1 for peak, _lag, _second in rows)
    assert rows[0][0] > 0.8 and rows[0][2] < 0.4 and abs(rows[0][1]) <= 0.01


def test_judge_needs_clear_windows_that_agree():
    inside = (0.9, 0.0, 0.2)      # peak, lag, runner-up
    outside = (0.9, 0.5, 0.2)
    buried = (0.9, 0.5, 0.85)     # another position matches nearly as well
    assert cover.judge("x", [inside] * 4 + [outside], 0.04)["lags_s"] == [0.0] * 4  # one stray window
    for rows in ([inside], [outside] * 3, [inside, outside, outside], [buried] * 5, []):
        with pytest.raises(cover.CoverError, match="not provably in sync"):
            cover.judge("x", rows, 0.04)


def test_a_trace_of_noise_in_a_pause_is_not_an_onset():
    """Live 2026-12-13 20:11, 神话: the stems are silent between the lines, and
    the step out of silence into a trace of noise was read as the loudest onset
    of the song — louder than any note — so in place singing read 0.4 s late."""
    x = np.zeros(12 * SR)
    t, n = 5.0, int(0.15 * SR)  # a note
    s = int(t * SR)
    env = np.ones(n)
    env[:int(0.015 * SR)] = 0.5 - 0.5 * np.cos(np.pi * np.arange(int(0.015 * SR)) / int(0.015 * SR))
    x[s:s + n] += 0.6 * np.sin(2 * np.pi * 440 * np.arange(n) / SR) * env
    x[int(3.5 * SR):int(3.52 * SR)] = 1e-5 * np.random.default_rng(1).standard_normal(int(0.02 * SR))
    on = cover._onsets(x, 300, 8000)
    note = on[490:530].max()
    pause = on[340:380].max()
    assert note > 3 and pause < 0.25 * note


# ---------- only a passing mix is named cover.wav ----------

def _stubs(monkeypatch, sync=cover.CoverError("x")):
    lines = [(1, "a"), (9, "b"), (17, "c"), (25, "d"), (33, "e"), (41, "f"),
             (49, "b"), (57, "c"), (65, "d"), (73, "e"), (81, "g")]
    done = []

    def stage(name, result):
        def run(*args, **kwargs):
            done.append(name)
            return result
        monkeypatch.setattr(cover, name, run)

    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: ("mid", q))
    monkeypatch.setattr(cover, "fetch_lrc", lambda mid, timeout=30: lines)
    monkeypatch.setattr(cover, "browser", lambda: None)
    monkeypatch.setattr(cover, "bili_search", lambda q, o, title="": ["BV1"])
    stage("check_source", -3.0)
    monkeypatch.setattr(cover, "download_audio", lambda bvid, out: out / f"raw.{bvid}.wav")
    monkeypatch.setattr(cover, "media_duration", lambda p: 200.0)
    monkeypatch.setattr(cover, "slice_audio", lambda *a: None)
    stage("separate", (Path("/s/vocals.wav"), Path("/s/no_vocals.wav")))
    stage("lead_only", (Path("/s/lead.wav"), Path("/s/harmony.wav")))
    monkeypatch.setattr(cover, "order_stems", lambda v, l, h: (l, h, False))
    stage("check_lead", -18.5)
    stage("convert", Path("/s/vc.wav"))
    stage("check_diction", {"cer": 0.1, "windows": 8, "skipped": False})

    def mix(vocal, backing, start, out):
        done.append("mix")
        out.write_text("mix")
        return out

    def finish(*args):
        done.append("finish")
        args[-1].write_text("full")
        return args[-1]

    monkeypatch.setattr(cover, "mix", mix)
    monkeypatch.setattr(cover, "finish", finish)
    monkeypatch.setattr(cover, "make_intro", lambda name, out, tc: done.append(f"intro:{name}"))
    if isinstance(sync, Exception):
        monkeypatch.setattr(cover, "check_sync", lambda *a: (_ for _ in ()).throw(sync))
    else:
        monkeypatch.setattr(cover, "check_sync", lambda *a: sync)
    return done


def test_passing_mix_is_promoted_and_reported(tmp_path, monkeypatch):
    done = _stubs(monkeypatch, sync={"backing": {"lags_s": [0.0], "off": []},
                                     "vocal": {"lags_s": [0.0, 0.01], "off": []}})
    final, report = cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    assert final.name == "full.wav" and final.exists()
    area = tmp_path / "out" / "excerpt"
    assert final.parent == area  # the excerpt keeps to its own directory
    assert not (area / "cover-unchecked.wav").exists()
    assert report["scope"] == "excerpt"
    assert report["sync"] == {"backing": {"lags_s": [0.0], "off": []},
                              "vocal": {"lags_s": [0.0, 0.01], "off": []}}
    assert report["harmony_removed_db"] == -18.5
    assert json.loads((area / "report.json").read_text())["song"] == "我的歌声里 曲婉婷"
    # harmonies go before the voice conversion, the sync check after the mix
    assert done.index("lead_only") < done.index("check_lead") < done.index("convert") < done.index("mix")
    # the intro names the song, not the artist it was searched with
    assert "intro:我的歌声里" in done


def test_the_whole_song_lands_in_its_own_directory(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    final, report = cover.render("我的歌声里 曲婉婷", tmp_path / "out", whole=True)
    area = tmp_path / "out" / "full"
    assert final.parent == area
    assert report["scope"] == "full"
    assert report["out"] == str(area)
    assert report["cut"]["entry"] is None


def test_failing_mix_is_never_named_cover(tmp_path, monkeypatch):
    _stubs(monkeypatch)
    with pytest.raises(cover.CoverError):
        cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    area = tmp_path / "out" / "excerpt"
    assert (area / "cover-unchecked.wav").exists()
    assert not any((area / n).exists() for n in ("cover.wav", "full.wav", "report.json"))


# ---------- the conversion is judged before it is sung ----------

def test_cer_counts_edits_over_the_longest_reading():
    assert cover.cer("你存在我深深的脑海里", "你存在我深深的脑海里") == 0.0
    # one word garbled: edits over the longer of the two readings
    assert cover.cer("你存在我深深的脑海里", "你存在我深深的脑海你") == pytest.approx(1 / 10)
    assert cover.cer("完全不同的一句话", "毫无关系另一句") > 0.5
    # spacing and full/half width are not mishearing
    assert cover.cer("你存在 我深深的脑海里", "你存在我深深的脑海里") == 0.0


def test_a_garbled_take_is_made_again_and_the_better_one_sung(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    verdicts = iter([{"cer": 0.5, "windows": 8}, {"cer": 0.1, "windows": 8}])
    takes = iter([(tmp_path / "vc1.wav"), (tmp_path / "vc2.wav")])
    for p in takes:
        p.write_bytes(b"take")
    takes = iter([(tmp_path / "vc1.wav"), (tmp_path / "vc2.wav")])
    monkeypatch.setattr(cover, "check_diction",
                        lambda lead, conv, tc: verdicts.__next__())
    monkeypatch.setattr(cover, "convert", lambda lead, out, tc: takes.__next__())
    final, report = cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    assert report["diction"] == {"cer": 0.1, "windows": 8}  # take 2 wins
    assert report["out"] == str(tmp_path / "out" / "excerpt")


def test_the_chorus_take_is_sung_when_it_holds(tmp_path, monkeypatch):
    done = _stubs(monkeypatch, sync={})
    sliced = []

    def slice_audio(source, start, length, out):
        sliced.append(round(start, 3))
    monkeypatch.setattr(cover, "slice_audio", slice_audio)
    final, report = cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    # _stubs' lyrics: the chorus group starts at 9.0s, its warmup at 1.0s
    assert report["chosen"] == "chorus"
    assert report["cut"]["entry"] == pytest.approx(9.0)
    assert report["source"] == {"bvid": "BV1", "vocal_db": -3.0}
    assert sliced == [round(1.0 - cover.HEADROOM, 3)]  # sliced once, at the chorus
    assert done.count("separate") == 1  # the verse was never made


def test_a_weak_chorus_falls_back_to_the_verse(tmp_path, monkeypatch):
    done = _stubs(monkeypatch, sync={})
    # 0.5 on take 1, 0.4 on the re-roll (better, still garbled): too weak to
    # sing, on both the chorus and then the verse — but the verse is the last
    # cut, so its 0.4 is a take the ear may yet clear, and it is finished
    verdicts = iter([{"cer": 0.5, "windows": 8}, {"cer": 0.4, "windows": 8}] * 2)

    def convert(lead, out, tc):
        (tmp_path / "vc.wav").write_bytes(b"take")  # each take lands at its path
        return tmp_path / "vc.wav"
    monkeypatch.setattr(cover, "check_diction",
                        lambda lead, conv, tc: verdicts.__next__())
    monkeypatch.setattr(cover, "convert", convert)
    sliced = []

    def slice_audio(source, start, length, out):
        sliced.append(round(start, 3))
    monkeypatch.setattr(cover, "slice_audio", slice_audio)
    final, report = cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    assert report["chosen"] == "verse"
    assert report["cut"]["entry"] == pytest.approx(1.0)  # _stubs' opening line
    assert len(sliced) == 2  # the chorus, then the verse's own slice
    assert done.count("separate") == 2  # and its own stems
    assert report["diction"]["cer"] == 0.4


def test_a_take_no_retry_can_save_is_refused(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    # chorus take weak (0.5/0.6), so the verse is tried; weak there too —
    # and on the last cut there is nowhere to fall: Rule 5 refuses it
    verdicts = iter([{"cer": 0.5, "windows": 8}, {"cer": 0.6, "windows": 8}] * 2)
    (tmp_path / "vc.wav").write_bytes(b"take")
    monkeypatch.setattr(cover, "check_diction",
                        lambda lead, conv, tc: verdicts.__next__())
    monkeypatch.setattr(cover, "convert", lambda lead, out, tc: tmp_path / "vc.wav")
    with pytest.raises(cover.CoverError, match="not provably clear"):
        cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    # the take is finished and left for the operator's ear, not thrown away:
    # the render still fails, so the bot never sings it unheard (Rule 5)
    area = tmp_path / "out" / "excerpt"
    assert (area / "full.wav").exists() and (area / "report.json").exists()
    report = json.loads((area / "report.json").read_text())
    assert report["chosen"] == "verse"  # it got that far: the chorus was dropped first
    pending = cover.pending_reviews(tmp_path)  # names.json sits beside out/, the song dir
    assert [p["song"] for p in pending] == ["我的歌声里 曲婉婷"]
    # take 1 (the better one) is back at its path: the mix never reads the
    # second take under the first take's score
    assert (tmp_path / "vc.wav").exists() and not (area / "vc-take1.wav").exists()


# ---------- stages cannot hang, and never wait on a model hub ----------

def test_stage_past_its_deadline_is_a_rejection(monkeypatch):
    monkeypatch.setitem(cover.DEADLINE, "mix", 0.3)
    with pytest.raises(cover.CoverError, match="did not finish within"):
        cover._run(["sleep", "5"], cover._STEM_ENV, "mix")


def test_failing_stage_reports_its_error_tail():
    with pytest.raises(cover.CoverError, match="stage 'mix' failed"):
        cover._run(["false"], cover._STEM_ENV, "mix")


def test_unknown_stage_name_is_a_bug_not_a_hang():
    with pytest.raises(KeyError):
        cover._run(["true"], cover._STEM_ENV, "no-such-stage")


@pytest.mark.parametrize("stage", ["separate", "lead_only", "convert"])
def test_model_stages_run_offline(tmp_path, monkeypatch, stage):
    seen = {}

    def fake_run(argv, check, capture_output, env, timeout, cwd=None):
        seen.update(argv=argv, env=env, timeout=timeout, cwd=cwd)
        return type("R", (), {"stderr": b""})()

    monkeypatch.setattr(cover.subprocess, "run", fake_run)
    if stage == "separate":
        cover.separate(tmp_path / "cut.wav", tmp_path)
    elif stage == "lead_only":
        cover.lead_only(tmp_path / "vocals.wav", tmp_path)
    else:
        monkeypatch.setattr(cover, "newest", lambda d, g: d / "vc_1.wav")
        # a one-stretch ask: the splitting math is not this test's object
        monkeypatch.setattr(cover, "read_mono", lambda p, sr=16000: np.zeros(1))
        cover.convert(tmp_path / "lead.wav", tmp_path)
    assert seen["env"]["HF_HUB_OFFLINE"] == "1"
    assert seen["timeout"] == cover.DEADLINE[{"separate": "demucs", "lead_only": "lead", "convert": "convert"}[stage]]
    if stage == "convert":
        # Seed-VC finds its model cache relative to its working directory
        assert seen["cwd"] == cover.TOOLCHAIN.seedvc_dir

# ---------- one directory per song ----------

def test_only_letters_digits_and_cjk_can_name_a_directory():
    assert cover.song_key("我的歌声里 曲婉婷") == "我的歌声里曲婉婷"
    assert cover.song_key(" ../etc/passwd; rm ") == "etcpasswdrm"
    assert cover.song_key("A/B") == "AB"
    assert len(cover.song_key("歌" * 99)) == 40
    with pytest.raises(cover.CoverError, match="not a song name"):
        cover.song_key("../..")


def test_cached_cover_needs_both_the_file_and_its_verdict(tmp_path):
    song = tmp_path / "晴天"
    whole = song / "full"
    whole.mkdir(parents=True)
    assert cover.cached("晴天", root=tmp_path) is None
    (whole / "full.wav").write_bytes(b"x")
    assert cover.cached("晴天", root=tmp_path) is None  # no report: not verified
    (whole / "report.json").write_text("{}")
    # a report that does not vouch for its shape is not the song asked
    assert cover.cached("晴天", root=tmp_path) is None
    (whole / "report.json").write_text(json.dumps({"scope": "full"}))
    # the excerpt ask does not ride on the whole song, nor the other way
    assert cover.cached("晴天", root=tmp_path) is None
    assert cover.cached("晴天", root=tmp_path, whole=True) == whole / "full.wav"
    assert cover.cached("晴 天", root=tmp_path, whole=True) == whole / "full.wav"
    assert cover.cached("听海", "晴天", root=tmp_path, whole=True) == whole / "full.wav"
    excerpt = song / "excerpt"
    excerpt.mkdir()
    (excerpt / "full.wav").write_bytes(b"x")
    (excerpt / "report.json").write_text(json.dumps({"scope": "excerpt"}))
    assert cover.cached("晴天", root=tmp_path) == excerpt / "full.wav"
    assert cover.cached("晴天", root=tmp_path, whole=True) == whole / "full.wav"


def test_a_cover_answers_under_the_catalogs_name_too(tmp_path):
    area = tmp_path / "稻香周杰伦" / "excerpt"
    area.mkdir(parents=True)
    (area / "full.wav").write_bytes(b"x")
    (area / "report.json").write_text(json.dumps({"scope": "excerpt"}))
    # no names.json at all: only the catalog's name says where the song sits.
    # Without it the ask re-renders a cover one directory over (live
    # 2026-12-16: 豆浆油条 was made twice over while the better take sat by)
    assert cover.cached("来首稻香", root=tmp_path) is None
    assert cover.cached("来首稻香", named="稻香 周杰伦", root=tmp_path) == area / "full.wav"


def test_a_song_is_the_one_qq_names_however_it_was_typed(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: ("mid", "稻香 周杰伦"))
    final, report = cover.render("周杰伦的稻香", tmp_path / "周杰伦的稻香")
    assert report["song"] == "稻香 周杰伦" and report["canonical"] == "稻香周杰伦"
    # the bare title is the same song: found, not made again
    made = []
    monkeypatch.setattr(cover, "download_audio", lambda *a: made.append(1))
    again, _ = cover.render("稻香", tmp_path / "稻香")
    assert again == final and made == [] and not (tmp_path / "稻香").exists()
    assert cover.cached("稻香", root=tmp_path) == final
    assert cover.cached("唱一首稻香", "稻香", root=tmp_path) == final
    # made twice before it was filed (two phrasings, no index yet): heard once
    for name in ("稻香",):
        dup = tmp_path / name / "full"
        dup.mkdir(parents=True)
        (dup / "full.wav").write_bytes(b"x")
        (dup / "report.json").write_text(json.dumps({"song": name, "canonical": "稻香周杰伦"}))
    assert [p["key"] for p in cover.pending_reviews(root=tmp_path)] == ["周杰伦的稻香"]
    # one verdict per song, under whichever name it is asked
    cover.record_review("周杰伦的稻香", True, root=tmp_path)
    assert cover.review_verdict("稻香", root=tmp_path) is True
    assert cover.review_verdict("晴天", root=tmp_path) is None


def _old_cover(root, name, *, evidence=True, chorus=True):
    d = root / name
    d.mkdir(parents=True)
    report = {"song": name,
              "cut": ({"start": 53.05, "chorus": 58.16, "end": 80.34} if chorus
                      else {"start": 0.0, "end": 210.0}),
              "harmony_removed_db": -12.5,
              "sync": {"conversion": {"lags_s": [0.0], "off": []}} if evidence else {}}
    (d / "report.json").write_text(json.dumps(report, ensure_ascii=False))
    (d / "full.wav").write_bytes(b"full")
    (d / "cover.wav").write_bytes(b"cover")
    return d


def test_a_middling_take_wants_the_ear(tmp_path):
    shape = cover.work_dir("豆浆油条 林俊杰", tmp_path) / "excerpt"
    shape.mkdir(parents=True)
    (shape / "full.wav").write_bytes(b"x")
    stamp = {"scope": "excerpt", "diction": {"cer": 0.36, "windows": 8}}
    (shape / "report.json").write_text(json.dumps(stamp))
    # over MAX_CER but not past CER_GIVE_UP: nobody's to send unheard
    assert cover.wants_the_ear("豆浆油条 林俊杰", root=tmp_path) is True
    assert cover.wants_the_ear("林俊杰的豆浆油条", root=tmp_path) is False  # its own dir only
    # clear diction goes out on its own, and so does an unchecked one
    (shape / "report.json").write_text(
        json.dumps({**stamp, "diction": {"cer": 0.1, "windows": 8}}))
    assert cover.wants_the_ear("豆浆油条 林俊杰", root=tmp_path) is False
    (shape / "report.json").write_text(
        json.dumps({**stamp, "diction": {"cer": 0.4, "windows": 8, "skipped": True}}))
    assert cover.wants_the_ear("豆浆油条 林俊杰", root=tmp_path) is False
    assert cover.wants_the_ear("没唱过的歌", root=tmp_path) is False


def test_old_covers_move_into_today_layout_only_on_iron_evidence(tmp_path):
    plain = _old_cover(tmp_path, "豆浆油条林俊杰")
    silent = _old_cover(tmp_path, "无铁证歌", evidence=False)
    odd = _old_cover(tmp_path, "形状不明歌", chorus=False)
    # a dry run says what would move and touches nothing
    lines = cover.migrate_old(tmp_path)
    assert any("would move" in l for l in lines if l.startswith("豆浆油条林俊杰"))
    assert any(l.startswith("无铁证歌") and "left as it is" in l for l in lines)
    assert any(l.startswith("形状不明歌") and "left as it is" in l for l in lines)
    assert (plain / "full.wav").exists()  # nothing has moved yet
    # apply: the evidenced one moves, the others do not
    lines = cover.migrate_old(tmp_path, apply=True)
    area = plain / "excerpt"
    report = json.loads((area / "report.json").read_text())
    assert report["scope"] == "excerpt" and report["chosen"] == "chorus"
    assert report["migrated"] and report["harmony_removed_db"] == -12.5  # kept as it was
    assert (area / "full.wav").exists() and (area / "cover.wav").exists()
    assert not (plain / "full.wav").exists()
    for d in (silent, odd):
        assert (d / "full.wav").exists() and not (d / "excerpt").exists()
    # the old take is a cover again, answerable by its name
    assert cover.cached("豆浆油条林俊杰", root=tmp_path) == area / "full.wav"
    # a second run moves nothing again: the product is no longer flat
    assert not any(l.startswith("豆浆油条林俊杰") for l in cover.migrate_old(tmp_path, apply=True))


def test_qq_hit_must_be_the_song_asked_for():
    def hit(title, *singers):
        return {"songname": title, "singer": [{"name": s} for s in singers]}
    # QQ answers anything with its ten nearest songs; none of these is the song
    assert cover._is_the_song("晴天", hit("晴天", "周杰伦"))
    assert cover._is_the_song("晴天 周杰伦", hit("晴天 (Live)", "周杰伦"))
    assert cover._is_the_song("周杰伦的稻香", hit("稻香", "周杰伦"))
    assert cover._is_the_song("我的歌声里 曲婉婷", hit("我的歌声里", "曲婉婷", "李代沫"))
    assert not cover._is_the_song("晴天", hit("晴", "周杰伦"))
    assert not cover._is_the_song("的好听", hit("说得好听", "某人"))
    assert not cover._is_the_song("周杰伦的稻香", hit("稻香", "林俊杰"))
    # the way people actually type it, around the name
    song = hit("青花瓷", "周杰伦")
    # the bare name, or with a singer named: QQ's answer as typed
    for asked in ("周杰伦的 青花瓷", "《青花瓷》", "周杰伦的《青花瓷》", "周杰伦青花瓷", "《青花瓷》 周杰伦"):
        assert cover._is_the_song(asked, song), asked
    # with words around it: found once QQ is asked by the name alone
    for asked in ("青花瓷吧", "想听青花瓷", "来一首青花瓷", "唱一下青花瓷", "青花瓷 那首歌",
                  "周杰伦 青花瓷 那首"):
        assert not cover._is_the_song(asked, song), asked
        assert cover._is_the_song(asked, song, asked_alone=True), asked
    assert cover._is_the_song("Hey Jude", hit("Hey Jude (Remastered)", "The Beatles"))
    assert cover._is_the_song("周杰伦的床边故事", hit("周杰伦的床边故事", "周杰伦"))
    assert cover._is_the_song("周杰伦", hit("稻香", "周杰伦"))  # a singer alone
    # ... and still nobody else's song
    assert not cover._is_the_song("周杰伦的 稻香", hit("稻香", "林俊杰"))
    assert not cover._is_the_song("晴天 的 好听", hit("说得好听", "某人"))
    assert not cover._is_the_song("说爱你", hit("爱你", "周杰伦"))  # a longer title of its own
    assert not cover._is_the_song("我爱的人", hit("爱", "小虎队"))
    assert cover._is_the_song("稻香", hit("稻香", "林俊杰"))  # no singer named: any singer will do
    # QQ's own title for somebody's version is a song of its own
    assert not cover._is_the_song("艾辰 错位时空", hit("艾辰《错位时空》", "谷梁小璇"))
    # asked as typed, a podcast of the same name is not taken over the song
    podcast = hit("青花瓷", "某个播客")
    assert not cover._is_the_song("青花瓷 这首歌", podcast)  # as typed: not the bare name
    assert not cover._is_the_song("青花瓷吧", podcast)
    assert not cover._is_the_song("周杰伦的青花瓷", podcast)  # names a singer, not this hit's
    assert cover._is_the_song("青花瓷", podcast)  # the bare name: QQ's first answer stands
    assert cover._is_the_song("周杰伦的稻香", hit("稻香", "周杰伦"))  # a singer named, 的 between
    # what QQ is asked
    assert [cover._core(q) for q in ("来一首青花瓷吧", "想听青花瓷", "青花瓷 这首歌", "  《青花瓷》 ")] == [
        "青花瓷", "青花瓷", "青花瓷", "《青花瓷》"]
    assert cover._core("一次就好") == "就好"  # found by its own name: asked as typed first
    assert cover._core("周杰伦的 青花瓷") == "周杰伦的 青花瓷"


def test_junk_request_never_renders_whatever_qq_answers_first(monkeypatch):
    monkeypatch.setattr(cover, "http_json", lambda *a, **k: {"data": {"song": {"list": [
        {"songname": "第846章 ：帝级星兽", "songmid": "m1", "singer": []}]}}})
    with pytest.raises(cover.CoverError, match="no such song on QQ"):
        cover.qq_find_song("的好听")


def test_both_readings_of_a_cut_off_word_are_tried(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    looked = []

    def find(q, timeout=30):
        looked.append(q)
        if q == "一站":
            raise cover.CoverError("no such song on QQ")
        return "mid", q

    monkeypatch.setattr(cover, "qq_lookup", find)
    final, report = cover.render("一站", tmp_path / "一站", alt="下一站")
    assert looked == ["一站", "下一站"]  # 下 was the title's first character
    assert report["song"] == "下一站" and final.parent == tmp_path / "下一站" / "excerpt"
    looked.clear()
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: looked.append(q) or ("mid", q))
    cover.render("孤勇者", tmp_path / "out", alt="个孤勇者")
    assert looked == ["孤勇者"]  # the plain reading is a song: the other is not tried
    # a real verdict on the first reading is final: no second reading
    monkeypatch.setattr(cover, "fetch_lrc", lambda mid, timeout=30: (_ for _ in ()).throw(cover.CoverError("LRC too sparse")))
    with pytest.raises(cover.CoverError, match="LRC too sparse"):
        cover.render("一站", tmp_path / "一站", alt="下一站")
    # neither reading is a song
    monkeypatch.setattr(cover, "fetch_lrc", lambda mid, timeout=30: [])
    monkeypatch.setattr(cover, "qq_lookup", find)
    with pytest.raises(cover.CoverError, match="no such song"):
        cover.render("一站", tmp_path / "一站", alt="一站")


def test_lyrics_the_screen_refuses_are_never_sung(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    with pytest.raises(cover.CoverError, match="did not pass the content screen"):
        cover.render("我的歌声里 曲婉婷", tmp_path / "out", screen=lambda text: False)
    assert not (tmp_path / "out" / "cut.wav").exists()


def _scratch(out: Path) -> None:
    """What the stages leave behind in a song's directory."""
    (out / "sep" / "cut").mkdir(parents=True)
    (out / "sep" / "cut" / "no_vocals.wav").write_bytes(b"x")
    (out / "vc").mkdir()
    (out / "vc" / "vc_a.wav").write_bytes(b"x")
    for name in ("raw.m4a", "raw.wav", "raw.BV1.m4a", "raw.BV1.wav", "raw.BV2.wav", "cut.wav"):
        (out / name).write_bytes(b"x")


def test_finished_render_leaves_only_the_cover_and_the_report(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    out = tmp_path / "out" / "excerpt"
    _scratch(out)
    (out / "not-the-pipelines.txt").write_text("left alone")
    cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["excerpt"]
    assert sorted(p.name for p in out.iterdir()) == [
        "cover.wav", "full.wav", "not-the-pipelines.txt", "report.json"]
    assert json.loads((out / "report.json").read_text())["sync"] == {}


def test_failed_render_keeps_its_scratch(tmp_path, monkeypatch):
    _stubs(monkeypatch)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "cut.wav").write_bytes(b"x")
    with pytest.raises(cover.CoverError):
        cover.render("我的歌声里 曲婉婷", tmp_path / "out")
    assert (tmp_path / "out" / "cut.wav").exists()


# ---------- review: a new song reaches a group only once the operator has heard it ----------

def test_cover_waits_for_a_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    assert cover.review_verdict("我的歌声里") is None
    for name in ("我的歌声里曲婉婷", "我们的歌"):
        shape = tmp_path / name / "excerpt"
        shape.mkdir(parents=True)
        (shape / "full.wav").write_bytes(b"x")
        (shape / "report.json").write_text(json.dumps({"song": name, "seconds": 27.5}))
    assert cover.pending_reviews() == [
        {"key": "我们的歌", "song": "我们的歌", "full": str(tmp_path / "我们的歌" / "excerpt" / "full.wav"),
         "seconds": 27.5},
        {"key": "我的歌声里曲婉婷", "song": "我的歌声里曲婉婷",
         "full": str(tmp_path / "我的歌声里曲婉婷" / "excerpt" / "full.wav"), "seconds": 27.5}]
    assert cover.main(["approve", "我的歌声里"]) == 0
    assert cover.review_verdict("我的歌声里 曲婉婷") is True
    assert cover.main(["reject", "我们的歌"]) == 0
    assert cover.review_verdict("我们的歌") is False
    assert cover.pending_reviews() == []


def test_a_verdict_must_name_exactly_one_pending_cover(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    for name in ("我的歌声里曲婉婷", "我的未来不是梦"):
        shape = tmp_path / name / "excerpt"
        shape.mkdir(parents=True)
        (shape / "full.wav").write_bytes(b"x")
        (shape / "report.json").write_text(json.dumps({"song": name}))
    assert cover.main(["approve", "不存在的歌"]) == 1       # nothing matches
    assert cover.main(["approve", "我的"]) == 1                # two match
    assert cover.main(["approve", "我的歌声"]) == 0          # exactly one
    assert cover.review_verdict("我的歌声里曲婉婷") is True
    assert cover.review_verdict("我的未来不是梦") is None
    assert cover.main(["approve", "我的歌声"]) == 1          # already judged: not pending
    assert cover.main(["pending"]) == 0
    assert "我的未来不是梦" in capsys.readouterr().out


def test_the_command_never_sings_lyrics_the_filter_blocks(tmp_path, monkeypatch, capsys):
    lines = [(1, "a"), (9, "b"), (17, "c"), (25, "d"), (33, "e"), (41, "f"),
             (49, "b"), (57, "c"), (65, "d"), (73, "e"), (81, "g")]
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: ("mid", q))
    for refused, lyric in ((True, lines[:1] + [(9, "代开发票")] + lines[2:]), (False, lines)):
        _stubs(monkeypatch, sync={})
        monkeypatch.setattr(cover, "fetch_lrc", lambda mid, lyric=lyric, timeout=30: lyric)
        rc = cover.main(["render", "我的歌声里 曲婉婷"])
        if refused:
            assert rc == 1 and "content screen" in capsys.readouterr().out
            assert not cover.work_dir("我的歌声里 曲婉婷", tmp_path).exists()
        else:
            assert rc == 0 and capsys.readouterr().out.strip().endswith("full.wav")


def test_a_song_that_could_not_be_made_is_not_tried_again_that_day(tmp_path, monkeypatch):
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    assert cover.known_failure("七里香") == ""
    cover.note_failure("七里香", "no suitable bilibili source", now=1000.0)
    assert cover.known_failure("七里香", now=1000.0 + cover.FAILURE_MEMORY - 1) == "no suitable bilibili source"
    assert cover.known_failure("七里香", now=1000.0 + cover.FAILURE_MEMORY + 1) == ""  # a day later: worth another try
    assert cover.known_failure("晴天", now=1000.0) == ""


def test_a_dropped_download_does_not_keep_a_song_down_for_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    reason = "stage 'download' failed (1): ERROR:"
    cover.note_failure("稻香", reason, now=1000.0)
    assert cover.known_failure("稻香", now=1000.0 + 60) == reason  # just failed: not at once again
    assert cover.known_failure("稻香", now=1000.0 + cover.MACHINE_MEMORY + 1) == ""  # a quarter later: worth another try
    cover.note_failure("晴天", "the source has no singing", now=1000.0)  # the song's own doing
    assert cover.known_failure("晴天", now=1000.0 + cover.MACHINE_MEMORY + 1) == "the source has no singing"


def test_a_take_that_did_not_land_in_time_does_not_keep_a_song_down_for_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(cover, "TOOLCHAIN", cover.Toolchain(work_root=str(tmp_path)))
    reason = "converted singing is not provably in sync: 3 of 13 windows hold within 120 ms"
    cover.note_failure("神话", reason, now=1000.0)
    assert cover.known_failure("神话", now=1000.0 + 60) == reason  # just failed: not at once again
    assert cover.known_failure("神话", now=1000.0 + cover.MACHINE_MEMORY + 1) == ""  # the next take is another take


# ---------- the second catalog ----------
REAL_NETEASE = cover.netease_lookup  # the module-wide stand-in is in its place by now

def _netease(*songs):
    return {"code": 200, "result": {"songs": [
        {"id": 50 + i, "name": name, "artists": [{"name": a} for a in artists]} for i, (name, artists) in enumerate(songs)]}}


def test_netease_is_asked_only_for_a_hit_named_exactly_the_song(monkeypatch):
    asked = []
    monkeypatch.setattr(cover, "http_json", lambda url, referer="", timeout=30:
                        asked.append(url) or _netease(
                            ("告白气球（Cover 周杰伦）", ["德芙"]), ("告白气球", ["沈幼楚"]),
                            ("告白气球", ["周杰伦"]), ("告白气球（双声道版）", ["唐公子"])))
    assert REAL_NETEASE("周杰伦的告白气球") == ("ne:52", "告白气球 周杰伦")
    assert "type=1" in asked[0] and "s=%E5%91%A8%E6%9D%B0%E4%BC%A6%E7%9A%84%E5%91%8A%E7%99%BD%E6%B0%94%E7%90%83" in asked[0]
    with pytest.raises(cover.CoverError, match="no such song on QQ or NetEase"):
        REAL_NETEASE("周杰伦的稻香")
    assert REAL_NETEASE("来一首告白气球") == ("ne:51", "告白气球 沈幼楚")  # the first clean hit, whoever sings it


def test_netease_lyrics_come_by_its_own_id(monkeypatch):
    seen = []
    monkeypatch.setattr(cover, "http_json", lambda url, referer="", timeout=30:
                        seen.append(url) or ({"lrc": {"lyric": "".join(f"[00:{i:02d}.00]这一行字够长了\n" for i in range(12))}}
                                      if "163.com" in url else {"lyric": ""}))
    lines = cover.fetch_lrc("ne:418603077")
    assert lines[0] == (0.0, "这一行字够长了") and len(lines) == 12
    assert seen == ["https://music.163.com/api/song/lyric?id=418603077&lv=1"]
    with pytest.raises(cover.CoverError, match="LRC too sparse"):
        cover.fetch_lrc("002qU5aY3Qu24y")  # QQ songs keep asking QQ
    assert "fcg_query_lyric_new.fcg?songmid=002qU5aY3Qu24y" in seen[1] and "163.com" not in seen[1]


def test_qq_is_asked_first_and_netease_only_when_qq_has_no_such_song(monkeypatch):
    calls = []
    def no_song(q, timeout=30):
        calls.append("qq")
        raise cover.CoverError("no such song on QQ (nothing clean)")
    monkeypatch.setattr(cover, "qq_lookup", no_song)
    monkeypatch.setattr(cover, "netease_lookup", lambda q, timeout=10: calls.append("ne") or ("ne:1", "稻香 周杰伦"))
    assert cover.lookup("稻香") == ("ne:1", "稻香 周杰伦") and calls == ["qq", "ne"]
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: ("mid", "稻香 周杰伦"))
    assert cover.lookup("稻香") == ("mid", "稻香 周杰伦") and calls == ["qq", "ne"]
    down = cover.CoverError("QQ unreachable")
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: (_ for _ in ()).throw(down))
    with pytest.raises(cover.CoverError) as e:
        cover.lookup("稻香")
    assert e.value is down  # not asked elsewhere: the next reading of the request decides


def test_a_song_only_netease_has_is_rendered_and_kept(tmp_path, monkeypatch):
    _stubs(monkeypatch, sync={})
    monkeypatch.setattr(cover, "qq_lookup", lambda q, timeout=30: (_ for _ in ()).throw(
        cover.CoverError("no such song on QQ")))  # QQ has none: NetEase is asked
    monkeypatch.setattr(cover, "netease_lookup", lambda q, timeout=10: ("ne:418603077", "告白气球 周杰伦"))
    seen = []
    monkeypatch.setattr(cover, "fetch_lrc", lambda mid, timeout=30: seen.append(mid) or [
        (1, "a"), (9, "b"), (17, "c"), (25, "d"), (33, "e"), (41, "f"), (49, "b"), (57, "c"),
        (65, "d"), (73, "e"), (81, "g")])
    final, report = cover.render("周杰伦的告白气球", tmp_path / "周杰伦的告白气球")
    assert report["song"] == "告白气球 周杰伦" and final.exists()
    assert seen == ["ne:418603077"]  # the lyrics are read where the song was found
    made = []
    monkeypatch.setattr(cover, "download_audio", lambda *a: made.append(1))
    again, _ = cover.render("告白气球", tmp_path / "告白气球")  # asked by the bare name
    assert again == final and made == [] and not (tmp_path / "告白气球").exists()


def test_a_dropped_download_is_asked_again_before_the_song_is_given_up(tmp_path, monkeypatch):
    ran = []
    asked = []  # yt-dlp runs so far

    def run(argv, env, stage):
        ran.append(argv[0])
        if argv[0] == "yt-dlp":
            asked.append(1)
            if len(asked) < 3:  # drops twice, then comes through
                raise cover.CoverError("stage 'download' failed (1): ERROR:")
        if argv[0] == "ffmpeg":
            (tmp_path / "raw.BV1.wav").write_bytes(b"x")
    monkeypatch.setattr(cover, "_run", run)
    monkeypatch.setattr(cover.time, "sleep", lambda s: None)
    assert cover.download_audio("BV1", tmp_path) == tmp_path / "raw.BV1.wav"
    assert ran == ["yt-dlp"] * 3 + ["ffmpeg"]  # live 2026-12-13 18:45: one drop cost the whole song

    ran.clear()

    def timing_out(argv, env, stage):
        ran.append(argv[0])
        raise cover.CoverError("stage 'download' did not finish within 900s")
    monkeypatch.setattr(cover, "_run", timing_out)
    with pytest.raises(cover.CoverError, match="did not finish"):
        cover.download_audio("BV2", tmp_path)
    assert ran == ["yt-dlp"]  # the deadline is spent already: asking again proves nothing


def test_a_failure_says_what_was_written_on_both_streams(tmp_path, monkeypatch):
    def fake_run(argv, check, capture_output, env, timeout, cwd=None):
        raise subprocess.CalledProcessError(1, argv, stderr=b"ERROR:", output=b"[download] 12.3% of 8.87MiB")
    monkeypatch.setattr(cover.subprocess, "run", fake_run)
    monkeypatch.setattr(cover.time, "sleep", lambda s: None)
    with pytest.raises(cover.CoverError, match=r"failed \(1\): ERROR: \[download\] 12.3%"):
        cover.download_audio("BV1", tmp_path)
