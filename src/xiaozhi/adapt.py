"""Lyric adaptation (ADR 0005): a real song's verse excerpt, its words
rewritten line by line under an equal-syllable-count constraint, sung on the
original melody by DiffSinger as a REFERENCE TRACK ONLY, then run through the
existing Seed-VC conversion so what reaches ears is the bot's own voice
(docs/iron-rules.md IR-1). The original singer never sounds: their separated
lead is read for timing and pitch, never sent anywhere.

Stages are idempotent and leave their state in one directory per song:
state.json + material.json (source), newlyrics.json (the rewrite),
reference.wav (DiffSinger), adapted-cover.wav (converted + mixed).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np

from . import cover, svs
from .config import BOT_HOME

log = logging.getLogger(__name__)

ADAPT_ROOT = BOT_HOME / "tmp" / "adapt"
MIN_CHAR = 0.12  # seconds: a sung char shorter than this smears in the SVS

_DIGITS = {"0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
           "5": "五", "6": "六", "7": "七", "8": "八", "9": "九"}
_HAN = re.compile(r"[㐀-鿿]")


def expand_digits(text: str) -> str:
    """Dated lyrics count in spoken syllables: 2002 sings as 二零零二."""
    return "".join(_DIGITS.get(ch, ch) for ch in text)


def hanzi(text: str) -> list[str]:
    return _HAN.findall(expand_digits(text))


# ---------- stage 1: material (mirrors cover.render's source loop) ----------

def material(song: str, out_dir: Path, tc: cover.Toolchain = cover.TOOLCHAIN) -> dict:
    if (out_dir / "material.json").exists():
        return json.loads((out_dir / "material.json").read_text())
    (out_dir / "dl").mkdir(parents=True, exist_ok=True)
    # "src", never "excerpt": that name is the cover queue's scope directory,
    # where the finished adaptation is filed as full.wav + report.json
    (out_dir / "src").mkdir(parents=True, exist_ok=True)
    mid, name = cover.lookup(song)
    lines = cover.fetch_lrc(mid)
    cut = cover.plan_cut(lines)
    (out_dir / "state.json").write_text(json.dumps(
        {"song": song, "mid": mid, "name": name,
         "cut": [cut.start, cut.end, cut.entry],
         "lines": [{"t": t, "text": txt} for t, txt in lines]},
        ensure_ascii=False, indent=1), encoding="utf8")
    opener = cover.browser()
    for bvid in cover.bili_search(cover._title(song), opener, title=cover._hit_title(song))[:4]:
        try:
            src = cover.download_audio(bvid, out_dir / "dl")
            cut_wav = cover.slice_audio(src, cut.start, cut.end - cut.start,
                                        out_dir / "src" / "cut.wav")
            vocals, backing = cover.separate(cut_wav, out_dir / "src")
            share = cover.check_source(vocals, backing)
        except Exception as e:  # a karaoke sheet or a dead link: next source
            log.info("adapt: source %s rejected: %s", bvid, e)
            continue
        mat = {"bvid": bvid, "vocals": str(vocals), "backing": str(backing),
               "cut_wav": str(cut_wav), "share": share}
        (out_dir / "material.json").write_text(json.dumps(mat), encoding="utf8")
        log.info("adapt: material ok (%s, vocal %.1f dB)", bvid, share)
        return mat
    raise cover.CoverError("adapt: no source with singing")


def in_cut_lines(state: dict) -> list[tuple[float, str]]:
    start, end = state["cut"][0], state["cut"][1]
    return [(l["t"], l["text"]) for l in state["lines"] if start <= l["t"] <= end]


# ---------- stage 2: the rewrite, one line at a time ----------

class Rewriter:
    """Equal-syllable-count rewriting. The count is checked after every
    answer; a wrong count gets one retry naming the error, and a second
    failure keeps the original line — a song with one unchanged line beats
    no song."""

    def __init__(self, call) -> None:
        self.call = call  # (system, user, max_tokens) -> str

    def line(self, original: str, brief: str) -> dict:
        n = len(hanzi(original))
        system = ("你是歌词改写器。改写一句歌词：恰好按要求的字数输出汉字，"
                  "数字一律写成汉字读法（2026 写作 二零二六），不输出标点、"
                  "空格、拼音或任何解释，只输出改写后的这一句。")
        user = (f"原句（唱作）：{expand_digits(original)}\n"
                f"要求：{brief}\n输出恰好 {n} 个汉字。")
        for attempt in range(2):
            ask = user if attempt == 0 else user + f"\n上次的回答字数不对，重写，必须恰好 {n} 个汉字。"
            out = self.call(system, ask, 200).strip()
            if not out or any(c.isdigit() for c in out):
                continue  # digits mean it ignored the spelled-out rule
            cand = expand_digits(out.replace(" ", ""))
            if not hanzi(cand):
                continue
            got = hanzi(cand)
            if len(got) == n:
                return {"original": original, "new": "".join(got), "ok": True}
            log.info("adapt: rewrite count %d != %d: %r", len(got), n, out[:40])
        log.warning("adapt: keeping the original line: %r", original)
        return {"original": original, "new": expand_digits(original), "ok": False}


def rewrite(out_dir: Path, brief: str) -> list[dict]:
    state = json.loads((out_dir / "state.json").read_text(encoding="utf8"))
    rw = Rewriter(_llm())
    done = [rw.line(txt, brief) for _t, txt in in_cut_lines(state)]
    (out_dir / "newlyrics.json").write_text(
        json.dumps({"brief": brief, "lines": done}, ensure_ascii=False, indent=1),
        encoding="utf8")
    return done


def _llm():
    from .brain import Brain
    from .config import load
    brain = Brain(load())
    return lambda system, user, max_tokens: brain._call(
        system, [{"role": "user", "content": user}], max_tokens=max_tokens)


# ---------- stage 3: timing, pitch, notes, synthesis ----------

def whisper_words(lead: Path, tc: cover.Toolchain = cover.TOOLCHAIN) -> list[tuple[float, float, str]]:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from faster_whisper import WhisperModel
        model = WhisperModel(tc.whisper, device="cpu", compute_type="int8",
                             local_files_only=True)
    # decode via our own ffmpeg: faster_whisper's file path is broken by this
    # PyAV build (av.open metadata_errors TypeError); arrays bypass it, which
    # is also how check_diction has always fed it.
    x = cover.read_mono(lead).astype(np.float32)
    segments, _ = model.transcribe(x, language="zh", beam_size=5,
                                   temperature=0.0,
                                   condition_on_previous_text=False,
                                   word_timestamps=True)
    return [(w.start, w.end, w.word)
            for s in segments for w in (s.words or [])]


def _word_syllables(wt: str) -> list[str]:
    """A whisper word normalized to spoken syllables: digits read one by one
    (2002 -> 二零零二), latin dropped, hanzi kept (traditional counts same)."""
    return hanzi(wt.replace(" ", ""))


def char_spans(lines: list[tuple[float, str]], words: list[tuple[float, float, str]],
               cut_start: float) -> list[dict]:
    """One span per sung char, on the cut's own timeline. LRC line times are
    only a prior: the audio source rarely shares NetEase's clock, so each
    line is re-anchored on the whisper word window whose syllable count
    matches the lyric's, then chars spread over the words by that count.
    No matching window falls back to spreading evenly over the LRC line —
    rough timing still sings (the rhythmizer re-balances within notes)."""
    out: list[dict] = []
    cursor = 0.0  # lines sing in order: a window may not reach back into the
    for i, (t, text) in enumerate(lines):  # previous line's words
        t0 = t - cut_start
        t1 = (lines[i + 1][0] - cut_start) if i + 1 < len(lines) else t0 + 6.0
        chars = hanzi(text)
        norm = [(ws, we, _word_syllables(wt)) for ws, we, wt in words]
        best, best_d = None, None
        for a in range(len(norm)):
            if not norm[a][2] or norm[a][0] < cursor - 0.05:
                continue
            for b in range(a, len(norm)):
                k = sum(len(norm[j][2]) for j in range(a, b + 1))
                if k > len(chars):
                    break
                if k == len(chars):
                    # prefer the window closest to the LRC prior
                    mid = (norm[a][0] + norm[b][1]) / 2
                    d = abs(mid - (t0 + t1) / 2)
                    if best is None or d < best_d:
                        best, best_d = norm[a:b + 1], d
        if best is not None:
            cursor = best[-1][1]
            idx = 0
            for ws, we, syl in best:
                k = len(syl)
                for j in range(k):
                    out.append({"char": chars[idx], "line": i,
                                "start": ws + (we - ws) * j / k,
                                "end": ws + (we - ws) * (j + 1) / k})
                    idx += 1
            log.info("adapt: line %d anchored on whisper window %.2f-%.2f",
                     i, best[0][0], best[-1][1])
        else:
            log.info("adapt: line %d spread evenly over LRC %.2f-%.2f", i, t0, t1)
            step = (t1 - t0) / len(chars)
            for j, c in enumerate(chars):
                out.append({"char": c, "line": i, "start": t0 + step * j,
                            "end": t0 + step * (j + 1)})
    return out


def _autof0(x: np.ndarray, a: float, b: float, sr: int = 16000) -> float | None:
    lo, hi = int(sr / 700), int(sr / 80)
    i0, i1 = max(0, int(a * sr)), min(int(b * sr), len(x))
    if i1 - i0 < hi * 2:  # too short to hold two periods (or past the audio)
        return None
    seg = x[i0:i1] - x[i0:i1].mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    if ac[0] <= 0:
        return None
    ac /= ac[0]
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / lag if ac[lag] >= 0.35 else None


def char_pitch(lead: Path, spans: list[dict]) -> None:
    """Each char's note, from the original lead. An unreadable char inherits
    its neighbour's pitch — a melody step wrong for one char sings better
    than a rest in the middle of a word. Autocorrelation f0 routinely lands
    an octave off; each span is pulled back within an octave of the line's
    median, which keeps real steps (≤ 9 semitones) and kills the jumps."""
    x = cover.read_mono(lead)
    prev = 62
    for s in spans:
        f0 = _autof0(x, s["start"] + 0.02, s["end"] - 0.02)
        if f0:
            prev = s["midi"] = int(round(69 + 12 * np.log2(f0 / 440.0)))
        else:
            s["midi"] = prev
        s["midi"] = max(45, min(76, s["midi"]))
    line_start = 0
    for k in range(1, len(spans) + 1):
        if k == len(spans) or spans[k].get("line", 0) != spans[k - 1].get("line", 0):
            mid = int(np.median([s["midi"] for s in spans[line_start:k]]))
            for s in spans[line_start:k]:
                while s["midi"] < mid - 9:
                    s["midi"] += 12
                while s["midi"] > mid + 9:
                    s["midi"] -= 12
            line_start = k


def build_notes(spans: list[dict], dictionary: dict[str, list[str]],
                total: float) -> list[dict]:
    """The full-length reference track: SP filling every gap (leading, between
    lines, trailing) so the synthesized vocal already sits on the cut's
    timeline — convert() stitches by these very spans."""
    from pypinyin import lazy_pinyin

    def note(key, dur, ph):
        return {"key": key, "duration": round(max(0.08, dur), 3),
                "slur": False, "phonemes": ph}

    def sung(c: str) -> list[str]:
        py = lazy_pinyin(c)[0]
        if py not in dictionary:
            raise cover.CoverError(f"no opencpop syllable for {c!r} ({py!r})")
        return dictionary[py]

    notes = [note(0, spans[0]["start"], ["SP"])]
    cursor = spans[0]["start"]
    for s in spans:
        if s["start"] - cursor > 0.1:
            notes.append(note(0, s["start"] - cursor, ["SP"]))
        notes.append(note(s["midi"], s["end"] - s["start"] + 0.05, sung(s["char"])))
        cursor = s["end"] + 0.05
    if total - cursor > 0.1:
        notes.append(note(0, total - cursor, ["SP"]))
    return notes


def render(out_dir: Path, tc: cover.Toolchain = cover.TOOLCHAIN) -> Path:
    import soundfile as sf
    state = json.loads((out_dir / "state.json").read_text(encoding="utf8"))
    mat = json.loads((out_dir / "material.json").read_text(encoding="utf8"))
    fresh = [d["new"] for d in
             json.loads((out_dir / "newlyrics.json").read_text(encoding="utf8"))["lines"]]
    lines = [(t, txt) for (t, _o), txt in zip(in_cut_lines(state), fresh)]
    lead, _harmony = cover.lead_only(Path(mat["vocals"]), out_dir, tc)
    spans = char_spans(lines, whisper_words(lead, tc), state["cut"][0])
    char_pitch(lead, spans)
    total = cover.media_duration(mat["cut_wav"])
    notes = build_notes(spans, svs.load_dictionary(
        svs.SvsPaths().full("dictionary")), total)
    (out_dir / "spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1),
                                        encoding="utf8")
    wav = svs.Engine().sing(notes)
    reference = out_dir / "reference.wav"
    sf.write(reference, wav, svs.SAMPLE_RATE)
    log.info("adapt: reference %.1fs synthesized", len(wav) / svs.SAMPLE_RATE)
    adapted = cover.convert(reference, out_dir, tc)
    final = cover.mix(adapted, Path(mat["backing"]), 0.0,
                      out_dir / "adapted-cover.wav")
    log.info("adapt: cover at %s", final)
    return final


def file_artifact(out_dir: Path, final: Path, named: str, brief: str) -> Path:
    """File the finished adaptation where the cover queue looks for every
    cover — <out>/excerpt/full.wav + report.json — so cached(), the review
    gate and the delivery read an adaptation like any other cover."""
    import shutil
    area = out_dir / cover.SCOPE_EXCERPT
    area.mkdir(parents=True, exist_ok=True)
    full = area / "full.wav"
    shutil.copyfile(final, full)
    (area / "report.json").write_text(json.dumps(
        {"scope": cover.SCOPE_EXCERPT, "song": f"{named}（{brief}）",
         "seconds": round(cover.media_duration(final), 1)},
        ensure_ascii=False, indent=1), encoding="utf8")
    return full


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="python -m xiaozhi.adapt")
    ap.add_argument("song", help="the real song to adapt (its own verse excerpt)")
    ap.add_argument("--brief", required=True,
                    help="what the new words should say, e.g. 年份换成2026")
    ap.add_argument("--out", help="work directory (the cover queue passes its own)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out) if args.out else ADAPT_ROOT / args.song
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        material(args.song, out_dir)
        lines = rewrite(out_dir, args.brief)
        for d in lines:
            log.info("adapt: %s -> %s%s", d["original"], d["new"],
                     "" if d["ok"] else " (kept the original)")
        final = render(out_dir)
    except cover.CoverError as e:
        print(f"REJECTED: {e}")  # the queue reads this line, as cover's CLI does
        return 1
    if args.out:
        named = json.loads((out_dir / "state.json").read_text(encoding="utf8"))["name"]
        full = file_artifact(out_dir, final, named, args.brief)
        print("DONE:", full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
