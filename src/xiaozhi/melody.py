"""Song catalogue for the singing pipeline: built-in tracks plus JSON tracks
dropped into melodies/. Each entry pairs a melody (Note list) with optional
lyrics; the aligner re-fits the melody onto fresh lyrics with the same
syllable count. The LLM never invents melodies (live 2026-12-12: group asked
for 小星星 and the bot could only talk about it); copyright lyrics are NOT
recited from model memory — a track only sings words that live in its file."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import BOT_HOME
from .sing import Note

MELODY_DIR = BOT_HOME / "melodies"


@dataclass
class Song:
    name: str                 # how people ask for it ("小星星")
    bpm: float
    notes: list[Note] = field(default_factory=list)
    lyrics: str | None = None  # full lyric text (notes already carry chars when set)


def _twinkle() -> list[Note]:
    N = Note
    return [
        # 一闪一闪亮晶晶，满天都是小眼睛
        N("一", 60, 1), N("闪", 60, 1), N("一", 67, 1), N("闪", 67, 1),
        N("亮", 69, 1), N("晶", 69, 1), N("晶", 67, 2),
        N("满", 65, 1), N("天", 65, 1), N("都", 64, 1), N("是", 64, 1),
        N("小", 62, 1), N("眼", 62, 1), N("睛", 60, 2),
        # 挂在天上放光明，好像许多小星星
        N("挂", 60, 1), N("在", 60, 1), N("天", 67, 1), N("上", 67, 1),
        N("放", 69, 1), N("光", 69, 1), N("明", 67, 2),
        N("好", 65, 1), N("像", 65, 1), N("许", 64, 1), N("多", 64, 1),
        N("小", 62, 1), N("星", 62, 1), N("星", 60, 2),
    ]


SONGS: dict[str, Song] = {
    "小星星": Song("小星星", 96, _twinkle(),
                  lyrics="一闪一闪亮晶晶 满天都是小眼睛 "
                         "挂在天上放光明 好像许多小星星"),
}

# phrases that map onto a track even when the ask is casual
ALIASES: dict[str, str] = {
    "小星星": "小星星",
    "一闪一闪": "小星星",
    "twinkle": "小星星",
}


def _load_json_tracks() -> None:
    """Merge melodies/*.json into SONGS/ALIASES: {"name","bpm","aliases",
    "notes":[[char,midi,beats],...],"lyrics":str?}. char may be null for a
    bare melody (the aligner fills placeholder syllables until lyrics with a
    matching count are supplied)."""
    if not MELODY_DIR.is_dir():
        return
    for f in sorted(MELODY_DIR.glob("*.json")):
        _load_one(f)


def _load_one(f: Path) -> None:
    mtime = f.stat().st_mtime
    if _loaded.get(f.name) == mtime:
        return  # already current
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        notes = [Note(str(c) if c else "啦", int(m), float(b))
                 for c, m, b in data["notes"]]
        song = Song(str(data["name"]), float(data["bpm"]), notes,
                    lyrics=data.get("lyrics"))
    except (KeyError, ValueError, TypeError):
        return  # a malformed track must never take the bot down
    _loaded[f.name] = mtime
    SONGS[song.name] = song
    ALIASES.setdefault(song.name, song.name)
    for a in data.get("aliases", []):
        ALIASES[str(a)] = song.name


_loaded: dict[str, float] = {}
_load_json_tracks()


def find_song(text: str) -> Song | None:
    """Match a song request (any substring hit on name/alias). New or edited
    JSON tracks under melodies/ are picked up here without a restart — a
    running bot must hear about a song dropped in after it booted (live
    2026-12-12: a group ask was declined because the table was import-time)."""
    _load_json_tracks()
    t = text.lower().replace(" ", "")
    for key, name in ALIASES.items():
        if key in t:
            return SONGS[name]
    return None


def align(song: Song, lyrics: str) -> list[Note] | None:
    """Re-fit a melody onto new lyrics. One Chinese char = one sung syllable:

    - same count: straight zip;
    - more notes than chars: runs of equal pitch merge into one held note,
      then any remaining surplus folds onto the neighbouring note (keeping
      the shortest one's pitch-neighbor);
    - more chars than notes: no fit (a syllable cannot span notes in this
      pipeline) — the caller declines politely.

    Returns None when the lyrics cannot be fitted."""
    chars = [c for c in lyrics if not c.isspace()]
    notes: list[list[float]] = [[n.midi, n.beats] for n in song.notes]

    def merge_run() -> bool:
        for i in range(len(notes) - 1):
            if notes[i][0] == notes[i + 1][0]:
                notes[i][1] += notes[i + 1][1]
                del notes[i + 1]
                return True
        return False

    while len(notes) > len(chars) and merge_run():
        pass
    while len(notes) > len(chars):  # fold the shortest into a neighbour
        i = min(range(len(notes)), key=lambda k: notes[k][1])
        j = max((k for k in (i - 1, i + 1) if 0 <= k < len(notes)),
                key=lambda k: notes[k][1], default=None)
        if j is None:
            return None
        notes[j][1] += notes[i][1]
        del notes[i]
    if len(notes) < len(chars):
        return None
    return [Note(c, int(m), b) for c, (m, b) in zip(chars, notes)]
