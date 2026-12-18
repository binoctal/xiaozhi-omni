"""Records: read the originals of files a quoted chat record carries.

A record's XML keeps every file's name but not its bytes; WeChat only lands
a file on disk once somebody opened it — under msg/file/<month>/ when it was
opened as a chat file, under msg/attach/<hash>/<month>/Rec/<hex>/F/0_0/ when
its row was clicked in the record viewer (live 2026-12-16). So this tool
reads what is there, fetches what a click would land (nobody in the group
ever clicks, and the answer hung on that twice), and says plainly what is
not — a summary built on file names alone is guesswork (user, live
2026-12-16: "什么都不读，靠猜测这就是胡说八道").
"""
from __future__ import annotations

import glob
import logging
import re
import time
from pathlib import Path

from ..actuator import ActuatorError, OpenChatError
from ..core.plugin import Outcome, Plugin

log = logging.getLogger("record")

TOOL = {
    "name": "read_quoted_files",
    "description": "引用的聊天记录里带了一批文件（你能看到文件名），要评内容/价值或回答关于它们的问题时，"
                   "挑两三个最关键的用这个读正文，读完再综合回答。没读过正文的文件不要装读过。",
    "input_schema": {
        "type": "object",
        "properties": {
            "files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "要读的文件名，照引用描述里的名字原样填，最多三个",
            }
        },
        "required": ["files"],
    },
}
RULE = ("引用的聊天记录里有一堆文件、要你评内容或价值时，先挑两三个关键的选 read_quoted_files，"
        "读完正文再综合回答；")

TEXT_SUFFIXES = {".md", ".txt", ".py", ".json", ".csv", ".log", ".html", ".xml", ".yml", ".yaml", ".js", ".ts"}
PER_FILE_CHARS = 3000  # what one file may contribute
TOTAL_CHARS = 6000  # what the whole read may hand the model


def _safe_name(name: str) -> str:
    """A file name out of record XML, kept to a bare name (no path travel)."""
    return Path(name.replace("\\", "/")).name.strip()


def _find_on_disk(root: Path, name: str) -> Path | None:
    """The newest landed copy of `name`, wherever WeChat puts it: msg/file/
    <month>/ for a chat file somebody opened, or anywhere under msg/attach/
    for one clicked in the record viewer (its Rec/<hex>/F/0_0/ tree, live
    2026-12-16). glob chars in the name itself are literal."""
    pattern = glob.escape(_safe_name(name))
    hits = [p for p in root.glob(f"*/{pattern}") if p.is_file()]
    attach = root.parent / "attach"
    if attach.is_dir():
        hits += [p for p in attach.rglob(pattern) if p.is_file()]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _fetch(bot, group: str, names: list[str]) -> list[str]:
    """Go get the files ourselves, like fetch_original does for pictures.
    Any miss is logged only — the caller reports the files as unread instead
    of leaving the question hanging."""
    root = getattr(bot, "file_root", None)
    if not (group and getattr(bot, "live", False) and root and getattr(bot, "act", None)):
        return []
    start = time.time()

    def landed(name: str) -> bool:
        p = _find_on_disk(root, name)
        return p is not None and p.stat().st_mtime >= start

    try:
        bot.act.open_chat(group)
        bot.active_group = group  # the OCR fallback reads this chat next
        got = bot.act.fetch_file(names, landed)
    except (ActuatorError, OpenChatError) as e:
        log.warning("could not fetch the files of a quoted record: %s", e)
        return []
    log.info("record file fetch: %s", ", ".join(got) if got else "nothing landed")
    return got


def read(bot, names: list[str], group: str = "") -> str:
    """What the files say, as lines for the model. Files nobody ever opened
    are fetched by a click when the bot is live, and what still did not land
    is listed as unread — reading nothing and guessing is not an answer."""
    root = getattr(bot, "file_root", None)
    wanted = [n for n in (_safe_name(raw) for raw in names[:3]) if n]
    paths: dict[str, Path | None] = {n: _find_on_disk(root, n) if root else None for n in wanted}
    missing = [n for n, p in paths.items() if p is None]
    fetched = _fetch(bot, group, missing) if missing else []
    for n in fetched:
        paths[n] = _find_on_disk(root, n)
    out, left = [], TOTAL_CHARS
    for name in wanted:
        if left <= 0:
            continue
        path = paths.get(name)
        if path is None:
            if missing and group and getattr(bot, "live", False):
                out.append(f"「{name}」：这边取不到正文（自动下载没成功，可能已过期）。")
            else:
                out.append(f"「{name}」：群里没人打开过，这边没有正文。")
            continue
        size = path.stat().st_size
        if path.suffix.lower() not in TEXT_SUFFIXES:
            out.append(f"「{name}」：不是文本文件（{size // 1024} KB），这边读不了内容。")
            continue
        try:
            text = path.read_text("utf-8", errors="replace")
        except OSError as e:
            out.append(f"「{name}」：读不出来（{e.__class__.__name__}）。")
            continue
        take = min(PER_FILE_CHARS, left, max(len(text), 1))
        body = text[:take] + ("…（太长截断）" if take < len(text) else "")
        out.append(f"「{name}」的正文：\n{body}")
        left -= take
    return "\n".join(out)


def _run(bot, decision, job):
    names = [n for n in re.split(r"[\n,，、]", decision.files or "") if n.strip()]
    if not names:
        return Outcome(raw="想读哪几个文件，说一下文件名。")
    job.record_read = read(bot, names, job.group or "")
    job.kind = "record"  # back from pending: the round decides on what was read
    return Outcome(retry=True)


PLUGIN = Plugin(name="record", tool=TOOL, rule=RULE, handler=_run)
