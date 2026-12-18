"""CLI: python -m xiaozhi {run,read,say,answer,status,summarize,tasks,reset-breaker}"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from . import config
from .guard import Guard


def _logging() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(config.LOG_DIR / "bot.log", encoding="utf-8")],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="xiaozhi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="watch the target group and answer @mentions")
    r.add_argument("--live", action="store_true", help="actually send (default is dry-run)")
    sub.add_parser("read", help="print the messages currently visible (no actions)")
    sub.add_parser("status", help="show breaker and quota state")
    sub.add_parser("summarize", help="health report from the audit trail (ADR 0002 S1)")
    sub.add_parser("tasks", help="the task ledger: who is owed an answer, what was answered")
    sub.add_parser("reset-breaker", help="clear a tripped circuit breaker after manual inspection")
    m = sub.add_parser("migrate-covers",
                       help="move pre-scope covers into excerpt/ (dry-run; --apply moves)")
    m.add_argument("--root", help="covers root (default: the toolchain's work root)")
    m.add_argument("--apply", action="store_true", help="move the files, not just say what would move")
    s = sub.add_parser("say", help="send one message to a chat (testing; bypasses quotas)")
    s.add_argument("--chat", required=True)
    s.add_argument("--mention")
    s.add_argument("--file")
    s.add_argument("text", nargs="?", default="")
    a = sub.add_parser("answer",
                       help="answer one message again through the bot's own door; the bot must "
                            "be stopped (deploy/redo.sh stops it, answers, starts it)")
    a.add_argument("--group", required=True, help="the group's display name")
    a.add_argument("--row", required=True, type=int, help="the message's local_id in that group")
    a.add_argument("--sender", help="the sender's username, when two rows share a local_id")
    a.add_argument("--text", help="say exactly this; default: the model answers the message again")
    a.add_argument("--dry", action="store_true", help="everything but the send")
    args = ap.parse_args(argv)

    _logging()
    settings = config.load()

    if args.cmd == "status":
        g = Guard(settings.section("limits"), settings.section("schedule"), settings.section("delay"))
        bed = g.bedtime(dt.date.today())
        print("breaker:", g.breaker_reason() or "ok", "| quiet now:", g.is_quiet(),
              "| sends in 24h:", len(g.state["sends"]),
              "| bedtime tonight:", bed.strftime("%H:%M") if bed else "none")
        return 0
    if args.cmd == "reset-breaker":
        config.BREAKER_PATH.unlink(missing_ok=True)
        print("breaker cleared")
        return 0
    if args.cmd == "summarize":
        from .core.state import summarize
        print(summarize(config.BOT_HOME))
        return 0
    if args.cmd == "tasks":
        from .core.ledger import report
        print(report(config.BOT_HOME))
        return 0
    if args.cmd == "answer":
        try:
            from . import makeup
        except ImportError:
            print("the manual make-up door needs the private db extras; "
                  "not available in this build")
            return 2
        return makeup.answer(settings, args.group, args.row, sender=args.sender or "",
                             text=args.text or "", live=not args.dry)
    if args.cmd == "migrate-covers":
        from . import cover
        for line in cover.migrate_old(args.root, apply=args.apply):
            print(line)
        return 0

    from .bot import Bot

    if args.cmd == "read":
        bot = Bot(settings)
        for m in bot._read():
            print(f"[{m.kind}{' clipped' if m.clipped else ''}] {m.sender!r}: {m.text!r}")
        return 0
    if args.cmd == "say":
        bot = Bot(settings, live=True)
        bot.act.open_chat(args.chat)
        if args.text or args.mention:
            bot.act.send_text(args.text, mention=args.mention)
        if args.file:
            bot.act.send_file(args.file)
        return 0
    return Bot(settings, live=args.live).run()


if __name__ == "__main__":
    sys.exit(main())
