"""The plugin registry (ADR 0002 S3).

A plugin is one self-contained capability: the tool schema the model is
offered, its sentence in the tool-picking rule, and the handler that turns a
Decision into an Outcome. Plugins never import each other; they meet the rest
of the system only through the registry and the bot it is handed.

The brain's TOOLS/TOOL_RULE are assembled from the registry (Q9): adding a
capability is adding a file and one registration line, not editing a growing
string. The handler is deterministic platform work — judgment (which tool,
what words) stays with the brain; the guard and the egress onion still bound
everything a plugin produces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Outcome:
    """What one plugin did with one Decision. `raw` is text that still goes
    through Guard.clean/redact (the common case); `text` is already final and
    bypasses the filters exactly the way the song/status lines always have."""
    raw: str | None = None       # draft text: cleaned, redacted, then sent
    text: str | None = None      # final text, sent as-is (song and status lines)
    audio: str | None = None     # an audio path to deliver after the text
    image: str | None = None     # one of the bot's own pictures, sent after the text
    ordered: bool = False        # a cover was taken: uses the song cooldown
    to: str | None = None        # call: the member to @ instead of the asker
    hard_chars: int | None = None  # plugin's own char cap (errand, recall)
    retry: bool = False          # the ask is not answerable yet: back to pending
    quiet: bool = False          # nothing to send, job done
    settled: bool = False        # quiet, and the act itself answered the @
                                 # (pat patted): the @ is settled at once, or
                                 # the audit net re-runs it and the act
                                 # happens twice (live 2026-12-16 20:53/20:55)
    label: str = ""              # how the send is logged (default: text)


@dataclass(frozen=True)
class Plugin:
    name: str                     # the Decision.tool value this plugin answers
    tool: dict | None = None      # model-facing schema; the name inside may differ
    rule: str = ""                # its sentence(s) in the tool-picking rule
    gated: bool = False           # offered only to askers allowed to use it
    handler: Callable | None = None  # (bot, decision, job) -> Outcome


class Registry:
    """Where plugins sign in. Order of registration is the order the model
    sees the tools in — a stable order is part of the prompt's contract."""

    def __init__(self) -> None:
        self._plugins: dict[str, Plugin] = {}

    def add(self, plugin: Plugin) -> None:
        if plugin.name in self._plugins:
            raise ValueError(f"plugin {plugin.name!r} registered twice")
        self._plugins[plugin.name] = plugin

    def get(self, name: str) -> Plugin | None:
        return self._plugins.get(name)

    def tools(self, *, include_gated: bool = False) -> list[dict]:
        return [p.tool for p in self._plugins.values()
                if p.tool is not None and (include_gated or not p.gated)]

    def names(self) -> str:
        return ", ".join(t["name"] for t in self.tools())

    def gated_tool(self) -> dict | None:
        """The one gated plugin's tool (payments), or None. Offered last."""
        for p in self._plugins.values():
            if p.gated:
                return p.tool
        return None

    def gated_rule(self) -> str:
        for p in self._plugins.values():
            if p.gated:
                return p.rule
        return ""

    def rule(self) -> str:
        """The ungated plugins' sentences, concatenated in registration
        order; the brain wraps this with its own head and tail."""
        return "".join(p.rule for p in self._plugins.values() if p.rule and not p.gated)
