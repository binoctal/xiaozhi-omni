"""Feature plugins (ADR 0002 S3): one capability per file, registered in a
stable order. The brain's tools and tool-picking rule are assembled from
exactly these; adding a capability is adding a file and a line below.

Registration order is part of the prompt's contract: it is the order the
model sees the tools in, and the order the rule's sentences come in.

Plugins backed by private perception extras (pictures, payments) degrade
away when those extras are absent — the screen-only build simply registers
fewer tools."""
from __future__ import annotations

from ..core.plugin import Plugin, Registry

from . import sing as _sing
from . import watch as _watch
from . import call as _call
from . import pat as _pat
from . import introduce as _introduce
from . import status as _status
from . import resume as _resume
from . import errands as _errands
from . import links as _links
from . import record as _record
from . import notes as _notes
from . import say as _say

try:
    from . import pictures as _pictures
except ImportError:  # private extra absent
    _pictures = None
try:
    from . import payments as _payments
except ImportError:  # private extra absent
    _payments = None


def build_registry() -> Registry:
    """One registry, assembled from every plugin file, in prompt order."""
    plugins = [_sing.PLUGIN]
    if _pictures is not None:
        plugins.append(_pictures.PLUGIN)
    plugins += [_watch.PLUGIN, _call.PLUGIN, _pat.PLUGIN, _introduce.PLUGIN,
                _status.PLUGIN, _resume.PLUGIN, _errands.PLUGIN, _links.PLUGIN,
                _record.PLUGIN, *_notes.PLUGINS]
    if _payments is not None:
        plugins.append(_payments.PLUGIN)
    plugins.append(_say.PLUGIN)
    r = Registry()
    for p in plugins:
        r.add(p)
    return r


REGISTRY = build_registry()

__all__ = ["REGISTRY", "Plugin", "Registry", "build_registry"]
