"""OCR wrapper around RapidOCR (ONNX, CPU)."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


@dataclass(frozen=True)
class Line:
    x0: int
    y0: int
    x1: int
    y1: int
    text: str
    conf: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def read(img: Image.Image) -> list[Line]:
    res, _ = _get_engine()(np.array(img.convert("RGB")))
    lines: list[Line] = []
    for box, text, conf in res or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        lines.append(Line(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text, float(conf)))
    lines.sort(key=lambda l: (l.y0, l.x0))
    return lines


_STRIP = re.compile(r"[\s\W_]+", re.UNICODE)


def norm(text: str) -> str:
    """Drop whitespace, punctuation and emoji; keep letters, digits and CJK."""
    return _STRIP.sub("", text).lower()


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()
