"""CPU scoreboard reader for broadcast football.

The previous pipeline ran EasyOCR on every full frame and preferred a CUDA
GPU. A match-length video never finished on CPU. This module never touches a
GPU. It locks onto the scoreboard, reads the home and away goals, ignores the
match clock, and skips OCR entirely while those digits stay still.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

# A real football score does not climb past this. Higher numbers are clocks,
# shirt numbers, or a misread.
_MAX_SCORE = 15
_CONFUSABLE = {"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}
_CANVAS_H = 40
_CANVAS_W = 28
_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Bundled so a checkout reads the same glyphs on CI and on a laptop.
# Other system fonts change which template wins, including 0 read as 5.
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_PACKAGE_DIR)
_FONT_FILES = (
    os.path.join(_REPO_ROOT, "fonts", "LiberationSans-Bold.ttf"),
    os.path.join(_PACKAGE_DIR, "fonts", "LiberationSans-Bold.ttf"),
)
# How many enclosed holes a clean glyph of this label has. Stem digits such as
# "1" have none; "0" has one; "8" has two. A mismatch is penalized. Labels that
# vary by font (4, R, most letters) are left out.
_HOLE_EXPECT = {ch: 0 for ch in "1IL7TJ23"}
_HOLE_EXPECT.update({ch: 1 for ch in "069OQDA"})
_HOLE_EXPECT.update({ch: 2 for ch in "8B"})

_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:.]\s*(\d{2})(?!\d)")
_FORMATION_RE = re.compile(r"(?<!\d)\d\s*[-–—+]\s*\d\s*[-–—+]\s*\d(?!\d)")
_HYPHEN_SCORE_RE = re.compile(
    r"(?<!\d)(\d{1,2}|[OQ])\s*([-–—+])\s*(\d{1,2}|[OQIl])(?!\d)",
    re.IGNORECASE,
)
_COLON_SCORE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:|]\s*(\d)(?!\d)")


@dataclass
class Reading:
    """One scoreboard observation."""

    home: int
    away: int
    clock: tuple[int, int] | None
    confidence: float
    raw: str
    # Digit boxes in the crop that was read, so the tracker can ignore the clock.
    score_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def score(self) -> tuple[int, int]:
        return (self.home, self.away)


@dataclass
class GoalEvent:
    """A confirmed one-goal change on the scoreboard."""

    time_s: float
    frame_index: int
    home: int
    away: int
    previous_home: int
    previous_away: int

    @property
    def previous(self) -> tuple[int, int]:
        return (self.previous_home, self.previous_away)


@dataclass
class TrackResult:
    goals: list[GoalEvent]
    final_score: tuple[int, int] | None
    roi: tuple[int, int, int, int] | None
    ocr_calls: int
    frames_sampled: int
    samples_skipped: int
    # (time in seconds, confirmed score or None) for every sampled frame.
    samples: list[tuple[float, tuple[int, int] | None]] = field(default_factory=list)


@dataclass
class _Glyph:
    x: int
    y: int
    w: int
    h: int
    image: np.ndarray
    source: str

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class _Token:
    text: str
    kind: str  # num, word, dash, sep
    x: int
    y: int
    w: int
    h: int
    conf: float


class _TemplateBank:
    """Normalized glyphs for correlation. Built once, from fonts on disk plus Hershey."""

    def __init__(self) -> None:
        vectors: list[np.ndarray] = []
        labels: list[str] = []
        for image, label in self._render_all():
            fitted = _fit_canvas(image)
            if fitted is None:
                continue
            vector = _normalize(fitted)
            if vector is None:
                continue
            vectors.append(vector)
            labels.append(label)
        if not vectors:
            raise RuntimeError("could not build OCR templates")
        self.matrix = np.stack(vectors).astype(np.float32)
        self.labels = np.asarray(labels)

    def classify(self, glyph: np.ndarray) -> tuple[str | None, float]:
        fitted = _fit_canvas(glyph)
        if fitted is None:
            return None, 0.0
        vector = _normalize(fitted)
        if vector is None:
            return None, 0.0
        scores = np.array(self.matrix @ vector, dtype=np.float32, copy=True)
        holes, center, ratio = _hole_geometry(glyph)
        # A broadcast "0" is one loop and is easy to call an "8" or a "6".
        # Trust the hole count, and a tall centered hole is a zero rather than a 6 or 9.
        if holes <= 2:
            for index, label in enumerate(self.labels):
                expected = _HOLE_EXPECT.get(str(label))
                if expected is not None and expected != holes:
                    scores[index] -= 0.10
        if holes == 1 and center is not None and ratio is not None and 0.42 <= center <= 0.58 and ratio >= 0.50:
            for index, label in enumerate(self.labels):
                if str(label) in "0ODQ":
                    scores[index] += 0.06
                elif str(label) in "69":
                    scores[index] -= 0.08
        index = int(np.argmax(scores))
        return str(self.labels[index]), float(min(1.0, max(0.0, scores[index])))

    def _render_all(self):
        yield from self._render_pil()
        yield from self._render_hershey()

    def _render_pil(self):
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            return
        for path in _FONT_FILES:
            if not os.path.isfile(path):
                continue
            for size in (52, 72):
                font = ImageFont.truetype(path, size)
                for char in _CHARS:
                    image = Image.new("L", (size * 3, size * 3), 0)
                    ImageDraw.Draw(image).text((size // 5, size // 5), char, fill=255, font=font)
                    yield np.asarray(image), char

    def _render_hershey(self):
        fonts = (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        )
        for font in fonts:
            for scale, thickness in ((1.4, 2), (2.0, 3)):
                for char in _CHARS:
                    canvas = np.zeros((110, 110), np.uint8)
                    cv2.putText(canvas, char, (8, 82), font, scale, 255, thickness, cv2.LINE_AA)
                    yield canvas, char


_BANK: _TemplateBank | None = None


def _bank() -> _TemplateBank:
    global _BANK
    if _BANK is None:
        _BANK = _TemplateBank()
    return _BANK


def _fit_canvas(image: np.ndarray) -> np.ndarray | None:
    """Scale a white-on-black glyph into a fixed canvas without stretching it."""
    if image.size == 0:
        return None
    ys, xs = np.where(image > 0)
    if len(xs) == 0:
        return None
    crop = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = crop.shape
    scale = min(_CANVAS_W / max(width, 1), _CANVAS_H / max(height, 1))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((_CANVAS_H, _CANVAS_W), np.float32)
    top = (_CANVAS_H - resized_h) // 2
    left = (_CANVAS_W - resized_w) // 2
    canvas[top : top + resized_h, left : left + resized_w] = resized.astype(np.float32) / 255.0
    return canvas


def _normalize(canvas: np.ndarray) -> np.ndarray | None:
    vector = canvas.ravel().astype(np.float32)
    vector -= vector.mean()
    norm = float(np.linalg.norm(vector))
    if norm < 1e-3:
        return None
    return vector / norm


def _hole_geometry(image: np.ndarray) -> tuple[int, float | None, float | None]:
    """Significant holes in a glyph: count, vertical center, and height, both as a fraction of the ink."""
    if image.size == 0:
        return 0, None, None
    ys, xs = np.where(image > 0)
    if len(xs) == 0:
        return 0, None, None
    crop = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = crop.shape
    binary = np.where(crop > 0, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, None, None
    holes = []
    for index, row in enumerate(hierarchy[0]):
        if int(row[3]) == -1:
            continue
        _x, y, _w, hole_h = cv2.boundingRect(contours[index])
        area = float(cv2.contourArea(contours[index]))
        # Ignore pinholes in a crest. A real counter is a real fraction of the glyph.
        if area < 0.015 * height * width and hole_h < 0.2 * height:
            continue
        holes.append((area, (y + hole_h / 2) / height, hole_h / height))
    if not holes:
        return 0, None, None
    _area, center, ratio = max(holes, key=lambda item: item[0])
    return len(holes), float(center), float(ratio)


def _dominant_height(heights: list[int]) -> float:
    """Prefer the tall text run. Header crumbs should not set the digit size."""
    values = np.asarray(sorted(heights), dtype=np.float32)
    best_score = -1.0
    best = float(values[len(values) // 2])
    for center in values:
        close = values[(values >= center * 0.75) & (values <= center * 1.25)]
        score = float(close.sum()) * float(center)
        if score > best_score:
            best_score = score
            best = float(np.median(close))
    return best


def _upscale(image: np.ndarray) -> tuple[np.ndarray, float]:
    height = image.shape[0]
    if height < 90:
        scale = 3.0
    elif height < 160:
        scale = 2.0
    else:
        scale = 1.0
    if scale == 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    return resized, scale


def _white_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Light, low-saturation strokes: white captions and white panels.
    # Red or blue digits stay dark here and show up as holes in the panel.
    mask = cv2.inRange(hsv, (0, 0, 185), (180, 85, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _dark_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    span = max(15, gray.shape[0] // 6)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (span, span))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _glyphs_from_mask(mask: np.ndarray) -> list[_Glyph]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []
    hierarchy = hierarchy[0]
    rects = [cv2.boundingRect(contour) for contour in contours]
    children: dict[int, list[int]] = {}
    glyphs: list[_Glyph] = []
    area_limit = mask.size * 0.5
    for index, row in enumerate(hierarchy):
        parent = int(row[3])
        if parent != -1:
            children.setdefault(parent, []).append(index)
            continue
        x, y, width, height = rects[index]
        if height < 8 or width < 2 or width * height > area_limit:
            continue
        glyphs.append(_Glyph(x, y, width, height, mask[y : y + height, x : x + width].copy(), "fg"))

    for parent, kids in children.items():
        px, py, pw, ph = rects[parent]
        holes = []
        for kid in kids:
            x, y, width, height = rects[kid]
            if height < 10 or width < 2:
                continue
            # A hole inside a "0" or "8" is almost as large as its parent.
            # A digit punched out of a scoreboard panel is much smaller than the panel.
            if ph <= height * 1.55 or pw <= width * 2.4:
                continue
            holes.append(kid)
        if len(holes) < 2:
            continue
        heights = [rects[kid][3] for kid in holes]
        typical = float(np.median(heights))
        for kid in holes:
            x, y, width, height = rects[kid]
            if not typical * 0.65 <= height <= typical * 1.45:
                continue
            hole = np.zeros((height, width), np.uint8)
            cv2.drawContours(hole, contours, kid, 255, thickness=-1, offset=(-x, -y))
            glyphs.append(_Glyph(x, y, width, height, hole, "hole"))
    return glyphs


def _cluster_lines(glyphs: list[_Glyph]) -> list[list[_Glyph]]:
    if not glyphs:
        return []
    ordered = sorted(glyphs, key=lambda glyph: glyph.cy)
    lines: list[list[_Glyph]] = [[ordered[0]]]
    for glyph in ordered[1:]:
        previous = lines[-1][-1]
        gap = glyph.cy - previous.cy
        if gap > max(previous.h, glyph.h) * 0.7:
            lines.append([glyph])
        else:
            lines[-1].append(glyph)
    return lines


def _token_kind(chars: list[str]) -> tuple[str, str]:
    if any(char.isalpha() and char not in _CONFUSABLE for char in chars):
        return "word", "".join(chars)
    if all(char.isdigit() for char in chars):
        return "num", "".join(chars)
    if len(chars) == 1 and chars[0] in _CONFUSABLE:
        return "num", _CONFUSABLE[chars[0]]
    digit_count = sum(char.isdigit() for char in chars)
    if digit_count >= 1 and digit_count >= len(chars) - 1:
        mapped = "".join(_CONFUSABLE.get(char, char) for char in chars)
        if mapped.isdigit():
            return "num", mapped
    return "word", "".join(chars)


def _glyphs_to_tokens(glyphs: list[_Glyph], scale: float) -> list[_Token]:
    heights = [glyph.h for glyph in glyphs if glyph.w <= glyph.h * 1.35 and glyph.h >= 10]
    if len(heights) < 2:
        return []
    typical = _dominant_height(heights)
    classified: list[tuple[_Glyph, str, float, str]] = []
    bank = _bank()
    for glyph in glyphs:
        aspect = glyph.w / max(glyph.h, 1)
        center_gap = abs(glyph.cy - np.median([item.cy for item in glyphs]))
        if aspect >= 1.55 and glyph.h <= typical * 0.48 and glyph.w >= typical * 0.2 and center_gap <= typical * 0.55:
            classified.append((glyph, "-", 0.9, "dash"))
            continue
        if aspect <= 0.2 and typical * 0.7 <= glyph.h <= typical * 1.45:
            classified.append((glyph, "|", 0.8, "sep"))
            continue
        if not (typical * 0.52 <= glyph.h <= typical * 1.42 and 0.12 <= aspect <= 1.4):
            continue
        label, confidence = bank.classify(glyph.image)
        if label is None or confidence < 0.45:
            continue
        classified.append((glyph, label, confidence, "char"))
    if len(classified) < 2:
        return []
    classified.sort(key=lambda item: item[0].x)
    # Split tokens where the gap is clearly wider than the gap inside a word.
    gaps = []
    for previous, current in zip(classified, classified[1:]):
        gap = current[0].x - (previous[0].x + previous[0].w)
        if 0 <= gap < typical * 0.55:
            gaps.append(gap)
    character_gap = float(np.median(gaps)) if gaps else typical * 0.18
    split_at = max(character_gap * 2.3, typical * 0.36)

    groups: list[list[tuple[_Glyph, str, float, str]]] = [[classified[0]]]
    for item in classified[1:]:
        previous = groups[-1][-1]
        gap = item[0].x - (previous[0].x + previous[0].w)
        previous_splits = previous[3] in {"dash", "sep"} or item[3] in {"dash", "sep"}
        if previous_splits or gap > split_at:
            groups.append([item])
        else:
            groups[-1].append(item)

    tokens: list[_Token] = []
    for group in groups:
        if len(group) == 1 and group[0][3] in {"dash", "sep"}:
            kind = group[0][3]
            text = group[0][1]
            confidence = group[0][2]
        else:
            chars = [item[1] for item in group if item[3] == "char"]
            if not chars:
                continue
            kind, text = _token_kind(chars)
            confidence = float(np.mean([item[2] for item in group if item[3] == "char"]))
        left = min(item[0].x for item in group)
        top = min(item[0].y for item in group)
        right = max(item[0].x + item[0].w for item in group)
        bottom = max(item[0].y + item[0].h for item in group)
        tokens.append(
            _Token(
                text=text,
                kind=kind,
                x=int(round(left / scale)),
                y=int(round(top / scale)),
                w=max(1, int(round((right - left) / scale))),
                h=max(1, int(round((bottom - top) / scale))),
                conf=confidence,
            )
        )
    return tokens


def _valid_score(home: int, away: int) -> bool:
    return 0 <= home <= _MAX_SCORE and 0 <= away <= _MAX_SCORE


def _is_clock_text(left: str, right: str) -> bool:
    if not left.isdigit() or not right.isdigit():
        return False
    if len(right) != 2 or len(left) > 2:
        return False
    minute, second = int(left), int(right)
    if second > 59 or minute > 130:
        return False
    # "0" "0" is a score. "13" "11" and "09" "05" are a clock.
    if len(left) == 2:
        return True
    return right[0] == "0" or second > 9


def _consume_formations(tokens: list[_Token]) -> set[int]:
    """Indexes that belong to a 4-3-3 style chain and must not become a score."""
    used: set[int] = set()
    index = 0
    while index < len(tokens) - 4:
        kinds = [tokens[index + offset].kind for offset in range(5)]
        if kinds == ["num", "dash", "num", "dash", "num"] and all(
            len(tokens[index + offset].text) == 1 for offset in (0, 2, 4)
        ):
            used.update(range(index, index + 5))
            index += 5
            continue
        index += 1
    return used


def parse_tokens(tokens: list[_Token]) -> Reading | None:
    """Turn a left-to-right token line into a score, ignoring the match clock."""
    if not tokens:
        return None
    formation = _consume_formations(tokens)
    clocks: list[tuple[int, int, int]] = []
    for index, token in enumerate(tokens):
        if index in formation or token.kind != "num":
            continue
        if re.fullmatch(r"\d{3,4}", token.text):
            second = int(token.text[-2:])
            minute = int(token.text[:-2])
            if second <= 59 and minute <= 130:
                clocks.append((index, minute, second))
    for index in range(len(tokens) - 1):
        if index in formation or index + 1 in formation:
            continue
        left, right = tokens[index], tokens[index + 1]
        if left.kind == "num" and right.kind == "num" and _is_clock_text(left.text, right.text):
            clocks.append((index, int(left.text), int(right.text)))

    def bridge(start: int, end: int) -> str:
        middle = tokens[start + 1 : end]
        if any(item.kind == "dash" for item in middle):
            return "dash"
        if any(item.kind == "word" for item in middle):
            return "blocked"
        return "open"

    def find_score(stop: int) -> tuple[int, int, float, list[_Token]] | None:
        found: list[tuple[int, int, int, float, list[_Token]]] = []
        numbers = [index for index in range(stop) if tokens[index].kind == "num" and index not in formation]
        for left_i, right_i in zip(numbers, numbers[1:]):
            if right_i > stop:
                break
            kind = bridge(left_i, right_i)
            if kind == "blocked":
                continue
            left, right = tokens[left_i], tokens[right_i]
            if not left.text.isdigit() or not right.text.isdigit():
                continue
            if len(left.text) > 2 or len(right.text) > 2:
                continue
            home, away = int(left.text), int(right.text)
            if not _valid_score(home, away):
                continue
            if kind == "dash" or (len(left.text) == 1 and len(right.text) == 1):
                # A two-digit pair with no dash is the clock, handled elsewhere.
                if kind != "dash" and _is_clock_text(left.text, right.text):
                    continue
                confidence = (left.conf + right.conf) / 2
                found.append((right_i, home, away, confidence, [left, right]))
        if not found:
            return None
        # The score sits next to the clock. Take the rightmost plausible pair.
        _, home, away, confidence, pair = max(found, key=lambda item: item[0])
        return home, away, confidence, pair

    candidates: list[tuple[Reading, int]] = []
    search_ends = [clock[0] for clock in clocks] or [len(tokens)]
    clock_by_end = {clock[0]: (clock[1], clock[2]) for clock in clocks}
    for stop in search_ends:
        found = find_score(stop)
        if found is None:
            continue
        home, away, confidence, pair = found
        boxes = [(token.x, token.y, token.w, token.h) for token in pair]
        raw = " ".join(token.text for token in tokens)
        reading = Reading(
            home=home,
            away=away,
            clock=clock_by_end.get(stop),
            confidence=confidence,
            raw=raw,
            score_boxes=_pad_boxes(boxes),
        )
        candidates.append((reading, stop))
    if not candidates and clocks:
        # Clock was read but the score glyphs were weak. Still not a goal by itself.
        return None
    if not candidates:
        return None
    # Prefer a reading that also found the clock, then the tighter (rightmost) score.
    reading, _stop = max(
        candidates,
        key=lambda item: (item[0].clock is not None, item[0].confidence, item[1]),
    )
    return reading


def _pad_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    padded = []
    for x, y, width, height in boxes:
        grow_x = max(1, int(width * 0.25))
        grow_y = max(1, int(height * 0.15))
        padded.append((x - grow_x, y - grow_y, width + 2 * grow_x, height + 2 * grow_y))
    return padded


def _map_digit(token: str) -> int | None:
    mapped = token.upper().translate(str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1"}))
    if not mapped.isdigit():
        return None
    return int(mapped)


def parse_score_text(text: str) -> Reading | None:
    """Parse a Tesseract-style string such as ``MANCITY0-OMANU13:11``."""
    if not text:
        return None
    cleaned = text.upper().replace("\n", " ")
    cleaned = _FORMATION_RE.sub(" ", cleaned)
    clock = None
    for match in _CLOCK_RE.finditer(cleaned):
        minute, second = int(match.group(1)), int(match.group(2))
        if second <= 59 and minute <= 130:
            clock = (minute, second)
    blanked = list(cleaned)
    for match in _CLOCK_RE.finditer(cleaned):
        for index in range(match.start(), match.end()):
            blanked[index] = " "
    cleaned = "".join(blanked)
    match = _HYPHEN_SCORE_RE.search(cleaned)
    if match is None:
        match = _COLON_SCORE_RE.search(cleaned)
        if match is None:
            return None
        home, away = _map_digit(match.group(1)), _map_digit(match.group(2))
    else:
        home, away = _map_digit(match.group(1)), _map_digit(match.group(3))
    if home is None or away is None or not _valid_score(home, away):
        return None
    return Reading(home=home, away=away, clock=clock, confidence=0.55, raw=text.strip(), score_boxes=[])


def _tesseract_text(bgr: np.ndarray) -> str | None:
    if shutil.which("tesseract") is None:
        return None
    try:
        import pytesseract
    except ImportError:
        return None
    scaled, _scale = _upscale(bgr)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
    config = "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:-|+."
    try:
        text = pytesseract.image_to_string(gray, config=config)
    except Exception:
        return None
    return text.strip() or None


def _reading_from_mask(mask: np.ndarray, scale: float) -> Reading | None:
    lines = _cluster_lines(_glyphs_from_mask(mask))
    best: Reading | None = None
    best_key: tuple | None = None
    for line in lines:
        tokens = _glyphs_to_tokens(line, scale)
        reading = parse_tokens(tokens)
        if reading is None:
            continue
        key = (reading.clock is not None, reading.confidence)
        if best_key is None or key > best_key:
            best, best_key = reading, key
    return best


def read_crop(bgr: np.ndarray) -> Reading | None:
    """Read one scoreboard crop. Returns None when no score is visible."""
    if bgr is None or bgr.size == 0:
        return None
    scaled, scale = _upscale(bgr)
    reading = _reading_from_mask(_white_mask(scaled), scale)
    # A clock next to the score is strong evidence, so a slightly softer
    # correlation is still the scoreboard and not a second, slower mask.
    if reading is not None and (reading.confidence >= 0.6 or reading.clock is not None):
        return reading
    dark = _reading_from_mask(_dark_mask(scaled), scale)
    if dark is not None and (reading is None or dark.confidence > reading.confidence + 0.05):
        reading = dark
    if reading is not None:
        return reading
    text = _tesseract_text(bgr)
    if text:
        return parse_score_text(text)
    return None


def candidate_rois(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Places a broadcast bug usually sits: the top band, then a bottom strip."""

    def box(x_frac: float, y_frac: float, w_frac: float, h_frac: float) -> tuple[int, int, int, int]:
        x = int(width * x_frac)
        y = int(height * y_frac)
        box_w = max(8, int(width * w_frac))
        box_h = max(8, int(height * h_frac))
        box_w = min(box_w, width - x)
        box_h = min(box_h, height - y)
        return (x, y, box_w, box_h)

    return [
        box(0.0, 0.0, 1.0, 0.11),
        box(0.0, 0.0, 0.62, 0.16),
        box(0.0, 0.0, 0.46, 0.18),
        box(0.0, 0.0, 1.0, 0.18),
        box(0.0, 0.80, 0.70, 0.20),
    ]


def parse_roi(spec: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse ``x,y,w,h``. Values <= 1 are fractions of the frame; otherwise pixels."""
    parts = [float(part.strip()) for part in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("roi must be x,y,w,h")
    x, y, box_w, box_h = parts
    if max(abs(x), abs(y), abs(box_w), abs(box_h)) <= 1.5:
        x, y, box_w, box_h = x * width, y * height, box_w * width, box_h * height
    x_i, y_i = max(0, int(x)), max(0, int(y))
    return (x_i, y_i, max(8, int(box_w)), max(8, int(box_h)))


def _crop(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = roi
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + width), min(frame_h, y + height)
    return frame[y0:y1, x0:x1]


def locate_scoreboard(frame: np.ndarray) -> tuple[tuple[int, int, int, int], Reading] | None:
    """Pick the crop that actually contains a score."""
    height, width = frame.shape[:2]
    best: tuple[tuple, tuple[int, int, int, int], Reading] | None = None
    for roi in candidate_rois(width, height):
        reading = read_crop(_crop(frame, roi))
        if reading is None:
            continue
        # Real score digits are large. A noisy full-frame crop can invent a
        # higher correlation from tiny junk, so digit height outranks it.
        digit_height = max((box[3] for box in reading.score_boxes), default=0)
        rank = (reading.clock is not None, digit_height, round(reading.confidence, 3), -len(reading.raw))
        if best is None or rank > best[0]:
            best = (rank, roi, reading)
    if best is None:
        return None
    return best[1], best[2]


def read_frame(frame: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> Reading | None:
    """Read a score from a full broadcast frame."""
    if roi is not None:
        return read_crop(_crop(frame, roi))
    located = locate_scoreboard(frame)
    if located is None:
        return None
    return located[1]


def _signature(gray: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    patches = []
    height, width = gray.shape
    for x, y, box_w, box_h in boxes:
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(width, int(x + box_w)), min(height, int(y + box_h))
        if x1 <= x0 or y1 <= y0:
            continue
        patch = cv2.resize(gray[y0:y1, x0:x1], (24, 32), interpolation=cv2.INTER_AREA)
        patches.append(patch)
    if not patches:
        return cv2.resize(gray, (96, 24), interpolation=cv2.INTER_AREA)
    return np.concatenate(patches, axis=1)


def _signature_changed(previous: np.ndarray | None, current: np.ndarray) -> bool:
    if previous is None or previous.shape != current.shape:
        return True
    delta = np.abs(previous.astype(np.int16) - current.astype(np.int16))
    return float(delta.mean()) > 14.0


class _ScoreState:
    """Confirm a score only after repeated reads, and emit a goal only on +1."""

    def __init__(self, confirmations: int, correction_hits: int) -> None:
        self.confirmations = confirmations
        self.correction_hits = correction_hits
        self.confirmed: tuple[int, int] | None = None
        self.pending: tuple[int, int] | None = None
        self.pending_hits = 0
        self.pending_at: tuple[float, int] | None = None
        self.goals: list[GoalEvent] = []

    def observe(self, reading: Reading | None, time_s: float, frame_index: int) -> None:
        if reading is None:
            self.pending = None
            self.pending_hits = 0
            return
        score = reading.score
        if score == self.confirmed:
            self.pending = None
            self.pending_hits = 0
            return
        if score == self.pending:
            self.pending_hits += 1
        else:
            self.pending = score
            self.pending_hits = 1
            self.pending_at = (time_s, frame_index)
        if self.pending_hits < self.confirmations:
            return
        if self.confirmed is None:
            self.confirmed = score
            self.pending = None
            self.pending_hits = 0
            return
        home_delta = score[0] - self.confirmed[0]
        away_delta = score[1] - self.confirmed[1]
        if (home_delta, away_delta) in {(1, 0), (0, 1)}:
            when_s, when_frame = self.pending_at or (time_s, frame_index)
            self.goals.append(
                GoalEvent(
                    time_s=when_s,
                    frame_index=when_frame,
                    home=score[0],
                    away=score[1],
                    previous_home=self.confirmed[0],
                    previous_away=self.confirmed[1],
                )
            )
            self.confirmed = score
            self.pending = None
            self.pending_hits = 0
            return
        if self.pending_hits >= self.correction_hits:
            # A stable but implausible jump is a bad baseline, not a highlight.
            self.confirmed = score
            self.pending = None
            self.pending_hits = 0


def _observe_sample(
    state: _ScoreState,
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    time_s: float,
    frame_index: int,
    last_reading: Reading | None,
    last_signature: np.ndarray | None,
    counters: dict[str, int],
) -> tuple[Reading | None, np.ndarray | None]:
    crop = _crop(frame, roi)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    boxes = last_reading.score_boxes if last_reading is not None else []
    signature = _signature(gray, boxes)
    if last_reading is not None and not _signature_changed(last_signature, signature):
        counters["skipped"] += 1
        state.observe(last_reading, time_s, frame_index)
        return last_reading, signature
    counters["ocr"] += 1
    reading = read_crop(crop)
    state.observe(reading, time_s, frame_index)
    if reading is None:
        return last_reading, last_signature
    return reading, _signature(gray, reading.score_boxes)


def track_frames(
    frames: list[np.ndarray],
    fps: float,
    sample_fps: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    confirmations: int = 2,
    correction_hits: int = 4,
) -> TrackResult:
    """Track scores across frames that are already in memory."""
    if not frames:
        return TrackResult([], None, roi, 0, 0, 0)
    fps = fps or 25.0
    sample_fps = fps if sample_fps is None else sample_fps
    step = max(1, int(round(fps / max(sample_fps, 0.1))))
    sampled = list(range(0, len(frames), step))
    locked = roi
    if locked is None:
        votes: list[tuple[int, int, int, int]] = []
        for index in sampled[:5]:
            located = locate_scoreboard(frames[index])
            if located is not None:
                votes.append(located[0])
        if votes:
            locked = Counter(votes).most_common(1)[0][0]
        else:
            height, width = frames[0].shape[:2]
            locked = candidate_rois(width, height)[0]
    state = _ScoreState(confirmations, correction_hits)
    counters = {"ocr": 0, "skipped": 0}
    last_reading: Reading | None = None
    last_signature: np.ndarray | None = None
    for index in sampled:
        last_reading, last_signature = _observe_sample(
            state,
            frames[index],
            locked,
            index / fps,
            index,
            last_reading,
            last_signature,
            counters,
        )
    return TrackResult(
        goals=state.goals,
        final_score=state.confirmed,
        roi=locked,
        ocr_calls=counters["ocr"],
        frames_sampled=len(sampled),
        samples_skipped=counters["skipped"],
    )


def _probe(path: str) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(path)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"could not read frames from {path}")
    return fps, width, height, count


def _lock_roi_in_file(path: str, fps: float, count: int, explicit: tuple[int, int, int, int] | None):
    if explicit is not None:
        return explicit
    if count <= 0:
        return None
    capture = cv2.VideoCapture(path)
    votes: list[tuple[int, int, int, int]] = []
    for fraction in (0.04, 0.18, 0.4, 0.62, 0.85):
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(count - 1, int(count * fraction)))
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        located = locate_scoreboard(frame)
        if located is not None:
            votes.append(located[0])
    capture.release()
    if not votes:
        return None
    return Counter(votes).most_common(1)[0][0]


def ffmpeg_sample_command(path: str, sample_fps: float, hwaccel: str | None = None) -> list[str]:
    """Build the ffmpeg command that samples frames.

    ``hwaccel`` is an ffmpeg hardware decoder such as ``cuda``. It is placed
    before the input. A machine without that decoder should leave it unset;
    the caller falls back to OpenCV when ffmpeg produces no frames.
    """
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if hwaccel:
        command.extend(["-hwaccel", hwaccel])
    command.extend(
        [
            "-i",
            path,
            "-vf",
            f"fps={sample_fps}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
    )
    return command


def timeline_document(result: TrackResult) -> dict:
    """JSON-ready scoreboard timeline."""
    return {
        "final_score": list(result.final_score) if result.final_score is not None else None,
        "roi": list(result.roi) if result.roi is not None else None,
        "ocr_calls": result.ocr_calls,
        "frames_sampled": result.frames_sampled,
        "samples_skipped": result.samples_skipped,
        "goals": [
            {
                "time_s": goal.time_s,
                "previous": [goal.previous_home, goal.previous_away],
                "score": [goal.home, goal.away],
            }
            for goal in result.goals
        ],
        "samples": [
            {"time_s": time_s, "score": list(score) if score is not None else None}
            for time_s, score in result.samples
        ],
    }


def _iter_ffmpeg(
    path: str,
    sample_fps: float,
    fps: float,
    width: int,
    height: int,
    hwaccel: str | None = None,
):
    """Yield sampled frames, or nothing if ffmpeg cannot decode the file."""
    if shutil.which("ffmpeg") is None:
        return
    command = ffmpeg_sample_command(path, sample_fps, hwaccel)
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return
    assert process.stdout is not None
    frame_bytes = width * height * 3
    buffer = bytearray()
    index = 0
    try:
        while True:
            if len(buffer) < frame_bytes:
                chunk = process.stdout.read(frame_bytes - len(buffer))
                if not chunk:
                    break
                buffer.extend(chunk)
                continue
            raw = bytes(buffer[:frame_bytes])
            del buffer[:frame_bytes]
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            time_s = index / sample_fps
            yield time_s, int(round(time_s * fps)), frame
            index += 1
    finally:
        process.stdout.close()
        process.wait()


def _iter_opencv(path: str, sample_fps: float, fps: float):
    capture = cv2.VideoCapture(path)
    step = max(1, int(round(fps / max(sample_fps, 0.1))))
    index = 0
    while True:
        if not capture.grab():
            break
        if index % step == 0:
            ok, frame = capture.retrieve()
            if ok and frame is not None:
                yield index / fps, index, frame
        index += 1
    capture.release()


def _iter_samples(
    path: str,
    sample_fps: float,
    fps: float,
    width: int,
    height: int,
    hwaccel: str | None = None,
):
    produced = False
    for sample in _iter_ffmpeg(path, sample_fps, fps, width, height, hwaccel):
        produced = True
        yield sample
    if produced:
        return
    yield from _iter_opencv(path, sample_fps, fps)


def track_video(
    path: str,
    sample_fps: float = 2.0,
    roi: tuple[int, int, int, int] | None = None,
    confirmations: int = 2,
    correction_hits: int = 4,
    progress: bool = False,
    hwaccel: str | None = None,
) -> TrackResult:
    """Scan a match video for scoreboard goals. CPU only, about one read per score change."""
    fps, width, height, count = _probe(path)
    locked = _lock_roi_in_file(path, fps, count, roi)
    if locked is None:
        locked = candidate_rois(width, height)[1]
    state = _ScoreState(confirmations, correction_hits)
    counters = {"ocr": 0, "skipped": 0}
    last_reading: Reading | None = None
    last_signature: np.ndarray | None = None
    frames_sampled = 0
    last_report = -1
    user_locked = roi is not None
    relocked = user_locked
    samples: list[tuple[float, tuple[int, int] | None]] = []
    for time_s, frame_index, frame in _iter_samples(path, sample_fps, fps, width, height, hwaccel):
        if not user_locked and frames_sampled == 0:
            located = locate_scoreboard(frame)
            if located is not None:
                locked = located[0]
        frames_sampled += 1
        last_reading, last_signature = _observe_sample(
            state,
            frame,
            locked,
            time_s,
            frame_index,
            last_reading,
            last_signature,
            counters,
        )
        if not relocked and frames_sampled == 8 and state.confirmed is None:
            located = locate_scoreboard(frame)
            relocked = True
            if located is not None:
                locked = located[0]
                last_reading = None
                last_signature = None
        samples.append((time_s, state.confirmed))
        if progress and int(time_s) // 30 != last_report:
            last_report = int(time_s) // 30
            stamp = f"{int(time_s) // 60:02d}:{int(time_s) % 60:02d}"
            print(f"  {stamp}  score={state.confirmed}  ocr_calls={counters['ocr']}  skipped={counters['skipped']}")
    return TrackResult(
        goals=state.goals,
        final_score=state.confirmed,
        roi=locked,
        ocr_calls=counters["ocr"],
        frames_sampled=frames_sampled,
        samples_skipped=counters["skipped"],
        samples=samples,
    )
