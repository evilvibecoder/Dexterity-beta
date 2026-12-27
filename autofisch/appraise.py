"""Auto appraise for the Appraise Anywhere gamepass.

With the gamepass, Fisch puts an "Appraise" button in your inventory, so no NPC walk is needed.
Like other Fisch appraisal macros, the buttons are pointed out once (hover + countdown) and
saved as fractions of the Roblox window, so they keep working if the window size changes.

Loop: [click Appraise] -> [click Yes, if set] -> wait -> look at the watch spot -> repeat.
Stops after N appraisals, when the watch spot changes (e.g. a mutation tag appears on the fish
card), when Roblox goes away, or with F7 / Stop.

With `wanted` mutations the big label over the character is read instead (held fish, bag open):
    player's name / Mutation / FISH NAME / weight
before every click. An appraisal costs C$ and wipes the mutation that is there, so it never clicks
on when it can't tell what the fish has.

Screen reading + normal clicks only.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import screentext
from .mutations import find, maybe
from .screentext import plain
from .win32_utils import ensure_roblox_cast_ready, find_roblox_client_rect, is_roblox_foreground, move_and_click

try:
    import mss
except Exception:          # pragma: no cover
    mss = None

Point = Tuple[float, float]          # fraction of the Roblox client area


def to_screen(rect, p: Point) -> Tuple[int, int]:
    rx, ry, rw, rh = rect
    return int(rx + p[0] * rw), int(ry + p[1] * rh)


def to_rel(rect, x: int, y: int) -> Optional[Point]:
    rx, ry, rw, rh = rect
    fx, fy = (x - rx) / max(1, rw), (y - ry) / max(1, rh)
    if not (0 <= fx <= 1 and 0 <= fy <= 1):
        return None
    return round(fx, 4), round(fy, 4)


def grab_patch(sct, rect, p: Point, half: int = 10) -> np.ndarray:
    x, y = to_screen(rect, p)
    img = np.asarray(sct.grab({"left": x - half, "top": y - half, "width": 2 * half, "height": 2 * half}))
    return img[:, :, :3].astype(np.int16)


def patch_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


# ---- the label over the character. Sizes are fractions of the window height, measured on the live game.
LABEL = (0.34, 0.40, 0.66, 0.665)             # where it is with the bag open (x0, y0, x1, y1)
BIG = 0.022                                   # the fish's name is at least this tall
TAG = (0.022, 0.050)                          # the mutation is this far above the fish's name ...
ABOVE = (0.053, 0.075)                        # ... and then the player's name is pushed up to here


def alike(a: str, b: str) -> float:
    return SequenceMatcher(None, plain(a), plain(b)).ratio()


@dataclass
class Label:
    name: str = ""                            # "" = no fish label found
    tags: List[str] = field(default_factory=list)      # every reading of the line above the name
    weight: str = ""
    hidden: bool = False                      # there is a tag, but it can't be read

    @property
    def text(self) -> str:
        return " ".join(t for t in (max(self.tags, key=self.tags.count, default=""), self.name, self.weight) if t)

    def same(self, other: "Label") -> bool:
        return bool(self.weight) and self.weight == other.weight and bool(self.tags) == bool(other.tags) \
            and (not self.tags or alike(self.tags[0], other.tags[0]) > 0.7)


def label_box(watch: Optional[Point]) -> Tuple[float, float, float, float]:
    """The part of the window to read; a watch spot is the middle of the fish's name."""
    if not watch:
        return LABEL
    x, y = watch
    return max(0.0, x - 0.16), max(0.0, y - 0.16), min(1.0, x + 0.16), min(1.0, y + 0.10)


def _views(img: np.ndarray):
    """The picture as it is, bright words on their own, and coloured words on their own."""
    v = img.astype(np.int16)
    top, low = v.max(axis=2), v.min(axis=2)
    yield img
    for m in ((top - 110) * 2, (top - low) * 3):
        yield np.repeat((255 - np.clip(m, 0, 255)).astype(np.uint8)[:, :, None], 3, axis=2)


def _sharp(img: np.ndarray, y0: float, y1: float, cx: float, H: int) -> float:
    """How much writing there is between two rows (the open bag blurs the game behind it)."""
    step = max(1, int(round(H / 684)))
    half = int(0.107 * H)
    p = img[max(0, int(y0)):max(0, int(y1)), max(0, int(cx) - half):int(cx) + half].astype(float).mean(axis=2)
    ny, nx = p.shape[0] // step, p.shape[1] // step
    if ny < 2 or nx < 8:
        return 0.0
    p = p[:ny * step, :nx * step].reshape(ny, step, nx, step).mean(axis=(1, 3))
    return float((np.abs(p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) > 30).mean())


def read_label(img: np.ndarray, H: int, read=None) -> Label:
    """img: the part of the window with the label (BGR); H: height of the whole window."""
    read = read or screentext.read
    img = np.ascontiguousarray(img[:, :, :3])
    scales = (1, 2) if H >= 1000 else (2, 3)
    lines = [(i, l) for i, (v, k) in enumerate((v, k) for v in _views(img) for k in scales) for l in read(v, k)]
    mid = lambda l: (l.y + l.h / 2) / H
    kg = [l for _, l in lines if re.search(r"\d ?kg$", l.text.strip(), re.I)]
    big = [(i, l) for i, l in lines if l.h >= BIG * H and len(plain(l.text)) >= 3 and len(l.text.split()) <= 5
           and not re.search(r"\d ?kg$", l.text.strip(), re.I)]
    best: List = []                           # the tallest words that at least two readings agree on
    tall = lambda group: float(np.median([l.h for _, l in group]))
    for _, a in big:
        near = [(i, l) for i, l in big if abs(mid(l) - mid(a)) < 0.015 and abs(l.center[0] - a.center[0]) < 0.04 * H]
        if len({i for i, _ in near}) >= 2 and (not best or tall(near) > tall(best)):
            best = near
    if not best:
        return Label()
    ny = float(np.median([mid(l) for _, l in best]))
    cx = float(np.median([l.center[0] for _, l in best]))
    names = [plain(l.text) for _, l in best]
    out = Label(max(names, key=lambda n: (names.count(n), len(n))))
    for l in kg:
        if 0.015 < mid(l) - ny < 0.06:
            out.weight = l.text.strip()
    for _, l in lines:
        up = ny - mid(l)
        if TAG[0] <= up <= TAG[1] and abs(l.center[0] - cx) < 0.05 * H and "@" not in l.text \
                and "(" not in l.text and len(plain(l.text)) >= 3 and len(l.text.split()) <= 4:
            out.tags.append(l.text.strip())
    if not out.weight and (len(out.name.split()) > 3 or sum("!" in l.text for _, l in best) * 2 > len(best)):
        return Label()                        # "The morning has arrived!" is on top of it
    pushed = _sharp(img, (ny - ABOVE[1]) * H, (ny - ABOVE[0]) * H, cx, H) >= 0.12
    if not pushed:
        out.tags = []                         # that was the player's own name
    out.hidden = pushed and not out.tags
    return out


class AutoAppraiser:
    def __init__(self, appraise_pt: Point, confirm_pt: Optional[Point], watch_pt: Optional[Point],
                 count: int, delay: float, log: Callable[[str], None],
                 on_done: Optional[Callable[[str], None]] = None, *, wanted: Sequence[str] = ()) -> None:
        self.appraise_pt, self.confirm_pt, self.watch_pt = appraise_pt, confirm_pt, watch_pt
        self.count, self.delay = max(1, int(count)), max(0.8, float(delay))
        self.log, self.on_done = log, on_done
        self.done = 0
        self.wanted = tuple(wanted)
        self.last_seen = ""                   # what the label said last, for the window
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self._th is not None and self._th.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()

    def _finish(self, why: str) -> None:
        try:
            self.log(f"Auto appraise: {why} ({self.done} appraised)")
        finally:
            if self.on_done:
                self.on_done(why)

    def _run(self) -> None:
        try:
            why = self._work()
        except Exception as e:                     # never die silently: the Start button must come back
            why = f"error: {e}"
        self._finish(why)

    def _work(self) -> str:
        if mss is None:
            return "screen capture missing"
        if self.wanted:
            why = screentext.available()
            if why:
                return f"can't read text on this PC ({why})"
        rect = find_roblox_client_rect()
        if rect is None:
            return "Roblox not found"
        ensure_roblox_cast_ready(rect)
        time.sleep(0.2)
        with mss.mss() as sct:
            if self.wanted:
                return self._until_wanted(sct)
            base = grab_patch(sct, rect, self.watch_pt) if self.watch_pt else None
            while not self._stop.is_set() and self.done < self.count:
                rect = find_roblox_client_rect()
                if rect is None:
                    return "Roblox closed"
                if not is_roblox_foreground():         # another window is in front: don't click on it
                    if self._stop.wait(0.3):
                        break
                    continue
                move_and_click(*to_screen(rect, self.appraise_pt))
                if self._stop.wait(0.45):
                    break
                if self.confirm_pt:
                    move_and_click(*to_screen(rect, self.confirm_pt))
                if self._stop.wait(self.delay):
                    break
                self.done += 1
                if base is not None:
                    now = grab_patch(sct, rect, self.watch_pt)
                    d = patch_diff(base, now)
                    if d >= 18.0:
                        return "the watch spot changed - check your fish!"
        return "stopped" if self._stop.is_set() else "done"

    # ---- until a wanted mutation shows up
    PAUSE = 0.35                              # between two looks at the same label

    def _look(self, sct, rect) -> Label:
        rx, ry, rw, rh = rect
        x0, y0, x1, y1 = label_box(self.watch_pt)
        img = np.asarray(sct.grab({"left": rx + int(x0 * rw), "top": ry + int(y0 * rh),
                                   "width": int((x1 - x0) * rw), "height": int((y1 - y0) * rh)}))
        return read_label(img, rh)

    def _check(self, sct, before: Optional[Label]):
        """(why to stop, label). Looks again until the label can be read and has changed."""
        label, tries, unsure = Label(), 0, True
        while tries < (20 if unsure else 6):  # the game's announcements can cover it for some seconds
            if tries and self._stop.wait(self.PAUSE):
                return "stopped", label
            rect = find_roblox_client_rect()
            if rect is None:
                return "Roblox closed", label
            if not is_roblox_foreground():    # something else may be on top of the label
                if self._stop.wait(0.3):
                    return "stopped", label
                continue
            tries += 1
            label, unsure = self._look(sct, rect), True
            if label.name and self._first and alike(label.name[-len(self._first):], self._first) < 0.5:
                label = Label()               # some other text: the fish itself never changes
            if not label.name:
                continue
            self.last_seen = label.text
            for tag in label.tags:
                hit = find(tag, self.wanted)
                if hit:
                    self.last_seen = " ".join(filter(None, (hit, label.name, label.weight)))
                    return f"got {hit}!", label
            # some rods and events write it in front of the fish's name; a fish may be called
            # "Frozen ..." itself, so only a word that wasn't there at first counts
            if self._first is None:
                self._first = label.name
            hit = find(label.name, [w for w in self.wanted if not find(self._first, [w])])
            if hit and len(label.name.split()) > len(self._first.split()):
                return f"got {hit}!", label
            if label.hidden or any(maybe(t, self.wanted) for t in label.tags):
                continue                      # not sure: look again
            unsure = False
            if before is not None and label.same(before):
                continue                      # the new result may not be there yet
            return None, label
        if not label.name:
            return "can't see the fish's name over your character - hold the fish and keep the bag open", label
        if label.hidden or any(maybe(t, self.wanted) for t in label.tags):
            return "there may be a mutation I can't read - check your fish!", label
        return None, label                    # nothing new

    def _until_wanted(self, sct) -> str:
        self._first: Optional[str] = None
        why, label = self._check(sct, None)
        if why:
            return why.replace("got ", "it already has ", 1) if why.startswith("got ") else why
        same = 0
        while self.done < self.count:
            rect = find_roblox_client_rect()
            if rect is None:
                return "Roblox closed"
            if self._stop.is_set():
                return "stopped"
            if not is_roblox_foreground():
                if self._stop.wait(0.3):
                    return "stopped"
                why, label = self._check(sct, None)          # look again: anything may have happened
                if why:
                    return why
                continue
            move_and_click(*to_screen(rect, self.appraise_pt))
            if self._stop.wait(0.45):
                return "stopped"
            if self.confirm_pt:
                move_and_click(*to_screen(rect, self.confirm_pt))
            if self._stop.wait(self.delay):
                return "stopped"
            self.done += 1
            before = label
            why, label = self._check(sct, before)
            if why:
                return why
            same = same + 1 if label.same(before) else 0
            if same >= 3:
                return "nothing changes on the fish - check the Appraise button and your C$"
        return "done"
