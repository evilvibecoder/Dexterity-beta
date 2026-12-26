"""Auto Angler: does the Angler's fish quests one after another.

You stand next to an Angler. Loop: talk (E) -> read which fish is wanted -> look for it in the
bag (G) -> hold it -> talk again and hand it in -> wait until the Angler has a new job.

Handing in a fish can't be undone, so:
- only plain fish are used unless special ones are allowed (shiny, big, mutated...);
- the name over the character's head must be the wanted fish before "Yeah, here it is!" is clicked;
- in the bag nothing above the list is ever clicked (Sell All, Appraise and Enchant are there).

Screen reading + normal clicks and keys only.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import screentext
from .screentext import Line, plain

VK_E, VK_G, VK_ENTER, VK_BACK = 0x45, 0x47, 0x0D, 0x08

COLS, ROWS = 9, 4
# bag layout in "bag units": 1 unit = 1 px in a 2560 x 1369 client; origin = middle of "Sort By"
SPAN = 773.0                              # "Sort By" -> "View"
SEARCH = (642, 8)                         # right end of the search box: the caret goes to the end
CELL0, PITCH = (117, 69), 69.1            # middle of the first fish, distance between fish
WEIGHT = 27.4                             # "4.6Kg" is this far below the middle of its fish
LIST = (36, 317)                          # top and bottom of the list


class Stopped(Exception):
    pass


class Halt(Exception):
    """Can't go on; the text tells the user why."""


def clear(img: np.ndarray) -> np.ndarray:
    """The Angler's words are bright, in any colour, over the game: make them black on white."""
    v = 255 - np.clip((img.max(axis=2).astype(np.int16) - 110) * 2, 0, 255).astype(np.uint8)
    return np.repeat(v[:, :, None], 3, axis=2)


def colour(img: np.ndarray) -> np.ndarray:
    """Coloured words over something grey or white: black on white."""
    v = img.astype(np.int16)
    v = 255 - np.clip((v.max(axis=2) - v.min(axis=2)) * 3, 0, 255).astype(np.uint8)
    return np.repeat(v[:, :, None], 3, axis=2)


def alike(a: str, b: str) -> float:
    return SequenceMatcher(None, plain(a), plain(b)).ratio()


def rows_of(lines: List[Line]) -> str:
    """The lines as running text: top to bottom, left to right in a row."""
    rows: List[List[Line]] = []
    for ln in sorted(lines, key=lambda l: l.center[1]):
        if rows and abs(ln.center[1] - rows[-1][0].center[1]) < 0.6 * max(ln.h, rows[-1][0].h):
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return " ".join(l.text for r in rows for l in sorted(r, key=lambda l: l.x))


@dataclass
class Say:
    kind: str                             # ask / offer / need / wait / hold / thanks / bye
    fish: str = ""
    seconds: int = 0
    place: str = ""


def parse(text: str) -> Optional[Say]:
    """What the Angler says right now (the words come in one by one: None until it makes sense)."""
    t = re.sub(r"\s+", " ", text.replace("\u2019", "'"))
    m = re.search(r"d[il1]d you get the ([\w' .\-]+?) ?\?", t, re.I)
    if m:
        return Say("ask", m.group(1).strip())
    if re.search(r"fish went ext", t, re.I):
        return Say("bye")
    m = re.search(r"hold out the ([\w' .\-]+?) so ", t, re.I)
    if m:
        return Say("hold", m.group(1).strip())
    m = re.search(r"need you to (?:find|get|catch)(?: me)? (?:an? )?([\w' .\-]+?) (?:in|at|from|around|near) ([\w' \-]*)", t, re.I)
    if m:
        place = re.match(r"(?:the )?([A-Z][\w'\-]+(?: (?:of|the|[A-Z][\w'\-]+))*)", m.group(2))
        return Say("need", m.group(1).strip(), place=place.group(1) if place else "")
    if re.search(r"any new jo\w{1,2}s?\b", t, re.I):
        m = re.search(r"\b(\d{1,3})\b[^0-9]*se", t[t.lower().find("any new"):], re.I)
        return Say("wait", seconds=int(m.group(1)) if m else 0)
    if re.search(r"may have a job|the job\?", t, re.I):
        return Say("offer")
    if re.search(r"was completed|come ?back later for another", t, re.I):
        return Say("thanks")
    if re.search(r"when you'?re done", t, re.I):
        return Say("bye")
    return None


@dataclass
class Bag:
    x: float                              # origin on the picture
    y: float
    u: float                              # size of one unit in pixels

    def at(self, ux: float, uy: float) -> Tuple[int, int]:
        return int(round(self.x + ux * self.u)), int(round(self.y + uy * self.u))

    def cell(self, col: int, row: int, shift: float = 0.0) -> Tuple[int, int]:
        return self.at(CELL0[0] + col * PITCH, CELL0[1] + row * PITCH + shift)


def find_bag(lines: List[Line]) -> Optional[Bag]:
    """The open bag, from its two headings; None when it is closed."""
    left = [l for l in lines if alike(l.text, "Sort By") > 0.8]
    right = [l for l in lines if alike(l.text, "View") > 0.8]
    for a in left:
        for b in right:
            dx, dy = b.center[0] - a.center[0], abs(b.center[1] - a.center[1])
            if dx > 150 and dy < 0.03 * dx:
                return Bag(a.center[0], (a.center[1] + b.center[1]) / 2, dx / SPAN)
    return None


@dataclass
class Fish:
    pos: Tuple[int, int]
    text: str
    plain: bool                           # nothing but the name on it


def scrolled(lines: List[Line], bag: Bag) -> Optional[float]:
    """How far the rows are from their places at the top of the list, from the weights."""
    turns = []
    for ln in lines:
        y = (ln.center[1] - bag.y) / bag.u
        if re.fullmatch(r"[\d.,]+ ?kg", ln.text.strip(), re.I) and LIST[0] < y < LIST[1]:
            turns.append(((y - WEIGHT - CELL0[1]) / PITCH) * 2 * np.pi)
    if len(turns) < 1:
        return None
    mean = np.exp(1j * np.array(turns)).mean()
    if abs(mean) < 0.9:                       # they don't agree: still moving
        return None
    return float(np.angle(mean) / (2 * np.pi) * PITCH)


def stacks(lines: List[Line], bag: Bag) -> Optional[int]:
    """How many tiles the search found, from "52 Items - 48 Stacks"."""
    for ln in lines:
        m = re.search(r"([\dOo]+) ?st[a-z]cks?", ln.text, re.I)
        if m and abs(ln.center[1] - bag.y) < 25 * bag.u:
            return int(re.sub("[Oo]", "0", m.group(1)))
    return None


def rows_shift(lines: List[Line], bag: Bag) -> Optional[float]:
    n = stacks(lines, bag)
    return 0.0 if n is not None and n <= COLS * ROWS else scrolled(lines, bag)    # few fish: can't scroll


def fish_in(lines: List[Line], bag: Bag, name: str) -> List[Fish]:
    """The wanted fish on the bag page that is showing, in order."""
    out = []
    want = plain(name)
    shift = rows_shift(lines, bag)
    if shift is None:
        return out
    for row in range(-1, ROWS + 1):
        y = CELL0[1] + row * PITCH + shift
        if y - 30 < LIST[0] or y + 30 > LIST[1]:                    # cut off at the edge
            continue
        for col in range(COLS):
            cx, cy = bag.cell(col, row, shift)
            r = 0.5 * PITCH * bag.u
            mine = [l for l in lines if abs(l.center[0] - cx) < r and abs(l.center[1] - cy) < r]
            words = [l for l in mine if l.center[1] < cy + 15 * bag.u                  # not the weight
                     and not re.fullmatch(r"[x\u00d7]? ?\d+", l.text.strip(), re.I)    # not "x2"
                     and l.center[1] > cy - 26 * bag.u]
            if not words:
                continue
            text = plain(rows_of(words))
            tail = " ".join(text.split()[-len(want.split()):])
            if alike(tail, want) < 0.85:
                continue
            # A tag the reader can't see (dark red "Naughty") still pushes the name down: a plain
            # fish has its name exactly in the middle.
            mid = (min(l.y for l in words) + max(l.y + l.h for l in words)) / 2
            only = len(text.split()) == len(want.split()) and alike(text, want) >= 0.85
            out.append(Fish((cx, cy), text, only and abs(mid - cy) < 4.5 * bag.u))
    return out


class Screen:
    """The real game. The tests use a pretend one with the same methods."""

    def __init__(self) -> None:
        import mss
        self.sct = mss.mss()

    def rect(self):
        from .win32_utils import find_roblox_client_rect
        return find_roblox_client_rect()

    def focus(self) -> None:
        """Bring the game to the front without a click: a click would cast a rod that is out."""
        from .win32_utils import ensure_roblox_cast_ready, find_roblox_hwnd, user32
        if not self.ready():
            user32.SetForegroundWindow(find_roblox_hwnd())
            time.sleep(0.3)
        if not self.ready():
            ensure_roblox_cast_ready(self.rect())

    def ready(self) -> bool:
        from .win32_utils import is_roblox_foreground
        return is_roblox_foreground()

    def grab(self) -> np.ndarray:
        x, y, w, h = self.rect()
        return np.asarray(self.sct.grab({"left": x, "top": y, "width": w, "height": h}))[:, :, :3]

    def click(self, x: int, y: int) -> None:
        from .win32_utils import move_and_click
        r = self.rect()
        move_and_click(r[0] + x, r[1] + y)

    def hover(self, x: int, y: int) -> None:
        from .win32_utils import move_cursor
        r = self.rect()
        move_cursor(r[0] + x, r[1] + y)

    def key(self, vk: int, hold: float = 0.04) -> None:
        from .win32_utils import key_tap
        key_tap(vk, hold)

    def wheel(self, notches: int) -> None:
        from .win32_utils import mouse_wheel
        mouse_wheel(notches)

    def close(self) -> None:
        self.sct.close()


KEYS = {" ": 0x20, "'": 0xDE, "-": 0xBD, ".": 0xBE}


class AutoAngler:
    def __init__(self, count: int, special: bool, log: Callable[[str], None],
                 on_done: Optional[Callable[[str], None]] = None, screen=None,
                 read=screentext.read, pace: float = 1.0) -> None:
        self.count, self.special = max(0, int(count)), bool(special)      # count 0 = no limit
        self.log, self.on_done = log, on_done
        self.screen, self.read, self.pace = screen, read, pace
        self.done = 0
        self.fish = self.place = ""
        self.missing = False                    # stopped because the fish isn't in the bag
        self.message = "Starting"
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    # ---- start / stop
    @property
    def running(self) -> bool:
        return self._th is not None and self._th.is_alive()

    def start(self) -> None:
        if not self.running:
            self._stop.clear()
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            why = self._work()
        except Stopped:
            why = "stopped"
        except Halt as e:
            why = str(e)
        except Exception as e:                      # never die silently
            why = f"error: {e}"
        self.message = why[:1].upper() + why[1:]
        try:
            self.log(f"Auto angler: {why} ({self.done} done)")
        finally:
            if self.on_done:
                self.on_done(why)

    # ---- small steps
    def _sleep(self, sec: float) -> None:
        if self._stop.wait(sec * self.pace):
            raise Stopped

    def _ready(self) -> None:
        """Before every click and key: only ever into Roblox."""
        told = False
        while True:
            if self._stop.is_set():
                raise Stopped
            if self.screen.rect() is None:
                raise Halt("Roblox closed")
            if self.screen.ready():
                return
            if not told:
                told, self.message = True, "Paused: click on Roblox to go on"
            self._sleep(0.3)

    def _key(self, vk: int, hold: float = 0.04) -> None:
        self._ready()
        self.screen.key(vk, hold)

    def _click(self, pos: Tuple[int, int]) -> None:
        self._ready()
        self.screen.click(*pos)

    def _look(self, x0=0.0, y0=0.0, x1=1.0, y1=1.0, words=None, big=False) -> List[Line]:
        """Read a part of the game window; places are in window pixels."""
        self._ready()
        img = self.screen.grab()
        h, w = img.shape[:2]
        ax, ay = int(x0 * w), int(y0 * h)
        part = img[ay:int(y1 * h), ax:int(x1 * w)]
        lines = self.read(words(part) if words else part, 1 if big and h >= 1000 or h >= 1800 else 2)
        return [Line(l.text, l.x + ax, l.y + ay, l.w, l.h) for l in lines]

    def _dialog(self) -> List[Line]:
        return self._look(0.385, 0.12, 0.66, 0.62, words=clear)

    # ---- talking
    def _talk(self) -> Say:
        """Press E and wait for a whole sentence."""
        for _ in range(4):
            self._key(VK_E, 0.06)
            say = self._listen(4.0)
            if say is not None:
                return say
            self._zoom_in()
        raise Halt("can't see the Angler talking. Stand right next to them, so that E Talk shows")

    def _listen(self, sec: float, kinds: Tuple[str, ...] = ()) -> Optional[Say]:
        last = None
        for _ in range(int(sec / 0.35)):
            self._sleep(0.35)
            say = parse(rows_of(self._dialog()))
            if say is None and "thanks" in kinds:            # the "Angler Quest was completed!" banner
                say = parse(rows_of(self._look(0.36, 0.70, 0.64, 0.86)))
            if say is not None and (not kinds or say.kind in kinds):
                if say == last:                     # twice the same: the sentence is finished
                    return say
                last = say
        return last

    def _choose(self, *answers: str) -> bool:
        """Click one of the numbered answers."""
        for _ in range(10):
            for ln in self._dialog():
                got = plain(ln.text)
                if any(plain(a) in got or alike(got, a) > 0.75 for a in answers):
                    self._click(ln.center)
                    return True
            self._sleep(0.3)
        self._zoom_in()
        return False

    def _zoom_in(self) -> None:
        """The words are small when the camera is far out."""
        self._ready()
        h, w = self.screen.grab().shape[:2]
        self.screen.hover(w // 2, int(0.36 * h))
        for _ in range(2):
            self.screen.wheel(1)
            self._sleep(0.1)
        self._sleep(0.4)

    # ---- the bag
    def _bag(self) -> Optional[Bag]:
        return find_bag(self._look(0.25, 0.55, 0.78, 1.0))

    def _open_bag(self) -> Bag:
        for _ in range(3):
            bag = self._bag()
            if bag is not None:
                return bag
            self._key(VK_G)
            for _ in range(5):
                self._sleep(0.35)
                bag = self._bag()
                if bag is not None:
                    return bag
        raise Halt("the bag didn't open (G)")

    def _close_bag(self) -> None:
        for _ in range(3):
            if self._bag() is None:
                return
            self._key(VK_G)
            self._sleep(0.7)
        raise Halt("the bag didn't close (G)")

    def _search(self, bag: Bag, name: str) -> None:
        for _ in range(3):
            self._click(bag.at(*SEARCH))
            self._sleep(0.3)
            for _ in range(32):
                self._key(VK_BACK, 0.01)
                self._sleep(0.012)
            for ch in name.lower():
                vk = ord(ch.upper()) if ch.isalnum() and ch.isascii() else KEYS.get(ch)
                if vk:
                    self._key(vk, 0.02)
                    self._sleep(0.045)
            self._key(VK_ENTER)                     # leaves the box, the caret goes away
            self._sleep(0.9)
            x0, y0 = bag.at(395, -12)
            x1, y1 = bag.at(700, 28)
            got = rows_of([l for l in self._look(0.25, 0.55, 0.78, 1.0)
                           if x0 < l.center[0] < x1 and y0 < l.center[1] < y1])
            if alike(got, name) >= 0.75:
                return
        raise Halt("couldn't type into the bag's search")

    def _pick(self, name: str) -> bool:
        """Hold the wanted fish. False: none in the bag that may be used."""
        bag = self._open_bag()
        self._search(bag, name)
        special, before, unread = "", None, False
        for _ in range(12):                         # the list stays where it was scrolled to: go to the top
            now = self._page(bag)[1]
            if now == before:
                break
            before = now
            self._wheel(bag, 10)
        before = None
        for _page in range(80):
            lines, now = self._page(bag)
            total = stacks(lines, bag)
            found = fish_in(lines, bag, name)
            for words, big in ((clear, True), (clear, False), (None, True)):
                if found or total == 0:
                    break                           # else: maybe misread, look in other ways
                more = self._look(0.25, 0.55, 0.78, 1.0, words=words, big=big)
                found = fish_in(more, bag, name)
            if found and not special:
                special = found[-1].text.title()
            unread = unread or (total != 0 and not found)
            good = [f for f in found if f.plain]
            if good:
                return self._take(good[-1], name)   # sorted by weight: the lightest one here
            if now == before:                       # end of the list
                break
            before = now
            self._wheel(bag, -1)
        if self.special and found:
            return self._take(found[-1], name)
        self._only_special = special
        self._unread = unread and not special
        return False

    def _page(self, bag: Bag):
        """What the list shows once it stands still, and a short form of it for comparing."""
        for _ in range(4):
            lines = self._look(0.25, 0.55, 0.78, 1.0)
            if rows_shift(lines, bag) is not None:
                break
            self._sleep(0.25)                       # still moving (or empty)
        top, end = bag.at(0, LIST[0])[1], bag.at(0, LIST[1])[1]
        return lines, sorted((plain(l.text), (l.center[1] + 2) // 6) for l in lines
                             if top < l.center[1] < end and re.search(r"\dkg$", l.text, re.I))

    def _wheel(self, bag: Bag, notches: int) -> None:
        self._ready()
        self.screen.hover(*bag.at(CELL0[0] + 4 * PITCH, 175))
        for _ in range(abs(notches)):
            self._ready()
            self.screen.wheel(1 if notches > 0 else -1)
            self._sleep(0.03)
        self.screen.hover(*bag.at(76, 175))         # beside the fish: no price tag over them
        self._sleep(0.45)

    def _take(self, fish: Fish, name: str) -> bool:
        """Click the fish and make sure it is in hand (read while the bag still blurs the game)."""
        for _ in range(3):
            self._click(fish.pos)
            self._sleep(0.6)
            held = self._holding(name)
            if held == "special" and not self.special:
                self._click(fish.pos)               # put it away again
                raise Halt(f"that {name} turned out to be a special one, so it was put back")
            if held:
                return True                         # else: it was in hand already and was put away
        raise Halt(f"can't see the {name} in your hand, so nothing was handed in")

    def _holding(self, name: str) -> str:
        """"plain", "special" or "": the name of the held fish floats over the character, a
        special fish has its tag on a line of its own between the player's name and the fish's."""
        for words, big in ((clear, True), (None, True), (colour, True), (None, False), (clear, False)) * 2:
            lines = self._look(0.36, 0.40, 0.64, 0.66, words=words, big=big)
            for ln in lines:
                got = plain(ln.text)
                if "?" in ln.text:
                    continue
                if alike(got, name) >= 0.8:
                    above = {round(l.center[1] / max(8, ln.h)) for l in lines if len(plain(l.text)) >= 3
                             and 0.5 * ln.h < ln.center[1] - l.center[1] < 3.2 * ln.h}
                    return "special" if len(above) >= 2 else "plain"
                if got.endswith(" " + plain(name)):
                    return "special"
            self._sleep(0.1)
        return ""

    # ---- the loop
    def _work(self) -> str:
        own = self.screen is None
        if own:
            why = screentext.available()
            if why:
                return f"can't read text on this PC ({why})"
            self.screen = Screen()
        try:
            if self.screen.rect() is None:
                return "Roblox not found"
            self.screen.focus()
            self._sleep(0.4)
            if self._bag() is not None:
                self._close_bag()
            misses = 0
            while not self.count or self.done < self.count:
                before = self.done
                self._step()
                misses = 0 if self.done > before or self._waited else misses + 1
                if misses >= 6:
                    return "the Angler didn't take the fish"
            return "all quests done"
        except Halt:
            if self.screen.rect() is not None and self._bag() is not None:
                self._close_bag()
            raise
        finally:
            if own:
                self.screen.close()

    def _step(self) -> None:
        self._waited = False
        self.message = "Talking to the Angler"
        say = self._talk()
        if say.kind == "wait":
            self._waited = True
            left = say.seconds + 1 if say.seconds else 15
            while left > 0:
                self.message = f"Next quest in {left} s"
                self._sleep(1.0)
                left -= 1
            return
        if say.kind == "offer":
            if not self._choose("What's the job?"):
                return
            say = self._listen(6.0, ("need",)) or say
            if say.kind == "need":
                self.fish, self.place = say.fish, say.place
                self.log(f"Auto angler: new quest, {say.fish}" + (f" from {say.place}" if say.place else ""))
                self._sleep(1.5)                    # let the talk end
            return                                  # the next talk asks for the fish
        if say.kind == "hold":
            self._choose("Nevermind.")
        if say.kind != "ask":
            self._sleep(1.5)
            return
        if alike(say.fish, self.fish) < 0.8:
            self.place = ""                         # an older quest: it no longer says where
        self.fish = say.fish
        self._choose("Not yet.")
        self._sleep(2.2)
        self._hand_in(say.fish)

    def _hand_in(self, name: str) -> None:
        self.message = f"Looking for {name} in your bag"
        self._only_special, self._unread = "", False
        found = self._pick(name)
        self._close_bag()
        if not found:
            self.missing = True
            if self._unread:
                raise Halt(f"couldn't read the {name} in your bag. Press Start to try again")
            where = f" from {self.place}" if self.place else ""
            raise Halt(f"your {name} is a special one ({self._only_special}), so it was kept. "
                       "Turn on \"Also hand in special fish\" to use it" if self._only_special
                       else f"you have no {name}. Catch one{where}, then press Start again: the quest stays open")
        self.message = f"Handing in {name}"
        say = self._talk()
        if say.kind != "ask" or alike(say.fish, name) < 0.8:
            return
        if not self._choose("Yeah, here it is!"):
            return
        say = self._listen(9.0, ("thanks", "hold"))
        if say is not None and say.kind == "thanks":
            self.done += 1
            self.log(f"Auto angler: handed in {name} (quest {self.done})")
        elif say is not None:
            self._choose("Nevermind.")
        self._sleep(2.0)
