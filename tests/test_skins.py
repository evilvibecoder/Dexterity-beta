"""Fallen Divinity (angel, devil) and Black Fairy: reading their reels, and whole catches with them."""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fakegame
from fakegame import Sim
from fakeskin import skin
from autofisch.skins import DIVINITY_MODE, FAIRY_MODE, SkinVision
from autofisch.vision import ReelVision
from test_engine import Rig, eq, fish

MODE = {"angel": DIVINITY_MODE, "devil": DIVINITY_MODE, "fairy": FAIRY_MODE}
TESTS = {}


class SkinSim(Sim):
    look = "angel"

    def draw(self, out, ox, oy, rw, rh):
        if self.phase != "reel":
            return super().draw(out, ox, oy, rw, rh)
        self.phase = "none"
        super().draw(out, ox, oy, rw, rh)
        self.phase = "reel"
        if not self.flash(self.clock.t):
            skin(out, ox, oy, rw, rh, self.look, self.fish, self.bar, self.bar_w, self.prog)


def reading(kind, W, H):
    rng, v = np.random.default_rng(5), SkinVision(MODE[kind])
    x, y, w, h = ReelVision.search_region(W, H)
    bg = Sim(rect=(0, 0, W, H)).bg(W, H)[y:y + h, x:x + w]
    bar, f, vb, vf, bw, e, p = .5, .5, 0., 0., .40, [], []
    for i in range(160):
        vb, vf = np.clip(vb + rng.normal(0, .003), -.015, .015), np.clip(vf + rng.normal(0, .003), -.013, .013)
        bar, f = bar + vb, f + vf
        if not bw / 2 <= bar <= 1 - bw / 2:
            bar, vb = float(np.clip(bar, bw / 2, 1 - bw / 2)), -vb / 2
        if not .02 <= f <= .98:
            f, vf = float(np.clip(f, .02, .98)), -vf / 2
        img = bg.copy()
        skin(img, x, y, W, H, kind, f, bar, bw, i / 170)
        r = v.analyze(img, W, H, x)
        assert r.present and v.own, (kind, W, i, r.reason)
        e.append((abs(r.det.fish_x - f), abs(r.det.bar_center - bar)))
        if v.progress is not None:
            p.append(abs(v.progress - i / 170))
    e = np.array(e)
    assert np.percentile(e, 95) < .015 and e.max() < .08, (kind, W, np.percentile(e, 95, axis=0), e.max(axis=0))
    assert len(p) > 120 and np.median(p) < .03, (kind, W, "progress", len(p), np.median(p or [9]))
    return f"off by {e.mean():.4f}, at most {e.max():.3f}"


def catching(kind, rect, **kw):
    s = SkinSim(rect=rect, shakes=1, win_rate=.22, lose_rate=.14, **kw)
    s.look = kind
    r = Rig(s, detector_mode=MODE[kind])
    assert r.run(fish(3), vmax=200), f"stuck: {r.states[-4:]} {r.messages[-3:]}"
    eq((s.fled, r.tel.lost, r.tel.catches), (0, 0, s.won), "lost, lost, caught")
    assert min(s.reel_inside) > .9, s.reel_inside
    return f"3 of 3, on the fish {min(s.reel_inside):.2f}"


def plain(mode):
    """The plain reel these rods had before (or with the look switched off) still works."""
    s = Sim(rect=(0, 0, 1280, 720), shakes=1)
    r = Rig(s, detector_mode=mode)
    assert r.run(fish(3), vmax=200), f"stuck: {r.messages[-3:]}"
    eq((s.fled, r.tel.catches), (0, s.won), "lost, caught")


def scenery():
    for W, H in ((1280, 720), (1920, 1080)):
        x, y, w, h = ReelVision.search_region(W, H)
        for m in (DIVINITY_MODE, FAIRY_MODE):
            v, bg = SkinVision(m), Sim(rect=(0, 0, W, H)).bg(W, H)
            assert not v.analyze(bg[y:y + h, x:x + w].copy(), W, H, x).present and not v.own


for _k in MODE:
    for _s in ((1920, 1080), (2560, 1369), (1280, 720)):
        TESTS[f"read_{_k}_{_s[0]}"] = lambda k=_k, s=_s: reading(k, *s)
    TESTS[f"catch_{_k}"] = lambda k=_k: catching(k, (0, 0, 1280, 720))
    TESTS[f"catch_{_k}_full_hd"] = lambda k=_k: catching(k, (0, 0, 1920, 1080), bar_w=.36, seed=3)
TESTS["plain_divinity"] = lambda: plain(DIVINITY_MODE)
TESTS["plain_fairy"] = lambda: plain(FAIRY_MODE)
TESTS["scenery"] = scenery

if __name__ == "__main__":
    pick, bad = sys.argv[1:], 0
    for name, f in TESTS.items():
        if pick and not any(p in name for p in pick):
            continue
        t = time.time()
        try:
            print(f"ok    {name}  {f() or ''}  ({time.time() - t:.0f} s)", flush=True)
        except Exception as e:
            bad += 1
            print(f"FAIL  {name}  {type(e).__name__}: {str(e)[:400]}", flush=True)
    print(f"{bad} failed", flush=True)
    os._exit(1 if bad else 0)
