"""Fallen Divinity's and Black Fairy's own reels, drawn after recordings of them (test helper)."""
import numpy as np


def skin(img, ox, oy, rw, rh, kind, fish, bar, bar_w, prog=0.3, noise=0):
    """Draw on img, a cut of the rw x rh window whose top left corner is (ox, oy)."""
    u, H, W = rh / 1080.0, img.shape[0], img.shape[1]
    cx, cy, tw = rw / 2 - ox, 0.8567 * rh - oy, 0.404 * rw
    x0 = cx - tw / 2

    def box(a, b, c, d, col):
        a, c, b, d = max(0, round(a)), min(W, round(c)), max(0, round(b)), min(H, round(d))
        if c > a and d > b:
            img[b:d, a:c] = col

    def pill(a, b, c, d, col):
        r = (d - b) / 2
        for y in range(max(0, round(b)), min(H, round(d))):
            q = r - np.sqrt(max(0.0, r * r - (y + 0.5 - b - r) ** 2))
            box(a + q, y, c - q, y + 1, col)
    if cy + 140 * u < 0 or cy - 90 * u > H:
        return
    bl, br, fx = x0 + (bar - bar_w / 2) * tw, x0 + (bar + bar_w / 2) * tw, x0 + fish * tw
    if kind == "angel":
        box(x0 - 20 * u, cy - 24 * u, x0 + tw + 20 * u, cy + 24 * u, (248, 248, 254))
        for side in (x0, x0 + tw - 60 * u):                                  # gold gems and swirls at the ends
            box(side, cy - 24 * u, side + 60 * u, cy - 6 * u, (245, 205, 45))
            box(side, cy + 8 * u, side + 60 * u, cy + 24 * u, (245, 205, 45))
        for k in (90, 125, 160):
            for y in range(-24, 24):
                box(x0 + (k + y * .5) * u, cy + y * u, x0 + (k + 6 + y * .5) * u, cy + (y + 1) * u, (240, 190, 60))
        pill(bl, cy - 22 * u, br, cy + 22 * u, (246, 200, 30))
        pill(bl + 9 * u, cy - 14 * u, br - 9 * u, cy + 14 * u, (236, 236, 248))
        box(fx - 4 * u, cy - 42 * u, fx + 4 * u, cy + 50 * u, (170, 170, 182))
        box(fx - 1 * u, cy - 42 * u, fx + 1 * u, cy + 50 * u, (128, 128, 144))
        py = 104
    elif kind == "devil":
        box(x0 - 10 * u, cy - 22 * u, x0 + tw + 10 * u, cy + 26 * u, (62, 54, 84))
        for i in range(int(tw / (4 * u))):                                    # its wavy pattern
            y = 14 * np.sin(i * .16)
            box(x0 + i * 4 * u, cy + (y - 3) * u, x0 + (i * 4 + 4) * u, cy + (y + 1) * u, (12, 10, 18))
            box(x0 + i * 4 * u, cy + (y + 1) * u, x0 + (i * 4 + 4) * u, cy + (y + 4) * u, (112, 100, 150))
        pill(bl, cy - 22 * u, br, cy + 22 * u, (4, 2, 6))
        pill(bl + 7 * u, cy - 15 * u, br - 7 * u, cy + 15 * u, (106, 102, 108))
        box(fx - 5 * u, cy - 36 * u, fx + 5 * u, cy + 28 * u, (22, 16, 32))
        box(fx - 1.5 * u, cy - 36 * u, fx + 1.5 * u, cy + 28 * u, (138, 130, 152))
        py = 91
    else:
        rng = np.random.default_rng(4)
        for i in range(90):                                                    # leaves around the neck
            a, b = rng.uniform(-.02, 1.0) * tw, rng.choice((-1, 1)) * rng.uniform(22, 48)
            box(x0 + a, cy + (b - 6) * u, x0 + a + 14 * u, cy + (b + 6) * u, rng.integers(10, 70, 3))
        box(x0 - 30 * u, cy - 24 * u, x0 + tw + 30 * u, cy + 24 * u, (24, 26, 22))
        for k in (-14, -7, 0, 7, 14):
            box(x0, cy + k * u, x0 + tw, cy + (k + 1.4) * u, (66, 68, 62))
        box(bl, cy - 20 * u, br, cy + 20 * u, (92, 104, 92))
        box(bl + 3 * u, cy - 17 * u, br - 3 * u, cy + 17 * u, (52, 42, 42))
        m = (bl + br) / 2
        box(m - 24 * u, cy - 11 * u, m + 24 * u, cy + 5 * u, (18, 18, 14))
        box(m - 24 * u, cy - 11 * u, m + 24 * u, cy - 9 * u, (170, 166, 150))
        for y in range(-52, 56):
            hw = 8.0 if y < 5 else 8.0 - (y - 5) * .14
            box(fx - hw * u, cy + y * u, fx, cy + (y + 1) * u, (84, 84, 80))
            box(fx, cy + y * u, fx + hw * u, cy + (y + 1) * u, (172, 172, 170))
        py = 54
    p0, p1 = cx - 0.1083 * rw, cx + 0.1083 * rw
    full, empty = ((110, 172, 108), (14, 14, 12)) if kind == "fairy" else ((250, 250, 252), (50, 42, 52))
    box(p0, cy + (py - 5) * u, p1, cy + (py + 5) * u, empty)
    box(p0, cy + (py - 5) * u, p0 + (p1 - p0) * prog, cy + (py + 5) * u, full)
