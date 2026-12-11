"""The mission display drawn over the overview camera."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CYAN, WHITE, GREY = (40, 215, 255), (240, 246, 250), (150, 170, 185)
STATE = {"BROKEN": (255, 70, 60), "REPAIRING": (255, 175, 50), "REPAIRED": (60, 255, 120), "FAILED": (255, 70, 60)}
ZONE = {"safe": (40, 215, 255), "inner": (60, 255, 120), "middle": (255, 190, 60), "outer": (255, 90, 70), "lost": (150, 150, 150)}
_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.load_default(size)
    return _fonts[size]


def draw(img, sim):
    im = Image.fromarray(img).convert("RGB")
    w, h = im.size
    k = h / 720
    d = ImageDraw.Draw(im, "RGBA")

    def s(v):
        return int(v * k)

    def panel(x0, y0, x1, y1):
        d.rectangle((x0, y0, x1, y1), fill=(6, 12, 20, 205))
        d.rectangle((x0, y0, x0 + s(4), y1), fill=CYAN)

    g = abs(sim.g_vec[2]) / 9.81
    panel(s(24), s(24), s(404), s(146))
    d.text((s(44), s(36)), "GRAVITY SWAP", font=font(s(27)), fill=WHITE)
    d.text((s(44), s(76)), f"WORLD  {sim.physics.upper()}", font=font(s(18)), fill=CYAN)
    d.text((s(220), s(76)), f"GRAVITY  {g:.2f} g", font=font(s(18)), fill=CYAN)
    d.text((s(44), s(108)), f"MISSION TIME  {sim.time:04.1f} s", font=font(s(18)), fill=GREY)
    tracks = sim.hud.get("tracks")
    if tracks:
        panel(s(24), s(160), s(404), s(202 + 26 * len(tracks)))
        d.text((s(44), s(170)), "OBJECT MEMORY", font=font(s(16)), fill=GREY)
        for i, (name, z, t) in enumerate(tracks):
            y = s(196 + 26 * i)
            d.ellipse((s(44), y + s(5), s(54), y + s(15)), fill=ZONE[z])
            d.text((s(64), y), name.replace("_", " "), font=font(s(17)), fill=WHITE)
            d.text((s(210), y), z.upper(), font=font(s(17)), fill=ZONE[z])
            if z != "lost" and t < 99:
                d.text((s(290), y), f"exits {t:.0f} s", font=font(s(17)), fill=WHITE)
    panel(s(24), h - s(104), s(580), h - s(24))
    d.text((s(44), h - s(94)), f"TASK  {sim.hud.get('task', '')}", font=font(s(18)), fill=GREY)
    d.text((s(44), h - s(64)), sim.hud.get("step", ""), font=font(s(24)), fill=WHITE)
    state = sim.hud.get("state", "")
    f = font(s(20))
    tw = int(d.textlength(f"ROVER {state}", font=f))
    x0 = w - s(64) - tw
    panel(x0, h - s(72), w - s(24), h - s(24))
    d.text((x0 + s(22), h - s(60)), f"ROVER {state}", font=f, fill=STATE.get(state, WHITE))
    return np.asarray(im)
