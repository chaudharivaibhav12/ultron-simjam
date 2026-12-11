"""Builds assets/rover_bench.xml: a space-station workshop with a broken mini-rover.

Run `PYTHONPATH=src python -m rover.sim.scene` after editing. Layout (m): +X right, +Y away from the
camera, +Z up. The arm is attached at the robot_base site.
"""
import math

import numpy as np
from PIL import Image, ImageFilter

from rover.paths import ASSETS

TEX = ASSETS / "textures"
BENCH_TOP = 0.40
ROBOT_BASE = (-0.32, 0.0, BENCH_TOP)
ROVER = (0.14, -0.10, BENCH_TOP)
SLOT_LOCAL = (0.04, 0.0, 0.1385)  # seated battery's centre in the rover's frame
SLOT = tuple(round(a + b, 4) for a, b in zip(ROVER, SLOT_LOCAL))
PARTS = ("battery", "antenna", "sensor_cube", "spare_wheel")
TOOLS = ("wrench", "screwdriver")
LOOSE = PARTS + TOOLS  # the tools are decoration: they float, but nothing kicks or tracks them
EARTH_R, EARTH_POS = 4.3, (5.9, 15.0, -1.5)
EARTH_TILT, EARTH_SPIN = -28, 60  # degrees

# start position and wxyz orientation of each loose object, per world
LAY_X = (0.7071, 0, 0.7071, 0)
START = {
    "earth": {
        "battery": ((0.10, 0.22, 0.4325), (1, 0, 0, 0)),
        "antenna": ((0.22, 0.31, 0.424), LAY_X),
        "sensor_cube": ((-0.05, 0.29, 0.435), (1, 0, 0, 0)),
        "spare_wheel": ((0.34, 0.27, 0.430), (1, 0, 0, 0)),
        "wrench": ((0.36, -0.30, 0.41), (0.7071, 0, 0, 0.7071)),
        "screwdriver": ((-0.12, -0.30, 0.416), LAY_X),
    },
    "space": {
        "battery": ((0.06, 0.17, 0.62), (1, 0, 0, 0)),
        "antenna": ((0.27, 0.03, 0.62), (0.85, 0.35, 0.3, 0.25)),
        "sensor_cube": ((0.20, 0.17, 0.60), (0.97, 0, 0, 0.22)),
        "spare_wheel": ((0.02, -0.13, 0.62), (0.8, 0.5, 0.2, 0.25)),
        "wrench": ((0.62, 0.55, 1.12), (0.75, 0.3, 0.5, 0.3)),
        "screwdriver": ((-0.55, 0.62, 1.28), (0.9, 0.4, 0.1, 0.1)),
    },
}
START["moon"] = START["earth"]

VIS = 'contype="0" conaffinity="0"'


def textures():
    W, H = 2048, 1024
    e = np.asarray(Image.open(TEX / "earth_atmos_2048.jpg").convert("RGB").resize((W, H)), float) / 255
    c = Image.open(TEX / "earth_clouds_1024.png")
    c = c.convert("RGBA").split()[-1] if c.mode in ("RGBA", "LA", "PA") or "transparency" in c.info else c.convert("L")
    c = c.resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2.5))
    c = (np.asarray(c, float) / 255)[..., None] ** 2 * 0.55
    out = e * 1.15 * (1 - c) + c
    Image.fromarray((np.clip(out, 0, 1) * 255).astype("uint8")).save(TEX / "earth.png")
    _panel("hull", (0.78, 0.80, 0.83), (0.52, 0.55, 0.58))
    _panel("deck", (0.34, 0.37, 0.42), (0.22, 0.24, 0.27))
    # Earth as a UV-mapped sphere: MuJoCo's own sphere can't take a flat map
    nu, nv, n = 96, 48, 97
    with open(ASSETS / "earth.obj", "w", newline="\n") as f:
        for j in range(nv + 1):
            t = math.pi * j / nv
            for i in range(nu + 1):
                p = 2 * math.pi * i / nu
                f.write(f"v {EARTH_R*math.sin(t)*math.cos(p):.4f} {EARTH_R*math.sin(t)*math.sin(p):.4f} {EARTH_R*math.cos(t):.4f}\n")
        for j in range(nv + 1):
            for i in range(nu + 1):
                f.write(f"vt {i/nu:.5f} {1-j/nv:.5f}\n")
        for j in range(nv):
            for i in range(nu):
                a, b, c_, d = (x + 1 for x in (j*n+i, (j+1)*n+i, (j+1)*n+i+1, j*n+i+1))
                if j < nv - 1:
                    f.write(f"f {a}/{a} {b}/{b} {c_}/{c_}\n")
                if j > 0:
                    f.write(f"f {a}/{a} {c_}/{c_} {d}/{d}\n")


def _panel(name, base, seam):
    im = np.ones((512, 512, 3)) * np.array(base)
    rng = np.random.default_rng(3)
    for y in range(0, 512, 256):
        for x in range(0, 512, 256):
            im[y:y+256, x:x+256] *= rng.uniform(0.95, 1.04)
            for a, b in () if name == "hull" else ((20, 20), (20, 236), (236, 20), (236, 236)):
                im[y+a-4:y+a+4, x+b-4:x+b+4] = seam
    for k in (0, 1, 256, 257):
        im[k] = seam
        im[:, k] = seam
    Image.fromarray((np.clip(im, 0, 1) * 255).astype("uint8")).save(TEX / f"{name}.png")


def box(p, s, m, vis=False, extra=""):
    return f'<geom type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" material="{m}" {VIS if vis else ""} {extra}/>\n'


def cap(a, b, r, m):
    return f'<geom type="capsule" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" size="{r}" material="{m}" {VIS}/>\n'


def assets():
    mats = {
        "white": "0.80 0.82 0.85 1", "dark": "0.09 0.10 0.13 1", "rail": "0.92 0.68 0.1 1",
        "orange": "0.92 0.36 0.07 1", "blue": "0.10 0.30 0.75 1", "bench": "0.42 0.46 0.52 1",
    }
    glow = {"cyan": "0.1 0.8 1 1", "red": "1 0.1 0.08 1", "green": "0.1 1 0.35 1", "amber": "1 0.6 0.1 1", "lamp": "0.92 0.97 1 1"}
    s = '<texture name="stars" type="skybox" builtin="flat" rgb1="0.004 0.006 0.016" rgb2="0.004 0.006 0.016" mark="random" markrgb="0.95 0.97 1" random="0.0015" width="1024" height="1024"/>\n'
    s += '<texture name="earth" type="2d" file="textures/earth.png"/><material name="earth" texture="earth" emission="1.7" specular="0" rgba="0.42 0.42 0.42 1"/><mesh name="earth" file="earth.obj" inertia="shell"/>\n'
    s += '<material name="atmo" rgba="0.3 0.6 1 0.12" emission="0.6" specular="0"/>\n'
    s += '<texture name="hull" type="2d" file="textures/hull.png"/><material name="hull" texture="hull" texrepeat="1.2 1.2" texuniform="true" specular="0.1"/>\n'
    s += '<texture name="deck" type="2d" file="textures/deck.png"/><material name="deck" texture="deck" texrepeat="1.2 1.2" texuniform="true" specular="0.3" reflectance="0.1"/>\n'
    s += '<material name="metal" rgba="0.55 0.58 0.62 1" specular="0.9" shininess="0.8"/><material name="glass" rgba="0.55 0.78 1 0.06" specular="1" shininess="1"/>\n'
    s += "".join(f'<material name="{k}" rgba="{v}" specular="0.3"/>' for k, v in mats.items())
    s += "".join(f'<material name="{k}" rgba="{v}" emission="0.9"/>' for k, v in glow.items())
    return s + "\n"


def room():
    Y, x0, x1, z0, z1 = 1.35, 0.50, 1.75, 0.75, 1.85
    L, R, H = -1.9, 2.15, 2.5
    cx, hx = (x0 + x1) / 2, (x1 - x0) / 2
    s = '<geom name="floor" type="plane" size="2.15 1.4 .1" material="deck"/>\n'
    s += box(((L+x0)/2, Y+.05, H/2), ((x0-L)/2, .05, H/2), "hull") + box(((R+x1)/2, Y+.05, H/2), ((R-x1)/2, .05, H/2), "hull")
    s += box((cx, Y+.05, z0/2), (hx, .05, z0/2), "hull") + box((cx, Y+.05, (z1+H)/2), (hx, .05, (H-z1)/2), "hull")
    s += box((L-.05, 0, H/2), (.05, 1.4, H/2), "hull") + box((R+.05, 0, H/2), (.05, 1.4, H/2), "hull")
    s += box(((L+R)/2, .1, H+.04), ((R-L)/2, 1.3, .04), "hull", True)
    # window frame, glass, glow strips
    for z in (z0, z1):
        s += box((cx, Y-.02, z), (hx+.05, .06, .04), "white", True) + box((cx, Y-.085, z), (hx, .005, .007), "cyan", True)
    for x in (x0, x1):
        s += box((x, Y-.02, (z0+z1)/2), (.04, .063, (z1-z0)/2+.04), "white", True)
    s += box((cx, Y+.05, (z0+z1)/2), (hx, .004, (z1-z0)/2), "glass", False)
    # lockers, handrails, pipes, floor lights
    for i, led in enumerate(("cyan", "green", "amber")):
        z = .5 + i*.46
        s += box((-1.5, Y-.07, z), (.27, .07, .2), "white", True) + box((-1.5, Y-.145, z+.12), (.2, .004, .011), led, True)
        s += box((-1.5, Y-.15, z-.06), (.07, .018, .012), "rail", True)
    for x, z, l in ((-.75, 2.0, .4), (cx, .58, .5)):
        s += cap((x-l, Y-.1, z), (x+l, Y-.1, z), .015, "rail")
        for e in (-l, l):
            s += cap((x+e, Y-.1, z), (x+e, Y, z), .013, "rail")
    s += cap((L, Y-.05, 2.3), (R, Y-.05, 2.3), .028, "metal") + cap((L, Y-.05, 2.38), (R, Y-.05, 2.38), .02, "orange")
    for x in (L+.06, R-.06):
        s += cap((x, -1.2, .12), (x, 1.2, .12), .02, "cyan")
    # wall display
    s += box((-.62, Y-.03, 1.35), (.36, .025, .24), "dark", True)
    for i, (w, m) in enumerate(((.28, "cyan"), (.2, "green"), (.24, "cyan"), (.12, "amber"))):
        s += box((-.62-.3+w, Y-.058, 1.5-i*.09), (w*.95, .003, .012), m, True)
    return s


def rover():
    s = f'<body name="rover" pos="{ROVER[0]} {ROVER[1]} {ROVER[2]}">\n'
    s += box((0, 0, .085), (.15, .10, .04), "white") + box((0, 0, .1205), (.145, .095, .005), "dark", False)
    s += box((0, -.1015, .085), (.13, .002, .012), "orange", True)
    s += '<geom name="status_led" type="box" pos="-0.10 -0.07 0.131" size="0.02 0.012 0.006" material="red" contype="0" conaffinity="0"/>\n'
    # battery slot: end stops and low lips around the seat
    x, y, z = SLOT_LOCAL
    seat = z - .0125
    s += box((x, y, seat - .0007), (.0215, .034, .0012), "cyan", True)
    for d in (-1, 1):
        s += box((x, y + d*.036, seat + .007), (.014, .0035, .007), "rail") + box((x + d*.0215, y, seat + .0015), (.0015, .032, .0015), "rail")
    s += f'<site name="slot_battery" pos="{x} {y} {z}" size="0.004" rgba="0 0 0 0"/>\n'
    # empty sockets for the parts that come later
    for n, px, py, r in (("slot_antenna", -.03, .06, .010), ("slot_sensor", -.075, .02, .022), ("slot_wheel", .12, .065, .018)):
        s += f'<geom type="cylinder" pos="{px} {py} 0.1255" size="{r} 0.0015" material="metal" {VIS}/><site name="{n}" pos="{px} {py} 0.127" size="0.004" rgba="0 0 0 0"/>\n'
    for wx in (-.11, 0, .11):
        for d in (-1, 1):
            s += f'<geom type="cylinder" pos="{wx} {d*.125} 0.045" size="0.045 0.018" euler="90 0 0" material="dark" {VIS}/><geom type="cylinder" pos="{wx} {d*.125} 0.045" size="0.02 0.020" euler="90 0 0" material="metal" {VIS}/>\n'
    # camera mast at the front
    s += cap((.13, -.07, .12), (.13, -.07, .22), .008, "metal") + box((.135, -.07, .235), (.022, .032, .018), "white", True)
    s += f'<geom type="cylinder" pos="0.16 -0.07 0.235" size="0.011 0.005" euler="0 90 0" material="cyan" {VIS}/>\n'
    return s + "</body>\n"


def loose(name, geoms):
    p, q = START["earth"][name]
    return f'<body name="{name}" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint name="{name}_free"/>{geoms}</body>\n'


def build_xml():
    G = 'friction="1.5 0.05 0.001" condim="4" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001"'  # hard parts, so grippers hold rather than squash them
    w = room() + rover()
    w += f'<site name="robot_base" pos="{ROBOT_BASE[0]} {ROBOT_BASE[1]} {ROBOT_BASE[2]}" size="0.004" rgba="0 0 0 0"/>\n'
    w += box((0, 0, BENCH_TOP-.025), (.5, .4, .025), "bench")
    for x in (-.45, .45):
        for y in (-.35, .35):
            w += box((x, y, (BENCH_TOP-.05)/2), (.03, .03, (BENCH_TOP-.05)/2), "metal")
    w += box((0, -.402, BENCH_TOP-.025), (.48, .003, .006), "cyan", True)
    w += f'<body name="tool_tray" pos="0.14 0.27 {BENCH_TOP}">' + box((0, 0, .01), (.25, .10, .01), "dark") + box((0, -.101, .012), (.25, .003, .012), "rail", True) + '<site name="tray" pos="0 0 0.02" size="0.004" rgba="0 0 0 0"/></body>\n'
    w += loose("battery", box((0, 0, 0), (.0175, .03, .0125), "green", False, f'mass="0.12" {G}') + box((0, -.02, 0), (.0178, .006, .0128), "dark", True, 'mass="0"') + box((0, .02, 0), (.0178, .006, .0128), "dark", True, 'mass="0"'))
    w += loose("antenna", f'<geom type="cylinder" size="0.004 0.04" material="metal" mass="0.05" {G}/><geom type="sphere" size="0.008" pos="0 0 0.04" material="red" {VIS} mass="0"/>')
    w += loose("sensor_cube", box((0, 0, 0), (.015, .015, .015), "blue", False, f'mass="0.05" {G}') + f'<geom type="cylinder" pos="0 0 0.016" size="0.009 0.002" material="cyan" {VIS} mass="0"/>')
    w += loose("spare_wheel", f'<geom type="cylinder" size="0.025 0.01" material="dark" mass="0.08" {G}/><geom type="cylinder" size="0.012 0.011" material="metal" {VIS} mass="0"/>')
    w += loose("wrench", box((0, 0, 0), (.011, .075, .007), "metal", False, f'mass="0.1" {G}') + box((0, -.03, 0), (.0125, .045, .0085), "blue", True, 'mass="0"') + box((.015, .088, 0), (.008, .018, .007), "metal", True, 'mass="0"') + box((-.015, .088, 0), (.008, .018, .007), "metal", True, 'mass="0"'))
    w += loose("screwdriver", f'<geom type="capsule" size="0.015 0.04" material="orange" mass="0.06" {G}/><geom type="capsule" size="0.004 0.045" pos="0 0 0.085" material="metal" mass="0.03" {G}/>')
    ex, ey, ez = EARTH_POS
    w += f'<body pos="{ex} {ey} {ez}" euler="{EARTH_TILT} 0 {EARTH_SPIN}"><geom type="mesh" mesh="earth" material="earth" mass="0" {VIS}/></body><geom type="sphere" pos="{ex} {ey} {ez}" size="{EARTH_R*1.025}" material="atmo" {VIS}/>\n'
    for px, dif, sh in ((-.5, ".50 .52 .55", "true"), (1.0, ".35 .36 .40", "false")):
        w += f'<light pos="{px} -0.5 2.4" dir="{-px*.1:.2f} 0.25 -1" diffuse="{dif}" specular=".25 .25 .25" cutoff="88" exponent="1" castshadow="{sh}"/>\n'
    w += '<camera name="overview_cam" pos="0.22 -1.75 1.28" mode="targetbody" target="cam_target" fovy="46"/><body name="cam_target" pos="0.24 0.1 0.92"/>\n'
    w += '<camera name="front_cam" pos="0.14 -1.30 1.05" mode="targetbody" target="rover" fovy="45"/>\n'
    # tracking cameras: the ceiling one sees x and y, the side one sees y and z (objects in front of the arm)
    w += '<camera name="top_cam" pos="0.05 0.08 2.3" xyaxes="1 0 0 0 1 0" fovy="50"/>\n'
    w += '<camera name="side_cam" pos="1.75 0.08 0.85" xyaxes="0 1 0 0 0 1" fovy="48"/>\n'
    rel = " ".join(str(v) for v in SLOT_LOCAL)
    return f'''<mujoco model="rover_bench">
<!-- Generated by src/rover/sim/scene.py. Edit that file, not this one. -->
<compiler angle="degree" meshdir="." texturedir="."/>
<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096" offsamples="8" numslices="64" numstacks="48"/><headlight ambient=".32 .32 .34" diffuse=".28 .28 .28" specular=".1 .1 .1"/><map znear="0.005"/></visual>
<statistic extent="4" center="0 0 1"/>
<asset>
{assets()}</asset>
<worldbody>
{w}</worldbody>
<equality><weld name="eq_battery" body1="rover" body2="battery" relpose="{rel} 1 0 0 0" active="false"/></equality>
</mujoco>
'''


def build():
    textures()
    path = ASSETS / "rover_bench.xml"
    path.write_text(build_xml(), newline="\n")
    return path


if __name__ == "__main__":
    print("wrote", build())
