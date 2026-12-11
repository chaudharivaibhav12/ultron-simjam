"""Render auto-labelled training images for a YOLO detector of the loose parts.

    python scripts/make_yolo_data.py --out data/yolo --n 200     # n scenes x 3 cameras

The simulator's instance masks are used ONLY here, to draw the boxes of the training labels.
At run time the robot sees the parts through YOLO on the RGB image (perception detector: yolo).
"""
import argparse
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from rover.perception import CONFIG  # noqa: E402
from rover.perception.cameras import CameraRig  # noqa: E402
from rover.sim.env import LOOSE, SIM  # noqa: E402

CLASSES = list(LOOSE)


def random_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def scatter(rng, physics):
    for o in CLASSES:
        if rng.random() < 0.3:
            continue   # leave some where they start
        x, y = rng.uniform(-0.15, 0.45), rng.uniform(-0.3, 0.35)
        z = rng.uniform(0.45, 0.6) if physics == "earth" else rng.uniform(0.45, 0.95)
        SIM.set_obj_pose(o, [x, y, z], random_quat(rng))
    with SIM.lock:   # random arm pose so it occludes things sometimes
        q = SIM.data.qpos[SIM._arm_qadr] + rng.normal(0, 0.35, len(SIM._arm_qadr))
        SIM.data.ctrl[SIM._arm_act] = q
    SIM.step(None, n=int(rng.integers(50, 400)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rig = CameraRig({**CONFIG, "depth_noise_m": 0, "width": a.width, "height": a.height})
    for split in ("train", "val"):
        os.makedirs(f"{a.out}/images/{split}", exist_ok=True)
        os.makedirs(f"{a.out}/labels/{split}", exist_ok=True)
    k = 0
    for i in range(a.n):
        physics = "earth" if i % 2 == 0 else "space"
        SIM.reset(seed=int(rng.integers(1e6)), physics=physics, robot="panda")
        if rng.random() < 0.85:
            scatter(rng, physics)
        if physics == "space" and rng.random() < 0.5:
            SIM.jolt(float(rng.uniform(0.02, 0.1)))
            SIM.step(None, n=int(rng.integers(100, 600)))
        frames = rig.capture(SIM, with_seg=True, with_rgb=True)
        ids = {SIM.model.body(o).id: c for c, o in enumerate(CLASSES)}
        for f in frames:
            split = "val" if i % 10 == 9 else "train"
            h, w = f.seg.shape
            lines = []
            for bid, c in ids.items():
                v, u = np.nonzero(f.seg == bid)
                if len(u) < 8:
                    continue
                x0, x1, y0, y1 = u.min(), u.max() + 1, v.min(), v.max() + 1
                lines.append(f"{c} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
            name = f"{i:04d}_{f.cam}"
            Image.fromarray(f.rgb).save(f"{a.out}/images/{split}/{name}.jpg", quality=92)
            open(f"{a.out}/labels/{split}/{name}.txt", "w").write("\n".join(lines))
            k += 1
        if i % 20 == 0:
            print(i, "scenes", k, "images", flush=True)
    names = "\n".join(f"  {c}: {n}" for c, n in enumerate(CLASSES))
    open(f"{a.out}/parts.yaml", "w").write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print("wrote", k, "images to", a.out)


if __name__ == "__main__":
    main()
