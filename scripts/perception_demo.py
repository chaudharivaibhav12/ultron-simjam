"""Show perception + memory working, on Earth and in Space, with objects moving.

    python scripts/perception_demo.py --out out/perception     # ~1-2 min

For each world: throw some parts (Earth: they fly and land; Space: a thruster jolt sets
everything drifting), track them with the cameras, and record
  <world>.gif              top + side camera, tracked position (green), truth (red), prediction (yellow)
  <world>_errors.png       tracking error and prediction error over time
  <world>_memory_tN.json   memory snapshots while things move
then run the real repair command through the brain loop and save its memory (task state).
"""
import argparse
import json
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from rover import perception  # noqa: E402
from rover import skills as skill_registry  # noqa: E402
from rover.brain.loop import run_command  # noqa: E402
from rover.memory import Memory  # noqa: E402
from rover.sim.env import SIM  # noqa: E402

THROWS = {  # m/s, Earth: lob two parts across the bench
    "sensor_cube": [1.0, -0.6, 2.0],
    "spare_wheel": [0.1, -1.1, 2.0],
}


def throw(sim, obj, v):
    with sim.lock:
        a = sim.model.joint(f"{obj}_free").dofadr[0]
        sim.data.qvel[a:a + 3] = v


def draw(frame, states, sim, scale=2, rgb=None):
    rgb = frame.rgb if rgb is None else rgb
    scale = rgb.shape[1] / frame.rgb.shape[1] if rgb is not frame.rgb else scale
    img = Image.fromarray(rgb) if rgb is not frame.rgb else Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale))
    d = ImageDraw.Draw(img)
    for name, s in states.items():
        tp = sim.true_pose(name)[0]
        for p, col, r in ((tp, (255, 60, 60), 4), (s.pos, (60, 255, 90), 6)):
            uv = frame.project(p)
            if uv:
                x, y = uv[0] * scale, uv[1] * scale
                d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=2)
        if s.predictions:
            a, b = frame.project(s.pos), frame.project(s.predictions[-1]["pos"])
            if a and b:
                d.line([a[0] * scale, a[1] * scale, b[0] * scale, b[1] * scale], fill=(255, 220, 0), width=2)
                d.rectangle([b[0] * scale - 3, b[1] * scale - 3, b[0] * scale + 3, b[1] * scale + 3], outline=(255, 220, 0), width=2)
        uv = frame.project(s.pos)
        if uv and s.status != "lost":
            d.text((uv[0] * scale + 7, uv[1] * scale - 6), f"{name} {s.mode[:4]}", fill=(255, 255, 255))
    d.text((6, 4), frame.cam, fill=(255, 255, 0))
    return np.array(img)


def run_world(physics, out, seconds):
    SIM.reset(seed=1, physics=physics, robot="panda")
    SIM.step(None, n=100)
    P = perception.get()
    P.cfg["keep_rgb"] = True
    mem = Memory()
    hist, frames, snaps = [], [], []
    P.attach(SIM, on_update=None)
    SIM.on_step = None                      # drive perception by hand here, at 10 Hz
    SIM._perception_attached = None
    obs = perception.perceive(SIM)
    mem.update_world(obs, SIM.time, SIM)
    mem.start_task("Watch the parts" + (" fly and land" if physics == "earth" else " drift after a thruster jolt"),
                   [{"skill": "track", "args": {}}])
    if physics == "earth":
        for o, v in THROWS.items():
            throw(SIM, o, v)
    else:
        SIM.jolt(0.08)
    steps = int(seconds * 10)
    for k in range(steps):
        SIM.step(None, n=50)               # 0.1 s
        obs = perception.perceive(SIM)
        mem.update_world(obs, SIM.time, SIM)
        truth = {o: SIM.true_pose(o)[0].tolist() for o in obs}
        hist.append({"t": SIM.time, "track": {o: s.pos.tolist() for o, s in obs.items()},
                     "pred": {o: s.predictions for o, s in obs.items()}, "truth": truth,
                     "status": {o: s.status for o, s in obs.items()}})
        fs = {f.cam: f for f in P.last_frames}
        # the demo view (window, Earth, mission display) + the two tracking cameras
        ov = P.rig.capture(SIM, ["overview_cam"], with_seg=False, with_rgb=False)[0]
        row = [draw(ov, obs, SIM, rgb=SIM.render("overview_cam", 640, 480))]
        row += [draw(fs[c], obs, SIM) for c in ("top_cam", "side_cam") if c in fs]
        frames.append(np.concatenate(row, axis=1))
        if k in (2, steps // 3, steps - 1):
            path = os.path.join(out, f"{physics}_memory_t{SIM.time:.1f}.json")
            mem.save(path)
            snaps.append(path)
    mem.mark(mem.next_step(), "done")
    imageio.mimsave(os.path.join(out, f"{physics}.gif"), frames, duration=0.1, loop=0)
    stats = errors(hist, physics, out)
    return stats, snaps


def errors(hist, physics, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = np.array([h["t"] for h in hist])
    objs = list(hist[0]["track"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    stats = {}
    for o in objs:
        e = np.array([np.linalg.norm(np.subtract(h["track"][o], h["truth"][o])) if o in h["track"] else np.nan for h in hist]) * 1000
        ax[0].plot(ts, e, label=o)
        pe = []   # prediction made at t for t+1.0 s vs where it really was then
        for i, h in enumerate(hist):
            if o not in h["pred"] or not h["pred"][o]:
                continue
            p = h["pred"][o][-1]
            j = np.argmin(np.abs(ts - p["at_t"]))
            if abs(ts[j] - p["at_t"]) < 0.06:
                pe.append((h["t"], 1000 * np.linalg.norm(np.subtract(p["pos"], hist[j]["truth"][o]))))
        if pe:
            pe = np.array(pe)
            ax[1].plot(pe[:, 0], pe[:, 1], label=o)
        stats[o] = {"track_err_mm_median": round(float(np.nanmedian(e)), 1), "track_err_mm_p90": round(float(np.nanpercentile(e, 90)), 1),
                    "pred_1s_err_mm_median": round(float(np.median(pe[:, 1])), 1) if len(pe) else None}
    ax[0].set(title=f"{physics}: tracked vs true position", xlabel="sim time (s)", ylabel="error (mm)")
    ax[1].set(title=f"{physics}: where we said it would be 1 s later vs where it was", xlabel="time the prediction was made (s)", ylabel="error (mm)")
    for a in ax:
        a.legend(fontsize=7)
        a.set_yscale("log")
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{physics}_errors.png"), dpi=110)
    return stats


def run_task(physics, out):
    """The real repair command through the brain loop; memory is filled by perception."""
    SIM.reset(seed=1, physics=physics, robot="panda")
    SIM.step(None, n=200)
    SIM.on_step, SIM._perception_attached = None, None
    mem = Memory()
    res = run_command("Replace the rover's battery and fit the sensor", SIM, skill_registry.get("scripted"), mem,
                      ["battery", "sensor_cube"], jolt=0.06 if physics == "space" else 0.0)
    SIM.on_step, SIM._perception_attached = None, None
    mem.save(os.path.join(out, f"{physics}_task_memory.json"))
    return {"seated": res["seated"], "task": {k: mem.task[k] for k in ("status", "completed", "next")}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/perception")
    ap.add_argument("--physics", default="earth,space")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--no-task", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for ph in a.physics.split(","):
        stats, snaps = run_world(ph, a.out, a.seconds)
        summary[ph] = {"tracking": stats, "snapshots": snaps}
        if not a.no_task:
            summary[ph]["task"] = run_task(ph, a.out)
        print(ph, json.dumps(summary[ph], indent=1))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
