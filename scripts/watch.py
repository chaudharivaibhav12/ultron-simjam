"""Watch the repair live in MuJoCo's viewer, with what perception believes drawn in the scene.

    mjpython scripts/watch.py --physics earth,space        # macOS needs mjpython for the viewer
    python  scripts/watch.py --physics space               # Linux

Green ball = tracked position (cameras), yellow ball = predicted position in 1 s.
Memory is shown as text in the viewer, printed every few seconds, written live to
out/watch/live_memory.json and saved at the end to out/watch/<world>_memory.json.
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from rover import perception  # noqa: E402
from rover import runner  # noqa: E402
from rover.memory import Memory  # noqa: E402
from rover.sim.env import SIM  # noqa: E402

GREEN, YELLOW = np.array([0.2, 1, 0.3, 0.6]), np.array([1, 0.85, 0, 0.6])


def markers(viewer):
    obs = perception.get().states(SIM) if perception.get().tracker else {}
    scn = viewer.user_scn
    scn.ngeom = 0
    for s in obs.values():
        pts = [(s.pos, GREEN, 0.02)] + ([(np.array(s.predictions[-1]["pos"]), YELLOW, 0.012)] if s.predictions else [])
        for p, rgba, r in pts:
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], p, np.eye(3).flatten(), rgba)
            scn.ngeom += 1


def overlay(viewer, mem, physics):
    """Memory as text in the viewer: task progress top-left, objects bottom-left."""
    if mem is None:
        return
    t = mem.task
    cur = next((s for s in t["plan"] if s["status"] == "running"), None)
    left = "WORLD\nSTEP NOW\nDONE\nNEXT"
    right = f"{physics}  t={mem.world['t']:.1f}s  task {t['status']}\n" + \
        (f"{cur['skill']} {cur['args'].get('obj', '')}" if cur else "-") + f"   ({getattr(SIM, 'hud', {}).get('step', '')})\n" + \
        (", ".join(t["completed"]) or "-") + "\n" + (", ".join(t["next"]) or "-")
    names, rows = [], []
    for n, o in mem.world["objects"].items():
        pr = o["predicted"][-1]["pos"] if o["predicted"] else o["pos"]
        names.append(n)
        rows.append(f"{o['status']:8} {o['motion']:10} pos {o['pos'][0]:+.2f} {o['pos'][1]:+.2f} {o['pos'][2]:+.2f}  "
                    f"v {o['speed']*100:4.1f} cm/s  in 1s {pr[0]:+.2f} {pr[1]:+.2f} {pr[2]:+.2f}" + (f"  IN {o['in_slot']}" if o["in_slot"] else ""))
    ev = mem.events[-4:]
    names += ["", "events"] + [""] * (len(ev) - 1)
    rows += ["", *[f"t={e['t']} {e['event']} {e.get('obj', e.get('skill', ''))}" for e in ev]]
    try:
        viewer.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right),
            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "\n".join(names), "\n".join(rows)),
        ])
    except Exception:
        pass


def run(physics, robot, parts, jolt, out, headless):
    """Runs runner.run_episode (exactly what demo.py runs) and shows its Sim in the viewer."""
    SIM.on_step, SIM._perception_attached = None, None
    SIM.realtime = not headless
    box = {}

    def make_memory(enabled=True):
        box["mem"] = Memory(enabled)
        return box["mem"]
    runner.Memory = make_memory
    old_data = SIM.data
    result = {}
    th = threading.Thread(target=lambda: result.update(runner.run_episode(physics=physics, robot=robot, parts=parts, jolt=jolt, seed=1)), daemon=True)
    th.start()
    while SIM.data is old_data and th.is_alive():   # wait for the episode's reset
        time.sleep(0.01)
    last = 0.0

    def report():
        nonlocal last
        mem = box.get("mem")
        if mem is None or time.monotonic() - last < 3:
            return
        last = time.monotonic()
        os.makedirs(out, exist_ok=True)
        mem.save(os.path.join(out, "live_memory.json"))   # open this file to see memory change
        print(f"\n[{physics} t={SIM.time:.1f}s] {SIM.hud.get('step', '')} | task: {mem.task['status']} done={mem.task['completed']} next={mem.task['next']}")
        for n, o in mem.world["objects"].items():
            tp = SIM.true_pose(n)[0]
            pr = o["predicted"][-1]["pos"] if o["predicted"] else None
            print(f"  {n:12} tracked {o['pos']} (err {1000*np.linalg.norm(np.subtract(o['pos'], tp)):.0f} mm) {o['status']:8} {o['motion']:9} in 1s -> {pr}")

    if headless:
        while th.is_alive():
            th.join(1)
            report()
    else:
        with mujoco.viewer.launch_passive(SIM.model, SIM.data) as v:
            while v.is_running() and th.is_alive():
                with SIM.lock:
                    markers(v)
                    overlay(v, box.get("mem"), physics)
                    v.sync()
                report()
                time.sleep(1 / 30)
            end = time.monotonic() + 6
            while v.is_running() and time.monotonic() < end:
                with SIM.lock:
                    v.sync()
                time.sleep(1 / 30)
    th.join()
    SIM.realtime = False
    print(f"\n{result.get('summary')}")
    if box.get("mem"):
        os.makedirs(out, exist_ok=True)
        box["mem"].save(os.path.join(out, f"{physics}_memory.json"))
        print(f"memory -> {os.path.join(out, physics + '_memory.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", default="earth,space")
    ap.add_argument("--robot", default="panda")
    ap.add_argument("--parts", default="battery")
    ap.add_argument("--jolt", type=float, default=0.015, help="same default as demo.py")
    ap.add_argument("--out", default="out/watch")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    a = ap.parse_args()
    if a.headless and sys.platform == "linux":
        os.environ.setdefault("MUJOCO_GL", "egl")
    for ph in a.physics.split(","):
        run(ph, a.robot, a.parts.split(","), a.jolt if ph == "space" else 0.0, a.out, a.headless)
