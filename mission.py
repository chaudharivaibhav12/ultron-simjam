"""The long-horizon mission, judged stage by stage. No Viam needed.

    python mission.py                                   # ur5e, scripted, space
    python mission.py --physics earth
    python mission.py --policy mpc --perception vision  # plan with MPC, see only through the cameras
    python mission.py --seeds 5 --randomize             # 5 different starting layouts
    python mission.py --video mission.mp4
    python mission.py --jeopardize                      # knock each part out again after it is fitted: must redo it
    mjpython mission.py --view                          # replay it in MuJoCo's 3D viewer (python on Linux)
    mjpython mission.py --live --jeopardize             # watch it live in the 3D viewer

Stages (space): replace the battery -> put the sensor cube back -> put the antenna back -> keep every part within
reach the whole time (a thruster jolt sends parts drifting; the guard rescues any about to escape).
Each stage prints PASS or FAIL the moment it finishes, judged from the simulator's truth, never from the robot's
own cameras. Exit code 0 only if every stage of every seed passed.
"""
import argparse
import json
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rover import robots, skills  # noqa: E402
from rover.runner import MISSION_PARTS, run_mission  # noqa: E402
from rover.sim.env import LOOSE, SIM  # noqa: E402
from rover.sim.space_physics import JOLT_M_S  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--robot", default="ur5e", choices=robots.available())
ap.add_argument("--policy", default="scripted", choices=skills.POLICIES)
ap.add_argument("--physics", default="space", choices=["earth", "moon", "space"])
ap.add_argument("--perception", default="vision", choices=["truth", "vision"],
                help="vision (default): the robot sees only through the cameras. truth: exact positions, as a ceiling")
ap.add_argument("--parts", help=f"comma list, in order (default: {', '.join(MISSION_PARTS['space'])} in space)")
ap.add_argument("--jolt", type=float, default=JOLT_M_S, help="thruster kick, m/s (space only)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--randomize", action="store_true", help="move and turn every part a little, per seed")
ap.add_argument("--no-rescue", action="store_true")
ap.add_argument("--jeopardize", type=float, nargs="?", const=1.0, default=0.0,
                help="chance (0-1, default 1 if given) that each part is knocked out again right after it is fitted")
ap.add_argument("--video", help="save an mp4 of the whole mission here")
ap.add_argument("--view", action="store_true", help="afterwards, replay the mission in MuJoCo's 3D viewer")
ap.add_argument("--live", action="store_true", help="watch it live in MuJoCo's 3D viewer (on macOS: mjpython mission.py --live)")
ap.add_argument("--speed", type=float, default=1.0, help="replay speed for --view")
ap.add_argument("--json", help="write every stage result here")
a = ap.parse_args()

parts = a.parts.split(",") if a.parts else MISSION_PARTS[a.physics]
if set(parts) - set(LOOSE):
    ap.error(f"parts must be among {LOOSE}")

writer = None
if a.video:
    import imageio
    writer = imageio.get_writer(a.video, fps=25, quality=8)
    ticks = [0]

    def frame():
        ticks[0] += 1
        if ticks[0] % 2 == 0:
            writer.append_data(SIM.render("overview_cam", 1280, 720))
    SIM.on_step = frame

track = []  # (seed, sim time, qpos, which welds are on, mission display) every 20 ms, for --view
if a.view:
    prev = SIM.on_step

    def record():
        if prev:
            prev()
        track.append((cur["seed"], SIM.time, SIM.data.qpos.copy(), SIM.data.eq_active.copy(), dict(SIM.hud)))
    SIM.on_step = record


log = []  # (seed, sim time, line) for the 3D replay's overlay


def show(stage):
    if "event" in stage:
        line = f"[ !! ] t={stage['t']:5.1f}s  {stage['event']}"
    else:
        line = f"[{'PASS' if stage['passed'] else 'FAIL'}] t={stage['t']:5.1f}s  {stage['stage']:36} {stage['reason']}"
    print("  " + line, flush=True)
    log.append((cur["seed"], SIM.time, line))


cur = {"seed": a.seed}


results, all_ok = [], True


def run_all():
    global all_ok
    for seed in range(a.seed, a.seed + a.seeds):
        cur["seed"] = seed
        print(f"\nMISSION  {a.policy} on {a.robot}, {a.physics}, {a.perception}, seed {seed}" + (", randomized" if a.randomize else ""))
        r = run_mission(on_stage=show, robot=a.robot, policy=a.policy, physics=a.physics, perception=a.perception,
                        parts=parts, jolt=a.jolt if a.physics == "space" else 0.0, seed=seed, randomize=a.randomize,
                        rescue=not a.no_rescue, jeopardize=a.jeopardize)
        st = r["metrics"]["stages"]
        k = sum(s["passed"] for s in st)
        ok = r["passed"] and k == len(st)
        all_ok &= ok
        log.append((seed, SIM.time, f"MISSION {'PASS' if ok else 'FAIL'}: {k}/{len(st)} stages"))
        print(f"MISSION {'PASS' if ok else 'FAIL'}: {k}/{len(st)} stages  ({r['metrics']['sim_time_s']} s simulated, {r['metrics']['rescues']} rescues)")
        results.append({"seed": seed, "passed": ok, "stages": st, "metrics": r["metrics"]})


if a.live:
    # Live view: the mission runs in a thread, this (main) thread draws MuJoCo's viewer with the mission log.
    import threading
    import time

    import mujoco
    import mujoco.viewer

    SIM.reset(seed=a.seed, physics=a.physics, robot=a.robot)  # build the model first, so the viewer can open it
    SIM.realtime = True
    th = threading.Thread(target=run_all, daemon=True)
    th.start()
    view = mujoco.MjData(SIM.model)  # the viewer's own copy: each reset makes a new SIM.data, so copy the state in
    with mujoco.viewer.launch_passive(SIM.model, view) as v:
        while v.is_running() and th.is_alive():
            with SIM.lock:
                view.qpos[:], view.eq_active[:], view.time = SIM.data.qpos, SIM.data.eq_active, SIM.data.time
                mujoco.mj_forward(SIM.model, view)
                lines = [ln for _, _, ln in log[-8:]]
                try:
                    v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"{a.physics}  t={SIM.time:.1f}s", f"{SIM.hud.get('state', '')}  {SIM.hud.get('step', '')}"),
                                 (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  "mission", "\n".join(lines) or "running")])
                except Exception:
                    pass
                v.sync()
            time.sleep(1 / 30)
    th.join()
    SIM.realtime = False
else:
    run_all()

if a.seeds > 1:
    print(f"\nOVERALL {sum(x['passed'] for x in results)}/{len(results)} missions passed")
if writer:
    writer.close()
if a.json:
    with open(a.json, "w") as f:
        json.dump(results, f, indent=1, default=str)
if a.view and track:
    import time

    import mujoco
    import mujoco.viewer

    SIM.on_step = None
    m = SIM.model
    d = mujoco.MjData(m)
    print("\n3D replay: drag to orbit, right-drag to pan, scroll to zoom. Close the window to quit; it loops.")
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            t0, w0 = track[0][1], time.monotonic()
            for seed, t, qpos, eq, hud in track:
                if not v.is_running():
                    break
                d.qpos[:], d.eq_active[:] = qpos, eq
                mujoco.mj_forward(m, d)
                lines = [ln for s_, tt, ln in log if s_ == seed and tt <= t + 1e-6]
                try:
                    v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"seed {seed}   t={t:.1f}s", f"{hud.get('state', '')}  {hud.get('step', '')}"),
                                 (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  "mission", "\n".join(lines[-8:]) or "running")])
                except Exception:
                    pass
                v.sync()
                lag = (t - t0) / a.speed - (time.monotonic() - w0)
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:  # too slow to keep up: skip ahead rather than fall behind
                    continue
            time.sleep(2)  # hold the last frame, then play it again
sys.exit(0 if all_ok else 1)
