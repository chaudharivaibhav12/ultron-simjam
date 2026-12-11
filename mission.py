"""The long-horizon mission, judged stage by stage. No Viam needed.

    python mission.py                                   # ur5e, scripted, space
    python mission.py --physics earth
    python mission.py --policy mpc --perception vision  # plan with MPC, see only through the cameras
    python mission.py --seeds 5 --randomize             # 5 different starting layouts
    python mission.py --video mission.mp4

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
ap.add_argument("--perception", default="truth", choices=["truth", "vision"])
ap.add_argument("--parts", help=f"comma list, in order (default: {', '.join(MISSION_PARTS['space'])} in space)")
ap.add_argument("--jolt", type=float, default=JOLT_M_S, help="thruster kick, m/s (space only)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--randomize", action="store_true", help="move and turn every part a little, per seed")
ap.add_argument("--no-rescue", action="store_true")
ap.add_argument("--video", help="save an mp4 of the whole mission here")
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


def show(stage):
    print(f"  [{'PASS' if stage['passed'] else 'FAIL'}] t={stage['t']:5.1f}s  {stage['stage']:30} {stage['reason']}", flush=True)


results, all_ok = [], True
for seed in range(a.seed, a.seed + a.seeds):
    print(f"\nMISSION  {a.policy} on {a.robot}, {a.physics}, {a.perception}, seed {seed}" + (", randomized" if a.randomize else ""))
    r = run_mission(on_stage=show, robot=a.robot, policy=a.policy, physics=a.physics, perception=a.perception,
                    parts=parts, jolt=a.jolt if a.physics == "space" else 0.0, seed=seed, randomize=a.randomize,
                    rescue=not a.no_rescue)
    st = r["metrics"]["stages"]
    k = sum(s["passed"] for s in st)
    ok = r["passed"] and k == len(st)
    all_ok &= ok
    print(f"MISSION {'PASS' if ok else 'FAIL'}: {k}/{len(st)} stages  ({r['metrics']['sim_time_s']} s simulated, {r['metrics']['rescues']} rescues)")
    results.append({"seed": seed, "passed": ok, "stages": st, "metrics": r["metrics"]})

if a.seeds > 1:
    print(f"\nOVERALL {sum(x['passed'] for x in results)}/{len(results)} missions passed")
if writer:
    writer.close()
if a.json:
    with open(a.json, "w") as f:
        json.dump(results, f, indent=1, default=str)
sys.exit(0 if all_ok else 1)
