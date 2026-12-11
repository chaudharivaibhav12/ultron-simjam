"""Run the test locally, no Viam needed.

    python demo.py                                     # panda, scripted, space
    python demo.py --robot ur5e --physics earth
    python demo.py --robots panda,ur5e --physics earth,space --policy scripted   # the grid
    python demo.py --list
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rover import robots, skills  # noqa: E402
from rover.runner import run_episode, run_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--robot", "--robots", dest="robots", default="panda")
ap.add_argument("--physics", default="space", help="earth, moon, space, or a comma list")
ap.add_argument("--policy", default="scripted", choices=skills.POLICIES)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--jolt", action="store_true")
ap.add_argument("--no-memory", action="store_true")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()

if a.list:
    print("robots:  ", ", ".join(robots.available()))
    print("policies:", ", ".join(skills.POLICIES))
    print("physics:  earth, moon, space")
    sys.exit(0)

rs, ps = a.robots.split(","), a.physics.split(",")
common = dict(policy=a.policy, seed=a.seed, jolt=a.jolt, memory=not a.no_memory)
if len(rs) * len(ps) == 1:
    r = run_episode(robot=rs[0], physics=ps[0], **common)
    print(r["summary"])
    print(r["metrics"])
else:
    g = run_grid(rs, ps, **common)
    print(f"{'robot':8} " + " ".join(f"{p:>8}" for p in ps))
    for rb in rs:
        cells = [next(x for x in g["metrics"]["rows"] if x["robot"] == rb and x["physics"] == p) for p in ps]
        print(f"{rb:8} " + " ".join(f"{('PASS' if c['passed'] else 'FAIL') + ' ' + str(c['seated']) + '/4':>8}" for c in cells))
    print("OVERALL", "PASS" if g["passed"] else "FAIL")
sys.exit(0)
