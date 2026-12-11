"""Run the repair once and print PASS or FAIL.

    python demo.py --physics space --seed 0 --video out.mp4
"""
import argparse
import sys

from sim.env import Sim
from skills.battery import replace_battery


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physics", choices=["earth", "moon", "space"], default="space")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jolt", type=float, default=0.06, help="jolt strength in m/s (space only); 0 for none")
    p.add_argument("--video", help="save an mp4 here")
    p.add_argument("--image", help="save the first frame here")
    a = p.parse_args()
    sim = Sim()
    sim.reset(a.seed, a.physics)
    if a.image:
        from PIL import Image
        Image.fromarray(sim.render()).save(a.image)
    writer, n = None, 0
    if a.video:
        import imageio
        writer = imageio.get_writer(a.video, fps=25, quality=8)

    def frame():
        nonlocal n
        n += 1
        if writer and n % 2 == 0:
            writer.append_data(sim.render())

    jolt = a.jolt if a.physics == "space" and a.jolt > 0 else None
    r = replace_battery(sim, jolt, on_frame=frame)
    if writer:
        for _ in range(40):
            writer.append_data(sim.render())
        writer.close()
    print(f"{'PASS' if r.ok else 'FAIL'}  physics={a.physics} seed={a.seed} reason={r.reason} {r.metrics}")
    sys.exit(0 if r.ok else 1)


if __name__ == "__main__":
    main()
