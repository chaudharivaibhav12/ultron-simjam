"""Get the robot models (MuJoCo Menagerie) and build the scene's generated files.

    PYTHONPATH=src python -m rover.sim.fetch_assets

Only the files each robot needs are downloaded, so this takes seconds and needs no git.
"""
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from rover.paths import ASSETS
from rover.sim.scene import build

COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}/"


def _get(path):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL + path, timeout=30) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def fetch_model(path):
    """path: Menagerie path of a model, e.g. franka_emika_panda/panda.xml. Returns the local file."""
    folder, name = path.split("/")
    dest = ASSETS / folder
    if not (dest / ".complete").exists():
        print(f"downloading {folder} (one time)...", flush=True)
        xml = _get(path)
        files = sorted(set(re.findall(r'file="([\w.-]+)"', xml.decode())))

        def save(f):
            (dest / "assets" / f).write_bytes(_get(f"{folder}/assets/{f}"))

        (dest / "assets").mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(xml)
        (dest / "LICENSE").write_bytes(_get(f"{folder}/LICENSE"))
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(save, files))
        (dest / ".complete").touch()
    return dest / name


def ensure_scene():
    if not all((ASSETS / f).exists() for f in ("earth.obj", "rover_bench.xml", "textures/earth.png", "textures/hull.png", "textures/deck.png")):
        build()


if __name__ == "__main__":
    for p in ("franka_emika_panda/panda.xml", "universal_robots_ur5e/ur5e.xml", "robotiq_2f85/2f85.xml", "ufactory_xarm7/xarm7.xml"):
        fetch_model(p)
    print("wrote", build())
