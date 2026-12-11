"""Get the Franka Panda model (Apache-2.0, MuJoCo Menagerie) and build the scene files.

    python -m sim.fetch_assets
"""
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .scene import ASSETS, build

COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}/franka_emika_panda/"


def _get(name):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL + name, timeout=30) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def fetch_panda():
    dest = ASSETS / "franka_emika_panda"
    if (dest / ".complete").exists():
        return
    print("downloading the Panda model (one time)...", flush=True)
    xml = _get("panda.xml")
    files = sorted(set(re.findall(r'file="([\w.-]+)"', xml.decode())))

    def save(name):
        (dest / "assets" / name).write_bytes(_get("assets/" + name))

    (dest / "assets").mkdir(parents=True, exist_ok=True)
    (dest / "panda.xml").write_bytes(xml)
    (dest / "LICENSE").write_bytes(_get("LICENSE"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, files))
    (dest / ".complete").touch()


def ensure():
    fetch_panda()
    if not (ASSETS / "earth.obj").exists() or not (ASSETS / "rover_bench.xml").exists():
        build()


if __name__ == "__main__":
    fetch_panda()
    print("wrote", build())
