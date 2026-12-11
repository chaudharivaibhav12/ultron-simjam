"""Get the Franka Panda model (Apache-2.0, MuJoCo Menagerie) and build the scene files.

    python -m sim.fetch_assets
"""
import tarfile
import urllib.request

from .scene import ASSETS, build

COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
URL = f"https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/{COMMIT}"


def fetch_panda():
    dest = ASSETS / "franka_emika_panda"
    if (dest / ".complete").exists():
        return
    print("downloading the Panda model (one time)...", flush=True)
    with urllib.request.urlopen(URL, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            parts = m.name.split("/", 2)
            if len(parts) == 3 and parts[1] == "franka_emika_panda" and m.isfile() and ".." not in parts[2]:
                out = dest / parts[2]
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(m).read())
            elif dest.exists():
                break  # past the Panda's folder; skip the rest of the download
    (dest / ".complete").touch()


def ensure():
    fetch_panda()
    if not (ASSETS / "earth.obj").exists() or not (ASSETS / "rover_bench.xml").exists():
        build()


if __name__ == "__main__":
    fetch_panda()
    print("wrote", build())
