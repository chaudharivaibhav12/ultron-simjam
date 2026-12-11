# Gravity Swap

A robot arm repairs a mini-rover in a space-station workshop, with Earth in the window. Gravity can be
set to Earth, Moon or space, and in space loose parts float. The test: a thruster jolt kicks the station,
parts start drifting away, and the arm must still seat the rover's new battery **without losing any
part**. A passing run seats the battery and loses nothing. Turn the rescue logic off and the same run
fails, because the antenna drifts out of reach.

- Simulator: MuJoCo, our own scene, running inside this module (not `viam-labs:mujoco-sim`). It runs
  in a Viam cloud simulation or on any Linux (amd64) or Apple Silicon machine running viam-server.
- Module: [`hackathons:gravity-swap`](https://app.viam.com/module/hackathons/gravity-swap), version 0.0.7
- Arms: UFactory xArm7 (best in space), Franka Panda (best on Earth), UR5e with a Robotiq 2F-85 gripper
- Policies: MPC (sampling-based model predictive control, the default in our configs), scripted closed-loop control, open-loop baseline
- Team: Vaibhav, Julia, Vedant
- Video: see [Results](#results)

## Run it on Viam (about 5 minutes)

> **USE `ROVER_PERCEPTION=truth` (ALREADY SET IN BOTH CONFIGS BELOW). WITH `vision` THE SIMULATION RUNS AT
> ABOUT A QUARTER OF REAL SPEED IN A VIAM CLOUD SIMULATION, AND THE `scene-cam` STREAM LOOKS LIKE SLOW MOTION.**

You need a Viam account and nothing else.

1. In the [Viam app](https://app.viam.com), create a machine.
2. Open **CONFIGURE**, switch to the **JSON** view, and replace everything with **one** of these configs. Save.

   | Config | World | Policy | Arm | Seed |
   | --- | --- | --- | --- | --- |
   | [`machine-configs/space-mpc.json`](machine-configs/space-mpc.json) (**recommended**) | space | MPC | xArm7 | 1 |
   | [`machine-configs/earth-mpc.json`](machine-configs/earth-mpc.json) | Earth | MPC | Franka Panda | 1 |
   | [`machine-configs/space-mpc-vision.json`](machine-configs/space-mpc-vision.json) (cameras only, **SLOW**) | space | MPC | xArm7 | 1 |
   | [`machine-configs/earth-mpc-vision.json`](machine-configs/earth-mpc-vision.json) (cameras only, **SLOW**) | Earth | MPC | Franka Panda | 1 |

   The `-vision` configs see the parts only through the cameras, as a real robot would. They are honest but
   **SLOW (ABOUT A QUARTER OF REAL SPEED) AND FAIL MORE OFTEN**, mostly when seating the battery precisely.

3. Start the machine: click **Start simulation** in the app to run it in Viam's cloud, or install
   viam-server on a Linux amd64 or Apple Silicon computer as the app shows.
4. Open **LOGS** and wait for `Modules successfully added`. The first start downloads the module
   (one bundled file with MuJoCo and the robot models), which takes a minute or two.
5. Open **CONTROL** and open `scene-cam`. You should see the workshop, the arm and the rover.
6. In `simjam-test`'s DoCommand box, send `{"command": "run"}` or `{"command": "mission"}`.

Each config uses the arm and seed that did best in our tests for that world.

> **CHANGING THE ROBOT OR THE SEED IS SUPPORTED, BUT EXPECT LOWER PASS RATES.** In space with MPC, the xArm7
> passed our hardest mission (`sabotage`, 8/8 stages); the Panda and UR5e failed some stages, mostly an antenna
> drifting out of reach. On Earth every arm seats the battery. The full table is in
> [`docs/RESULTS.md`](docs/RESULTS.md).

The space config, in full (the Earth one differs only in `robot` and `physics`):

```json
{
  "modules": [
    { "type": "registry", "name": "hackathons_gravity-swap", "module_id": "hackathons:gravity-swap", "version": "0.0.7",
      "env": { "ROVER_PERCEPTION": "truth" } }
  ],
  "components": [
    { "name": "scene-cam", "api": "rdk:component:camera", "model": "hackathons:gravity-swap:scene-cam",
      "attributes": { "camera": "overview_cam", "width": 1280, "height": 720 } },
    { "name": "top-cam", "api": "rdk:component:camera", "model": "hackathons:gravity-swap:scene-cam",
      "attributes": { "camera": "top_cam", "width": 640, "height": 480 } },
    { "name": "side-cam", "api": "rdk:component:camera", "model": "hackathons:gravity-swap:scene-cam",
      "attributes": { "camera": "side_cam", "width": 640, "height": 480 } }
  ],
  "services": [
    { "name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:gravity-swap:simjam-test",
      "attributes": { "robot": "xarm7", "policy": "mpc", "physics": "space", "perception": "truth", "jolt": 0.015, "seed": 1 } }
  ]
}
```

### Truth or cameras: what the two settings mean

| Setting | `truth` (**RECOMMENDED**) | `vision` |
| --- | --- | --- |
| `ROVER_PERCEPTION` (module `env`) | the rescue guard and memory read exact part positions | they track parts from the module's own RGB-D cameras (detection, depth, Kalman tracker), as a real robot would |
| `"perception"` (service attribute or command) | the arm reads exact part positions while grasping | the arm steers from the camera estimates only (experimental) |
| Speed in a Viam cloud simulation | about real time | **about a quarter of real time** |

PASS/FAIL is always judged from the simulator's exact positions, whatever these say. The arm always knows its
own joint positions, as a real arm does from its encoders. The three cameras are views of the simulator:
`scene-cam` is the demo view, while `top-cam` and `side-cam` are the ones the camera tracker uses.
[`machine-configs/gravity-swap.json`](machine-configs/gravity-swap.json) is the camera version (`vision`,
scripted policy, Panda) if you want to see it.

## Run the task

Send these to the `simjam-test` service (in CONTROL or CONFIGURE, the service's DoCommand box):

| Command | What it does | Returns |
| --- | --- | --- |
| `{"command": "reset"}` | Puts the scene back to its start | `{"reset": true}` |
| `{"command": "run"}` | Resets, then runs the repair once (about 30 s, at real speed, so you can watch `scene-cam`) | `{"passed": true or false, "summary": "...", "metrics": {...}}` |
| `{"command": "status"}` | Nothing new | The last `run` result |

A real result from our machine:

```json
{"passed": true,
 "summary": "PASS scripted panda space: 1/1 parts seated, 0 lost",
 "metrics": {"seated": 1, "total": 1, "lost": [], "rescues": 1, "retries": 0, "battery_error_mm": 0,
             "sim_time_s": 30.4, "run_time_s": 31.56,
             "events": [{"t": 5,    "obj": "antenna", "event": "entered middle sphere"},
                        {"t": 8.1,  "obj": "battery", "event": "repair interrupted"},
                        {"t": 8.1,  "obj": "antenna", "event": "rescue started"},
                        {"t": 11,   "obj": "antenna", "event": "entered outer sphere"},
                        {"t": 17.9, "obj": "antenna", "event": "rescued"}]}}
```

### What `run` does and how it decides

1. Resets the scene (seeded, so the same settings give the same run) and sets gravity.
2. The arm reaches for the new battery. In space, just as the gripper gets there, the thruster jolt
   fires and sends the battery and one other loose part drifting outwards.
3. The arm catches the battery and seats it in the rover. Meanwhile the **guard**
   ([`src/rover/guard.py`](src/rover/guard.py)) watches three spheres around the work area:
   - **inner**: the work area, where parts are safe;
   - **middle**: a part here might drift away, so it is remembered and watched;
   - **outer**: a part here is about to be lost, so the arm stops the repair, grabs the part, puts it
     back in the inner sphere with a slow, gentle release, and then goes back to the repair.
4. In space, the run lasts at least 30 s of simulated time, so a drifting part has time to escape.

**PASS** means every requested part is seated in its slot and no part was lost. **FAIL** means either
one isn't true, and `summary` says why (for example `lost the antenna`, or `not seated`).

With `"policy": "mpc"` (our configs) the arm catches the battery with model predictive control: every 40 ms it
simulates 48 candidate motions 0.4 s ahead and runs the first step of the best. The other parts, and
`"policy": "scripted"`, use closed-loop feedback control with damped-least-squares inverse kinematics at 50 Hz.
Nothing is a learned policy.

### Change the run

Any setting can go in the `run` command, for that run only, or in the service's attributes, for every run:

| Add to `run` | Effect |
| --- | --- |
| `"rescue": false` | The guard lets parts go. With the default settings this **fails**: the antenna is lost. |
| `"physics": "earth"` or `"moon"` | Normal or Moon gravity, no jolt |
| `"robot": "ur5e"` | UR5e with a Robotiq gripper instead of the Panda |
| `"seed": 2` | A different start, the same for everyone who uses that seed |
| `"jolt": 0.05` | A stronger kick, in m/s (0 to 2; 0 means none) |
| `"realtime": false` | Runs as fast as the computer can instead of at watchable speed |
| `"grid": true` | Runs every robot (Panda, UR5e) in Earth and space, one row each; add `"realtime": false` |
| `"policy": "openloop"` | A hardcoded baseline that doesn't react to drift, to compare with |
| `"randomize": true` | Moves and turns every part a little at the start, differently for each seed |
| `"robot": "xarm7"` | UFactory xArm7 (experimental: reliable on Earth, not yet in space) |
| `"perception": "vision"` | The arm steers from the cameras only (experimental) |

### The long mission

`{"command": "mission"}` runs a longer task with PASS/FAIL per stage: replace the battery, then put the
loose parts back (sensor cube and antenna in space; sensor cube and spare wheel on Earth and the Moon),
keeping every part within reach throughout. It passes only if every stage passes. The same settings
work here, for example `{"command": "mission", "physics": "earth"}`.
A mission takes about 70 s at real speed. If the DoCommand box gives up waiting before it finishes,
the mission keeps running: send `{"command": "status"}` afterwards to get its result.

On our machine, with `ROVER_PERCEPTION=truth`: `MISSION PASS: 5/5 stages`, with 2 rescues (the
antenna, then the spare wheel), in 67.5 s.

How reliable it is:

| Setting | Cameras (`vision`) | Exact positions (`truth`) |
| --- | --- | --- |
| Panda, space, rescue on | 4/4 pass (seeds 1–3 locally, seed 1 on our Viam machine) | 30/30 seeds pass |
| Panda, space, rescue off | Fails, the antenna is lost (locally and on our Viam machine) | 0/30 pass |
| UR5e, space, rescue on / off | Not measured | 30/30 / 0/30 |
| Earth and Moon | Not measured | 3/3 pass |

### More missions, policies and a UI

`mission` also takes a `scenario`. Each is a long-horizon task with PASS/FAIL per stage:

| `"scenario"` | What happens |
| --- | --- |
| `repair` (default) | Replace the battery, then put the sensor cube and antenna back. One thruster jolt. |
| `overhaul` | All four parts, wheel first and battery last, with a thruster jolt before every part. |
| `sabotage` | The layout is randomized, and every fitted part is knocked out of its slot again. The robot's memory has to notice and redo it. |
| `debris` | Every part starts drifting at once. Dock them all before any escapes. |

For example: `{"command": "mission", "scenario": "sabotage", "robot": "xarm7", "policy": "mpc"}`.
`"jeopardize": 0.5` knocks parts out with that chance in any scenario.

`"policy": "mpc"` swaps the closed-loop controller for sampling-based model predictive control (MPPI). Every 40 ms it
simulates 48 candidate arm motions 0.4 s ahead, using MuJoCo's physics as its world model, and runs the first step of
the weighted best. Nothing is trained.

For building a UI, `{"command": "options"}` returns every valid choice (robots, policies, worlds, scenarios,
defaults), and `status` reports the stages finished so far while a mission runs. See
[`docs/UI_COMMANDS.md`](docs/UI_COMMANDS.md).

Our full sweep (MPC, seed 1, space, guard on cameras) is in [`docs/RESULTS.md`](docs/RESULTS.md):
`sabotage` passes 8/8 on the xArm7 and `debris` passes 6/6 on the UR5e. The other combinations fail some stages,
mostly an antenna drifting out of reach.

## Results

Every run is logged in [docs/RESULTS.md](docs/RESULTS.md). PASS means every stage passed, judged from simulator
truth. Policy MPC, space, seed 1, rescue guard on cameras, unless noted.

| Scenario | panda | ur5e | xarm7 |
| --- | --- | --- | --- |
| repair (battery swap) | 2/5 | 2/5 | 3/5 (**PASS 5/5** with `--randomize`) |
| overhaul (4 parts, jolt after each) | 3/6 | 5/6 | 3/6 |
| sabotage (fitted parts knocked out, redo) | 3/6 | 3/6 | **PASS 8/8** |
| debris (all parts adrift) | 2/6 | **PASS 6/6** | 1/6 |

On Earth with the scripted policy, Panda and UR5e passed the repair on 3 of 3 seeds.

**Passing runs to watch**

| Run | Video | Reproduce |
| --- | --- | --- |
| xArm7, sabotage, PASS 8/8 | VIDEO_LINK | `ROVER_PERCEPTION=vision python mission.py --scenario sabotage --robot xarm7 --policy mpc --perception truth --seed 1 --video sabotage-xarm7.mp4` |
| UR5e, debris, PASS 6/6 | VIDEO_LINK | `ROVER_PERCEPTION=vision python mission.py --scenario debris --robot ur5e --policy mpc --perception truth --seed 1 --video debris-ur5e.mp4` |
| xArm7, repair (randomized), PASS 5/5 | VIDEO_LINK | `ROVER_PERCEPTION=vision python mission.py --scenario repair --robot xarm7 --policy mpc --perception truth --seed 1 --randomize --video repair-xarm7.mp4` |

## Run it on your own computer (no Viam needed)

On Linux or macOS with Python 3.10 or later (on Windows, use WSL):

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src ROVER_PERCEPTION=vision   # or truth: about 20x faster, no cameras
python demo.py --list                                   # robots, policies and physics on offer
python demo.py --robot panda --physics space            # the Viam run: PASS
python demo.py --robot panda --physics space --no-rescue  # rescue off: FAIL, the antenna is lost
python demo.py --robots panda,ur5e --physics earth,moon,space   # one PASS/FAIL row per robot and world
python demo.py --seeds 5 --video run.mp4                # several seeds, saved as a video
```

- The first run downloads the robot models from MuJoCo Menagerie (about 1 minute).
- On a Linux computer with no screen (a server or WSL), set `export MUJOCO_GL=egl` first.
- `demo.py` prints one `PASS` or `FAIL` line per run, with the same summary the Viam service returns.

The long missions:

```sh
python mission.py --list                                       # the four scenarios
python mission.py --scenario sabotage --robot xarm7 --policy mpc --perception truth
python mission.py --scenario repair --robots panda,ur5e,xarm7 --seeds 3   # pass-rate table per arm
python mission.py --scenario debris --robot ur5e --video debris.mp4
mjpython mission.py --robot xarm7 --perception truth --view    # replay in MuJoCo's 3D viewer (macOS: mjpython)
python reset.py --robot xarm7 --seed 4 --randomize             # print the starting layout for a seed
sh scripts/run_all.sh                                          # every scenario x arm, one video and log each
```

`--perception vision` (mission.py's default) makes the arm steer from the cameras only. It's slower and less
precise; `--perception truth` reads exact positions.

## What can go wrong

| You see | Why, and what to do |
| --- | --- |
| `scene-cam` is black in CONTROL | The module is still starting or has restarted. Check LOGS for `Modules successfully added`, then reopen the camera. |
| `unknown resource type ... hackathons:gravity-swap:scene-cam not registered` in LOGS | The module didn't start. Version 0.0.4 crashes on start (`config.yaml` missing from the bundle): use 0.0.5 or later (0.0.6 adds `mission`; 0.0.7 adds scenarios and `options`). |
| `run` seems to hang | A run takes about 30 s at real speed, and only one runs at a time, so a second `run` waits for the first. Add `"realtime": false` to go faster. |
| `run` returns FAIL with `lost the antenna` | Expected with `"rescue": false`. With rescue on, try `"seed": 1` to get our reference run. |
| A run takes longer than 30 s | The camera tracker needs a fast CPU: our Viam cloud machine keeps up, but a laptop took about 47 s per run. Set `ROVER_PERCEPTION` to `truth` in the module's `env` for full speed without cameras. |
| A cloud simulation stopped by itself | Idle cloud simulations shut down after a while. Start it again from the machine's page. |

## How it's built

| Where | What |
| --- | --- |
| [`src/models/simjam_test.py`](src/models/simjam_test.py) | The `simjam-test` service: `reset`, `run`, `status` |
| [`src/models/scene_cam.py`](src/models/scene_cam.py) | Camera components that render the simulator's cameras |
| [`src/rover/runner.py`](src/rover/runner.py) | One run: reset, jolt, repair, decide PASS or FAIL |
| [`src/rover/guard.py`](src/rover/guard.py) | The three-sphere rescue logic |
| [`src/rover/sim/`](src/rover/sim/) | The MuJoCo scene, gravity, drift and jolt |
| [`src/rover/robots/`](src/rover/robots/) | One YAML file per arm; adding an arm needs no code |
| [`src/rover/perception/`](src/rover/perception/), [`src/rover/memory/`](src/rover/memory/) | Multi-camera RGB-D tracking with a Kalman filter, and the memory of where each part is |
| [`src/rover/brain/loop.py`](src/rover/brain/loop.py) | Plan, run a skill, check, retry, and redo a finished step whose part was knocked out |
| [`src/rover/skills/`](src/rover/skills/) | Policies: `scripted` (catch.py), `mpc`, `openloop`, `fake` |
| [`demo.py`](demo.py) | Runs it locally, prints PASS or FAIL, saves video |
| [`mission.py`](mission.py), [`reset.py`](reset.py) | The long missions with PASS/FAIL per stage; reset and print the start |

## Assets

| File | Source | License |
| --- | --- | --- |
| `assets/franka_emika_panda/`, `assets/universal_robots_ur5e/`, `assets/robotiq_2f85/` (downloaded at build) | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | See each folder's LICENSE |
| `assets/textures/earth_*` | three.js examples, made from NASA imagery | MIT (three.js repository) |
| `assets/rover_bench.xml` and the rest of the scene | Generated by `src/rover/sim/scene.py` | Apache-2.0 |

## Develop

| Do | Command, from this directory |
| --- | --- |
| Build locally | `./setup.sh && ./build.sh` (makes `dist/main` and `dist/archive.tar.gz`) |
| Publish a version (push to GitHub first: Viam builds from there) | `viam module build start --version 0.0.7 --ref <full commit sha>`, then check `viam module build list` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |

## License

Apache-2.0. See [LICENSE](LICENSE).
