# Commands for a UI

Everything goes through one Viam resource: the `simjam-test` generic service, with `DoCommand`.
Every command is a JSON object with a `"command"` key. The other keys are optional, and the UI's dropdowns map onto them
one to one.

## 1. Fill the dropdowns: `options`

```json
{"command": "options"}
```

Returns every valid choice, so nothing is hardcoded in the UI:

```json
{
  "commands": ["options", "reset", "run", "mission", "status"],
  "robot": ["panda", "ur5e", "xarm7"],
  "policy": ["fake", "scripted", "openloop", "mpc"],
  "physics": ["earth", "moon", "space"],
  "perception": ["vision", "truth"],
  "scenario": [{"name": "repair", "about": "..."}, {"name": "overhaul", "about": "..."},
               {"name": "sabotage", "about": "..."}, {"name": "debris", "about": "..."}],
  "parts": ["battery", "sensor_cube", "antenna", "spare_wheel"],
  "defaults": {"robot": "panda", "policy": "scripted", "physics": "space", "perception": "truth",
               "scenario": "repair", "seed": 1, "jolt": 0.03, "randomize": false, "jeopardize": 0.0,
               "rescue": true, "realtime": true},
  "ranges": {"seed": [1, 1000], "jolt": [0.0, 0.1], "jeopardize": [0.0, 1.0]}
}
```

## 2. The controls

| UI control | Key | Values | Meaning |
| --- | --- | --- | --- |
| Dropdown | `scenario` | repair, overhaul, sabotage, debris | which long-horizon mission (`about` is the tooltip) |
| Dropdown | `robot` | panda, ur5e, xarm7 | which arm |
| Dropdown | `policy` | scripted, mpc, openloop, fake | how the arm decides |
| Dropdown | `physics` | space, earth, moon | the world |
| Dropdown | `perception` | vision, truth | vision: cameras only. truth: exact positions (best case) |
| Number | `seed` | 1 to 1000 | same seed, same run |
| Checkbox | `randomize` | true / false | shift and turn every part at the start |
| Slider | `jeopardize` | 0 to 1 | chance each fitted part is knocked out again |
| Slider | `jolt` | 0 to 0.1 m/s | thruster kick strength (space) |
| Checkbox | `rescue` | true / false | the guard that saves drifting parts |
| Checkbox | `realtime` | true / false | true: watchable speed on scene-cam. false: as fast as possible |

## 3. Buttons

| Button | Send |
| --- | --- |
| Reset | `{"command": "reset", "robot": "xarm7", "physics": "space", "seed": 1, "randomize": false}` |
| Start mission | `{"command": "mission", "scenario": "sabotage", "robot": "xarm7", "policy": "mpc", "physics": "space", "perception": "vision", "seed": 1}` |
| Battery task only | `{"command": "run", "robot": "ur5e", "policy": "scripted", "physics": "space"}` |
| All robots × worlds | `{"command": "run", "grid": true}` |
| Refresh / progress | `{"command": "status"}` |

Reset returns `{"reset": true, "robot": ..., "physics": ..., "seed": ..., "randomize": ...}`.

## 4. Running a mission: start, then poll

`mission` only returns when the mission ends, after 1 to 3 minutes. Send it, and meanwhile poll `status` every
second or two with a second DoCommand call. Status doesn't wait for the mission.

`status` while running:

```json
{"running": true, "scenario": "sabotage", "summary": "running: 3 stages done",
 "stages": [{"stage": "Replace the battery", "passed": true, "t": 9.6, "reason": "seated"}, ...],
 "events": [{"event": "battery pulled out of its slot", "obj": "battery", "t": 9.6}],
 "sim_time_s": 41.2, "state": "REPAIRING", "step": "Carrying the sensor cube to the rover"}
```

Show `stages` as a list with a green PASS or red FAIL each, `events` as warnings, and `step` as the live caption.

The final result (from `mission`, or from `status` afterwards):

```json
{"passed": true, "scenario": "sabotage",
 "summary": "MISSION PASS: 7/7 stages | PASS Replace the battery | PASS Replace the battery (again) | ...",
 "metrics": {"stages": [...], "jeopardized": [...], "rescues": 0, "lost": [], "sim_time_s": 70.5,
             "run_time_s": 74.2, "seated": 3, "total": 3}}
```

Only one run at a time: a second `mission`, `run` or `reset` waits for the first to finish.

## 5. Calling it

Python (Viam SDK):

```python
from viam.robot.client import RobotClient
from viam.services.generic import Generic

machine = await RobotClient.at_address(ADDRESS, RobotClient.Options.with_api_key(api_key=KEY, api_key_id=KEY_ID))
svc = Generic.from_robot(machine, "simjam-test")
opts = await svc.do_command({"command": "options"})
result = await svc.do_command({"command": "mission", "scenario": "repair", "robot": "xarm7"})
```

TypeScript (Viam SDK, browser):

```ts
import * as VIAM from '@viamrobotics/sdk';
import { Struct } from '@bufbuild/protobuf';

const svc = new VIAM.GenericServiceClient(machine, 'simjam-test');
const opts = await svc.doCommand(Struct.fromJson({ command: 'options' }));
const result = await svc.doCommand(Struct.fromJson({ command: 'mission', scenario: 'repair', robot: 'xarm7' }));
```

Keep API keys out of the repo: load them from an environment variable or a gitignored `.env`.

The live picture is the `scene-cam` camera (1280×720), with `top-cam` and `side-cam` as the robot's own cameras.

## 6. The same thing without Viam

```bash
python mission.py --list
python mission.py --scenario sabotage --robots panda,ur5e,xarm7 --policy mpc --perception vision --seed 1
python reset.py --robot xarm7 --physics space --seed 1 --randomize
```
