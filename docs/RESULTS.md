# Results log

Every run we've recorded. "Guard" is the rescue guard (`ROVER_PERCEPTION`), "arm" is the policy's perception (`--perception`).
All in space unless noted. PASS = every stage passed, judged from simulator truth.

## Mission runs

| Time (ET) | Scenario | Policy | Arm | Guard | Arm sees | Seed | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2:40 | repair | scripted | xarm7 | truth | truth | 1 | **PASS 5/5** | 1 rescue |
| 2:55 | repair | scripted | xarm7 | vision | vision | 1 | FAIL 0/5 | guard thrash, 7 rescues |
| 3:02 | repair | scripted | xarm7 | off | vision | 1 | FAIL 1/5 | battery not seated (camera precision) |
| 3:04 | repair | mpc | xarm7 | vision | truth | 1 | FAIL 3/5 | antenna out of reach |
| 3:10 | repair (randomized) | mpc | xarm7 | vision | truth | 1 | **PASS 5/5** | 2 rescues |
| 3:10 | repair (randomized) | mpc | xarm7 | vision | truth | 2 | FAIL 1/5 | battery grasp missed |
| 3:10 | repair (randomized) | mpc | xarm7 | vision | truth | 3 | FAIL 2/5 | antenna out of reach |
| 3:22 | sabotage | mpc | xarm7 | vision | truth | 1 | **PASS 8/8** | 3 knock-outs, all redone |
| 3:22 | sabotage | mpc | panda | vision | truth | 1 | FAIL 3/6 | antenna lost |
| 3:22 | sabotage | mpc | ur5e | vision | truth | 1 | FAIL 2/7 | battery redo failed, antenna lost |

## Full sweep, 3:46 PM (run_all.sh: mpc, arm sees truth, guard on cameras, seed 1, space)

| Scenario | panda | ur5e | xarm7 |
| --- | --- | --- | --- |
| repair | FAIL 2/5 | FAIL 2/5 | FAIL 3/5 |
| overhaul | FAIL 3/6 | FAIL 5/6 | FAIL 3/6 |
| sabotage | FAIL 3/6 | FAIL 3/6 | **PASS 8/8** |
| debris | FAIL 2/6 | **PASS 6/6** | FAIL 1/6 |

2 of 12 missions passed, 46 of 71 stages. Reproduce with `sh scripts/run_all.sh`.

## Earlier (my container, guard on truth, scripted, 3 seeds each)

| Scenario | panda | ur5e | xarm7 |
| --- | --- | --- | --- |
| repair, earth | 3/3 | 3/3 | 0/3 |
| repair, space | 1/3 | 2/3 | 3/3 |

## Demo pick so far

No arm passes all four on seed 1. Passing runs to show: **sabotage on xarm7** (8/8, all 3 knock-outs redone) and
**debris on ur5e** (6/6). xarm7 repair passed 5/5 with `--randomize` seed 1 earlier.
