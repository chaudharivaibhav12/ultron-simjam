# Perception + memory (Stream C)

```
cameras (RGB-D, names from config.yaml) -> detector -> 3D position per object -> Kalman tracker
      -> prediction "where will it be in X s" -> memory JSON (world + task) -> brain
```

Run the demo (Earth throw + Space jolt, then the repair task through the brain loop):

```
python scripts/perception_demo.py --out out/perception
```

It writes `earth.gif` / `space.gif` (top + side camera; green = tracked, red = true,
yellow = predicted position 1 s ahead), `*_errors.png`, memory snapshots `*_memory_t*.json`
and the repair task's memory `*_task_memory.json`.

## Pieces

| File | What |
| --- | --- |
| `perception/config.yaml` | camera names, detector, rate, depth noise, prediction horizons |
| `perception/cameras.py` | renders RGB + depth + instance masks per camera, with intrinsics and pose; back-projects pixels to world points (batched `Sim.pixel_to_world`) |
| `perception/detectors.py` | `SimSegDetector` (MuJoCo instance masks) and `ViamVisionDetector` (any Viam vision service, e.g. `viam-labs:vision:yolov8`) behind one interface |
| `perception/tracker.py` | fuses cameras axis by axis (top cam gives x, y; side cam gives z), corrects for seeing only the near surface, Kalman filter on position + velocity, physics-aware prediction |
| `perception/__init__.py` | `perceive(sim)`, `predict(state, dt)`, `is_in_slot(obs, obj)`: same API as before; `get().attach(sim, on_update)` tracks at `rate_hz` while skills run |
| `memory/__init__.py` | `Memory`: world objects, task state, replanning, failures, lessons, event log; `snapshot()`, `save()`, `load()`, `for_llm()` |

`ROVER_PERCEPTION=truth` switches back to the simulator's true poses (debugging only).

## Motion model and prediction

- Each object keeps position + velocity (Kalman, 10 Hz by default).
- Under gravity, every update tries both "supported" (constant velocity) and "ballistic"
  (constant velocity + g) and keeps the one that matches the cameras. Ballistic predictions
  fall until they hit the surface below (bench top or floor).
- In zero-g the model is pure drift: `p + v * t`.
- A hidden object is extrapolated for 0.3 s, then frozen at its last estimate and marked
  `occluded`, then `lost` after 2 s. Memory keeps its last known position until it's seen again.
- Predictions for every horizon in `predict_horizons_s` are stored in memory as
  `{"in_s", "at_t", "pos"}`.

## Memory document

```
world: {t, physics, gravity, objects: {name: {pos, vel, speed, depth_m{cam: m}, seen_by, status,
        motion, moving, in_slot, conf, last_seen, predicted[{in_s, at_t, pos}], home}}}
task:  {command, status, plan[{id, skill, args, status, attempts, reason}], current,
        completed[], next[], replans[{t, reason, old, new}]}
failures[], lessons[], events[] (started_moving, came_to_rest, obj_occluded, seated, step_done, replanned, ...)
```

`mem.replan(new_steps, reason)` keeps finished steps and swaps the rest (for the LLM brain).

## Viam vision (YOLO) and depth

The registry has `viam-labs:vision:yolov8` (YOLOv8, also HuggingFace weights), `viam:vision:onnx-detector`,
built-in `rdk:builtin:color_detector`, plus `viam:vision:detections-to-segments` and
`viam:obstacles-depth` for turning detections + depth into 3D. A stock COCO YOLO does not know
our parts (battery, antenna, sensor cube, wheel), so `detector: viam` needs a fine-tuned model;
`SimSegDetector` can label training images for free. Set `detector: viam`, `viam.vision_service`
and `viam.label_map` in config.yaml once that service exists on the machine. Depth comes from the
sim's RGB-D render (the same thing a RealSense/Orbbec Viam camera returns), with noise added.
