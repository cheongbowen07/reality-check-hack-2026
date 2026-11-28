# Scripted expert

A hand-written controller that reads the simulator's **true** part and seat poses. A judged policy never sees these. We use the expert to generate successful demonstrations to train on. It is not a submission.

## Run it

From the practice kit's engine folder, so that `rc_engine` imports:

```bash
cd ~/Downloads/reality-check-practice/engine
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$HOME/Robotics and AI/reality-check-hack-2026/expert/scripted.py" --task bolt_to_tray --seeds 0-95
```

`--verbose` prints the pinch point and the part pose after each move. `--render` renders the cameras (slower; images are needed only for recording data).

## How it works

- **IK:** damped least squares on the pinch point. That's 8.2 cm below the `gripperframe` site, between the pads. Orientation is included. The IK runs on a scratch copy of the MuJoCo data.
- **Motion:** the commanded pinch point moves at most 1.2 cm per step. IK runs every step, and the joint change is clipped to the engine's 0.05 rad.
- **Grasps:**
  - Lying bolt: pinched across the shank, near the head.
  - Bolt standing on its head: from above, 3 cm below the top.
  - Leaning bolt: along its shank. Each retry uses a different depth.
  - Washer: an **inside grip**. The closed fingers go into the hole and open against its rim, because the finger housings hit the table before the pads can pinch a 5 mm part.
- **Retries:** if the part didn't rise after the lift, it lets go and re-plans from the live state, up to 4 attempts.
- **Placing:** a lying-grasped bolt is turned to lie along the tray's long side. The release height comes from how far the part hangs below the pinch point.

## Results (in-process, `public` variation profile)

| Task | Seeds | Success | Mean points |
|---|---|---|---|
| `bolt_to_tray` | 0–95 | 93/96 | 101.31 |
| `bolt_and_nut_to_fixture` | not done yet | | |

The 3 failures (seeds 56, 80, 92) are all bolts leaning against the fixture.
