# Planner expert

A second scripted expert that reads the true poses, like `expert/scripted.py`. It is written as small skills over a
scene interface, so the same code can drive the judge's engine (MuJoCo) and the Isaac port.

## Results

These use the in-process `public` profile and the f864e36 kit engine, measured 28 Nov.

| Task | Seeds | Success | Mean steps | Mean points |
|---|---|---|---|---|
| `bolt_to_tray` | 0–199 | 200/200 | 143 | 105.7 |
| `bolt_and_nut_to_fixture` | 0–59 | 60/60 | 443 | 85.1 |

## Run

Set `PACK` to the kit's engine folder first.

```bash
PYTHONPATH=$PACK:. $PACK/.venv/bin/python -m expert.planner.rc_scene --task bolt_and_nut_to_fixture --seeds 0-59
MUJOCO_GL=egl PYTHONPATH=$PACK:. $PACK/.venv/bin/python -m expert.planner.contact_sheet --seed 4 --camera right --out sheet.png
```

To record LeRobot demos, use the team recorder with `--expert planner`: `expert/record.py --expert planner --task ... --seeds ... --out ...`.

## How it works

- **`kinematics.py`:** damped-least-squares IK on the `gripperframe` site. It uses a gripper table measured in the engine, which gives the pad gap and pad depth for each command (the pads sit 8.2–10.6 cm beyond the site as they close).
- **`motion.py`:** straight-line moves with orientation slerp and a quintic time profile. Each step it runs IK and clips the joint change to 0.05 rad. The joint target `T` is tracked exactly as the engine tracks it. If the IK gets stuck it re-seeds from HOME.
- **`skills.py`:**
  - **Lying bolt, tray:** grasped across the shank near the centre of mass.
  - **Washer:** pinched across its outside, with the pad bottoms 1 mm above the table.
  - **Tray placement:** the part's long axis is laid along the tray's long side.
  - **Bolt into a hole:** grasped 16.5 mm under the head. The bolt is turned tip-down with the tool horizontal, so the gripper body sits over the low tray side, then released from 13.7 cm and dropped in. The arm returns to HOME in joint space afterwards.
  - **Nut into a pocket:** pinched across the flats and turned to the nearest pocket flat (mod 60°). It is dropped from 3 mm above the pocket.
  - **Leaning bolt:** gripped just above the head (the tip rests on the fixture face), carried away from the fixture and set down. It then takes the lying-bolt path.
  - **Nut on its edge:** the closed fingers push its top over along its axis, away from the fixture.
- **`rc_scene.py`:** the engine adapter and episode runner. `PlannerExpert` matches `Expert.run(seed, recorder=...)`.

## Known issues

- TCP force peaks above 150 N on about 20% of fixture episodes, from bumps during grasps. The force is measured but not scored, and enforcement is off in judged runs. It still matters if we reach the real-arm final.
- Hidden tasks and goals with `on` (a washer on a bolt, a bolt through a washer) are not handled yet.
