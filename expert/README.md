# Scripted expert

A hand-written controller that reads the simulator's **true** part and seat poses. A judged policy never sees these. We use the expert to generate successful demonstrations to train on. It is not a submission.

## Run it

From the practice kit's engine folder, so that `rc_engine` imports:

```bash
cd ~/Downloads/reality-check-practice/engine
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$HOME/Robotics and AI/reality-check-hack-2026/expert/scripted.py" --task bolt_to_tray --seeds 0-95
```

`--verbose` prints the pinch point and the part pose after each move. `--render` renders the cameras (slower; images are needed only for recording data).

## Code layout

- `policy/scene.py`: `SceneState`, the only thing the controller knows about the table (parts, seats, goals, world metres). `scene_from_env` fills it from the simulator's true state.
- `policy/controller.py`: the planning and IK. It reads a `SceneState` and drives a small "world" interface (`target`, `q`, `scene`, `step()`).
- `expert/scripted.py`: the in-process world, backed by `rc_engine` (this CLI, and `record.py`).
- `policy/expert_policy.py`: the same controller behind `/act`. It runs in a thread per episode, and each `step()` waits for the next observation. Entry point `policy.expert_policy:ExpertPolicy`.

## Run it as a policy (oracle, local only)

The policy needs a scene source. Until perception exists, that's the true scene from a local side channel. Judging has no such channel, so **this can't be submitted**.

```bash
# 1. arm model for the policy's IK (once; mujoco 4.0.1 like the judged image)
cd ~/Downloads/reality-check-practice/engine
PYTHONPATH=. .venv/bin/python "$REPO/tools/export_arm.py" /tmp/rc-oracle-weights
# 2. engine + true-scene side channel on :8091
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$REPO/tools/oracle_engine.py" --tasks bolt_to_tray,bolt_and_nut_to_fixture
# 3. policy (from the repo; .venv is the main checkout's)
RC_WEIGHTS_DIR=/tmp/rc-oracle-weights RC_ORACLE_URL=http://127.0.0.1:8091 PYTHONPATH=rc_sdk:. .venv/bin/python -m rc_sdk --port 8081 --policy policy.expert_policy:ExpertPolicy
# 4. score
cd ~/Downloads/reality-check-practice/runner && uv run python -m rc_runner.practice --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8081 --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 --judged --scenario-seconds 60
```

Seeds 0–3, Sat 28 Nov: `bolt_to_tray` 4/4 (105.00 mean), `bolt_and_nut_to_fixture` 3/4 (59.73 mean), public mean 82.37. `/act` p50 1.7 ms, at most 3.1 s per repetition.

## How much perception error it survives

`scripted.py --noise-part-mm/--noise-part-deg/--noise-fixture-mm/--noise-fixture-deg` adds a fixed error per part and episode (as a vision model's bias would be), and one rigid shift or turn of the fixture about its seats' centre. Seeds 0–47, one error type at a time, successes out of 48:

| Error | Size | `bolt_to_tray` | `bolt_and_nut_to_fixture` |
|---|---|---|---|
| none | | 48 | 37 |
| part position | 2 / 4 / 6 / 10 mm | 47 / 44 / 37 / 25 | 35 / 34 / 29 / 23 |
| part yaw | 5 / 10 / 20° | 47 / 47 / 44 | 40 / 36 / 15 |
| fixture position | 2 / 4 / 6 / 10 mm | 48 / 48 / 48 / 48 | 38 / 34 / 38 / 32 |
| fixture yaw | 2 / 5 / 10° | 48 / 48 / 48 | 38 / 39 / 0 |

Differences of about ±3 out of 48 are seed noise. **Targets for perception:** part position within about 3 mm, part yaw within 10°, fixture position within 4 mm, fixture yaw within 5°. The tray tolerates any fixture error tested. The fixture task is the sensitive one, because the insertion servos the *estimated* part onto the seat, so a part bias goes straight into the seat error. In judging, the in-hand part pose should come from the wrist camera, whose pose is exact.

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
| `bolt_and_nut_to_fixture` | 0–95 | 74/96 | about 65 |

The 3 tray failures (seeds 56, 80, 92) are all bolts leaning against the fixture.

### The fixture task

- **Small bolt into its hole:** grasp it by the **head**, at a pinch height of 3.7 cm. Any lower and the closing fingers dip, catch on the table and jam. Then turn the wrist a slow quarter turn so the bolt is head-up, and correct any slip in the fingers. Line the shank up over the hole and let go just above the seat. Before turning, the wrist spins to whichever of 48 hand directions the IK can reach with the arm clear of the table. The obvious direction folds the arm until the wrist hits the table.
- **Nut into its pocket:** pinched across two flats, turned to the nearest pocket flat (mod 60°), centred on the pocket axis, then dropped from 4 mm above the top face.
- **Set-down first:** a nut standing on a flat, or a small bolt leaning head-down, is picked up as it stands, turned in the air, and set down lying flat. Then the normal grasp runs. Pushing them over didn't work: the nut slid, and the bolt is pinned against the fixture.
- **IK:** a null-space pull toward the home posture keeps the elbow up.
- **Dead ends:** a light "pivot" grip, meant to let the bolt swing tip-down, doesn't work. The 2F-140 model holds the bolt however loosely it is commanded.

Fixture failures still left: some set-downs that land badly, a few bolt-in-hole misses, and occasional nut misses.
