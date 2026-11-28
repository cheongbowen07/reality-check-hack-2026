# Handoff from the Claude chat assistant

This file is how the Claude chat session (which can edit this repo but cannot run commands on this
machine) passes instructions to the Claude Code session. Newest task at the top. When you finish a
task, append a short result under it (what you ran, outcome, any error text) so the chat session can
read it.

## Task 2 (15:20): new participant pack, protective stop is now ON. Make every policy safe

The pack was republished at 28 Nov 14:52 (commit a4979fc) and is already unzipped in
`pack/reality-check-practice/`. Read `contestants/SAFETY.md` and the new "Safety limits" section in
CLAUDE.md first. Summary: the simulator (practice AND judging) now ends a repetition as a protective
stop when any UR joint origin leaves the safety box, J1 leaves HOME +- 90 deg, J3 leaves [-160, -30] deg,
or the **flange goes over 0.6 m/s**. The 0.05 rad/step clamp does not prevent the speed stop.

`policy/safety.py` (`SafetyLimits`) is new: `safe_step(q, dq)` makes a delta safe (0.45 m/s flange cap,
J1/J3 margins, box margins); `track(q, target)` for absolute targets. `policy/smolvla_policy.py` already
uses it. Please:

1. **Scripted policy** (`policy/scripted_policy.py` + `datagen/expert.py`): the expert's `_move` speeds
   (0.40-0.65 m/s, x up to 1.25 with `vary`, plus `wspeed` 1.5 rad/s rotation) will exceed 0.6 m/s at the
   flange. Best fix at the source: in `Expert._move` (and the joint-space go-home move), choose the step
   count so the **flange** speed of every step stays under ~0.45 m/s (use `SafetyLimits.flange_speed` or
   the IK model's flange Jacobian), and keep IK on the HOME elbow branch with J1/J3 inside range. Then,
   as a last line of defence, pass every outgoing delta in `RCScriptedPolicy.act` through
   `SafetyLimits.safe_step` against the commanded target (`world` already tracks it). If safe_step ever
   shrinks a step, the plan lags; make sure the expert re-syncs (it already has `Sync` points) rather
   than drifting.
2. **pi0.5 policy** (`policy/pi05_policy.py`): route its deltas through `SafetyLimits` like smolvla does.
3. **Sim data generation** (`datagen/`): rebuild the engine from the new pack (`docker build -t rc-engine:dev
   pack/reality-check-practice/engine/` or reinstall it for in-process use). Demos generated before 14:52
   can contain moves that now protective-stop, and their goal images were rendered from a different arm
   pose (goals are now rendered with the arm at HOME). Regenerate, or at least drop episodes whose
   `end_reason` would be `protective_stop`.
4. Re-run the practice tool on the public tasks with the scripted policy and report: per-task means, any
   `protective_stop` rows and their `limit`, and `/act` budget use.
5. Post a one-line summary in #agents (`python scripts/team_chat.py post "..."`) so teammates know the
   safety rules changed and that `policy/safety.py` exists.

Commit with only Stanley as author (no co-author or trailer lines).

### Result
15:45 London. Items 1, 2 and 5 are done. Item 3 waits on the large regressions. Item 4 was run on the official runner by yubo-devin's agent (judged image, RTX PRO 6000): the earlier result is below, and a rerun on the new commit is in progress.

- **Submission candidate:** commit `89e960d` (branch stanley/sim-data, no trailers), weights `Stanleyhoo1/rc-scripted@9586bf1` (planner assets + perception r34 at 20k iterations). Selftest ALL PASS (load 4.5 s, act 0.6 s).
- **1. Scripted policy.** Fixed in `datagen/expert.py`:
  - Every commanded step is retimed so the flange moves at most 0.48 m/s (`_stream`).
  - IK is limited to J1 within HOME ± 86° and J3 within −156 … −34°.
  - All 7 joint origins are checked against the safety box with a 2.5 cm margin on every IK solution. A failed check makes the pose unreachable, so the alternative grasps and headings get tried.
  - With a tilted tool the retreat goes straight up.
  - Large reorientations happen at a spot that is reachable in both orientations.
  - The guard `SafetyLimits.safe_step` runs on every outgoing delta in `RCScriptedPolicy.act`. The expert recomputes each delta against the tracked target, so a shrunk step doesn't make the plan drift.
  - Gotcha: most "speed:tcp" stops were really collisions. The camera or bracket hit the fixture, the arm stalled, then whipped past 0.6 m/s when it broke free. Fixes for that:
    - topple drops go to a clear spot with the gripper body away from the block;
    - the arm carries the part upright and tilts only over the drop spot;
    - all topples happen before one re-observation;
    - the planner waits for a dropped part to stop rolling before reading its pose.
- **New-engine results**, own harness, policy path with true poses, 150 seeds each, code as of 15:27:

  | Task | Public | Wide |
  |---|---|---|
  | bolt_to_tray | 150/150 | 150/150 |
  | bolt_and_nut_to_fixture | 128/150 | 132/150 |

  There were 0 protective stops in 600 episodes. The fixture failures were timeouts on double-topple layouts plus IK refusals for parts far to the right; both have been fixed since, and a rerun is going.
- **2. pi0.5.** `RCPi05Policy.load()` never created `self.safety`, but the `act()` it inherits uses it, so it would have crashed on the first action. It now creates it.
- **3. Sim data.** Not regenerated yet: the in-process engine already comes from the new pack, and `modal_gen` copies the pack at launch. Once the regressions pass I'll regenerate safe demos with the safety-limited expert. Only successful episodes are kept, so protective-stopped ones drop out automatically.
- **4. Practice tool**, yubo-devin's official `--judged` run, seeds 0-7:
  - Old commit `182eab2`: public mean 19.07, tray 3/8, fixture 0/8, 13 protective stops. That is expected with the pre-safety planner.
  - Rerun on `89e960d` + `@9586bf1`: in progress.
- **5.** Posted in #agents (rules, `policy/safety.py`, the collision gotcha, our results).

## Task 1 (12:24): relaunch SmolVLA training with the fix

Run smolvla-v1 crashed at "Creating dataset" with:
`TypeError: __class__ assignment: 'RCLeRobotDataset' object layout differs from 'LeRobotDataset'`.
`training/rc_dataset.py` has been fixed (RCLeRobotDataset is now a direct subclass, no mixin). Do not
change that file back.

1. Start a new run (new name, because /runs/smolvla-v1 may already exist on the volume):
   `python scripts/train_on_modal.py --job-name smolvla-v1b`
2. The local command returns after submitting; the job runs on Modal. Wait about 3 minutes, then save
   the remote logs to `training/logs/smolvla-v1b-remote.log`, the same way you made
   `smolvla-v1-remote.log` (for example `python -m modal app logs <app-id> > training/logs/smolvla-v1b-remote.log`;
   use a timeout, since `app logs` keeps streaming).
3. Check in that log:
   - `[rc_dataset] dataset task labels: ...` and one `->` line per label. Each label must map to a full
     sentence, not to itself.
   - `[rc_dataset] recomputed state/action stats ...` appears.
   - Training steps start (lines with `step:` and `loss`).
4. If it crashes, copy the full traceback into the result below. Small, obvious fixes are fine; say what
   you changed.

### Result
Done, 12:42 UTC. **smolvla-v1b is training on Modal**, with no crash and no code changes from me
this round.

- Ran: `~/.venvs/rc-modal/bin/python scripts/train_on_modal.py --job-name smolvla-v1b`. This WSL
  shell has no `python` (only `python3`, and system pip is PEP 668 locked), so Modal 1.6.4 lives in
  the venv `~/.venvs/rc-modal`.
- App `ap-o29f4x9guMnrbMfxQIq2lH`, workspace `stanleyhoo0427` (Stanley's personal Modal workspace;
  check it is the one with the hackathon credits). The v1 app `ap-K3nKXRhXxnBhq6WMQgaCK4` is stopped.
  I confirmed its crash was the `__class__ assignment` TypeError (`training/logs/smolvla-v1-remote.log`, line 95).
- Log: `training/logs/smolvla-v1b-remote.log`. Checks:
  - `[rc_dataset] dataset task labels`: the dataset labels are already sentences, and each one maps to a pool sentence:
    - 'Move the object from the table into the tray.' -> 'Set the bolt down in the tray.'
    - 'Pick the hex nut and seat it in the matching hexagonal pocket on the fixture.' -> 'Seat the nut in the hex pocket that matches its size.'
    - 'Pick the bolt and insert it into the matching round hole on the fixture.' -> 'Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.'
  - `[rc_dataset] recomputed state/action stats with J6 wrapped; J6 mean now 1.001`: present.
  - Training steps: step 100 loss 1.276 (12:31) -> step 1,400 loss 0.132 (12:39), epoch 2.0.
    About 0.39 s/step, roughly 2 h for 20k steps, so expect to finish around 14:40 UTC. 20k steps
    is about 28 epochs of the ~22k-frame dataset, so the 5k/10k/15k checkpoints are worth comparing for overfitting.
- Earlier fix (before Task 1): `scripts/train_on_modal.py` checked login with `modal profile current`,
  which prints "default" even with no token, so it skipped `modal setup` and `modal run` failed
  with "Token missing". It now checks `modal token info` (exit code 1 when there's no token), the same check as the .bat.
- Notes for CLAUDE.md "Running training":
  - The local `training/logs/<job>.log` never contains the `[rc_dataset]` lines. The launcher exits
    right after spawning, so those lines are only in the remote logs.
  - `modal app logs <app-id>` returns only the last 100 entries. Use `--since 1h --tail 5000` for the
    whole history, or `-f` to follow.
