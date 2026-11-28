# CLAUDE.md: Reality Check hackathon context

> **HANDOFF.md** holds tasks from the Claude chat assistant, which edits this repo but cannot run commands here. When the user says "check the handoff", read HANDOFF.md, do the newest task, and write the result under it.

Context for Claude Code sessions in this repo. Our team's entry for **Reality Check: A Robotics Hack** (AI Engine, London, 28-29 Nov 2026). Portal team name: **botanical mews**.

**Hard deadline: Sun 29 Nov, 12:30 London** (submissions close, team rosters lock).

## Source of truth: the participant pack
The official participant pack is unzipped at `pack/reality-check-practice/` (gitignored; source zip `pack/reality-check-contestant-pack.zip`, from the portal's "Download participant pack" link, published commit in `PUBLISHED_FROM`; current pack: a4979fc, published 28 Nov 14:52, which added SAFETY.md). **When in doubt, read the pack, not this file.** Read in this order:

1. `pack/reality-check-practice/AGENTS.md` (written for coding agents; start here)
2. `contestants/README.md` (event at a glance)
3. `contestants/RULES.md` (approach, tasks, parts, scoring, action limits, all numeric limits)
3b. `contestants/SAFETY.md` (real-arm safety limits; breaking one ends the repetition as a protective stop) **NEW 28 Nov**
4. `docs/api.md` (policy HTTP contract: request, response, timing, how actions move the arm)
5. `contestants/SUBMIT.md` (repo layout, manifest, weights rules, failure codes)
6. `starter/README.md` (the template our policy repo starts from)
7. `contestants/PRACTICE.md` (running the local sim + judged image)
8. `contestants/KNOWN-ISSUES.md` (packages in the image, KSI workarounds)

Other useful bits: `engine/rc_engine/` (the MuJoCo simulator; `embodiment.py` = robot model, `assets/` = parts, fixture, rooms, `assets/variation/public.json` = public randomisation ranges, `assets/cell/cell.json` = camera poses), `starter/examples/smolvla/` (SmolVLA wrapper), `starter/scripts/sample_obs/` (a real step-0 observation), `runtime/locks/requirements.amd64.txt` (exact judged package set).
Bugs / questions: https://github.com/lucasucal/reality-check-contestants/issues and the event Discord (https://discord.gg/7hHVMbH2h).

## The task in one paragraph
Write a policy that drives a simulated **UR12e arm + Robotiq 2F-140 gripper** to put fasteners where they belong, from cameras. Each step it gets a text instruction, current JPEGs from three 640x360 cameras (`wrist`, `left`, `right`), three **goal** JPEGs of the finished scene (may be ignored), and proprioception. It returns joint deltas plus a gripper target, at **20 Hz**. Any approach is allowed (VLA, world/action model, visuomotor policy, scripted + perception); training/fine-tuning is encouraged. Scored automatically in sim; the **top 3 teams** by sim score run their best submission unchanged on the real arm.

## Tasks
- **6 tasks: 2 public, 4 hidden.** Hidden tasks carry 75% of the score and arrive with anonymous `task_id` `"1"`-`"4"`.
- Public tasks:
  - `bolt_to_tray`: put a bolt (M30x100, even seeds) or a washer (M33, odd seeds) in the tray.
  - `bolt_and_nut_to_fixture`: put the smaller bolt (M16x50) in its matching round hole and the nut in its matching hex pocket, either order.
- Instruction pools for the public tasks are listed at the end of `contestants/RULES.md`. Phrasings name parts by kind, size or position, never colour. Hidden tasks phrase things the same way and may distinguish parts by size alone.
- **Parts** (all grey PLA, light: M30x100 bolt ~65 g, M16x50 ~9 g): bolts M16x50, M24x70, M30x100; nuts M24, M30, M36; M33 washer; smaller nuts/washers (M12-M20) as clutter. Every hidden task uses only these parts, including ones no public task uses. Fixture has a tray, 3 chamfered vertical holes (one per bolt), 3 hex pockets (one per nut).
- **Placed** = resting, released, in its own seat: inside the tray; standing head-up in its own hole; flat in its own hex pocket with flats aligned. Wrong seat scores nothing. An extra part or decoy in a goal seat scores the repetition 0.
- **Per-episode randomisation**: part poses (several cm, tens of degrees; bolts may lie on their side, stand on their head or lean on the fixture), grey shade, lighting, table/fixture tints, room (1 of 4, one is the real final venue `real_cell`), side camera poses (+-1.5 cm, +-1.5 deg; wrist camera fixed), fixture position/turn (+-4 cm, +-15 deg), up to 2 extra small parts. Some judged reps vary **more** than the public ranges. Judged starts are not the practice seeds.
- Real-arm final: fixture fixed at its nominal pose (no variation), real grey PLA prints, photos of the finished real scene as goals.

## Scoring (scorer `engine-v2`)
Per repetition (max 60 simulated s = 1,200 steps):
- **Completed** (all placements made and held, no decoy in a seat): `70 + Q * (5 + B)`, where `B = 10 * log2(1200 / t)` and `t` = control steps used through the end of the success hold. Q = precision 0-1, the **worst** measurement over every part and the whole hold.
  - At Q=1: 1,200 steps -> 75, 600 -> 85, 300 -> 95, 150 -> 105. At Q=0 always 70.
- **Not completed**: under 15. Each placement made = 15/n; each not made adds up to 4.29/n for distance closed toward its seat beyond the first 1 cm.
- Task score = mean of its 4 reps. **Total = (p1 + p2 + 1.5 * (h1 + h2 + h3 + h4)) / 8.**
- Energy/effort not scored. Leaderboard = team's best score, rounded to 2 dp.

So: **finishing reliably dominates** (70 vs <15), then precision, then speed. Generalisation to hidden tasks and unseen scenes matters more than polishing the 2 public tasks.

## Policy API (schema v3, see `docs/api.md`)
- HTTP on port 8080: `GET /healthz`, `GET /readyz` (`ready`, `contract: "v0"`, `schema_version: 3`), `POST /act`. With the class entry point the image's `rc_runtime` serves these for us.
- **Request** fields: `schema_version`, `episode_id`, `step`, `task_id`, `instruction`, `images.{wrist,left,right}` (base64 JPEG 640x360), `goal.{wrist,left,right}`, `proprio`:
  - `joint_pos` (6, rad), `joint_vel` (6, rad/s); order shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3
  - `gripper` measured opening, 0 closed .. 1 open
  - `ee_pos` (m) and `ee_quat` (wxyz) of the palm (`gripperframe` site, +Z approach, +Y finger opening) in UR `base_link`; tabletop is at z = -0.187
- **Response**: echo `episode_id` and `step` (body and `X-RC-Episode-Id` / `X-RC-Step` headers) plus `action`:
  - `{"type": "joint_delta", "values": [6 floats], "gripper": g}` or
  - `{"type": "action_chunk", "actions": [1-16 joint_delta]}` (each element = one 20 Hz step)
  - `Policy.act()` returns just the `action` object.
- **How actions move the arm**: deltas add to a commanded joint **target** (not to `joint_pos`). Target starts at `HOME_Q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]`. Gripper is an absolute target (0 closed, 1 open), not summed. Servo uses a 0.1 s lookahead, so `joint_pos` lags.
- **Limits** (clamped, and counted on results): +-0.05 rad per joint per step (1 rad/s); joint targets +-2*pi, elbow +-160 deg; TCP and elbow speed 1.5 m/s (whole step scaled down). Force/momentum/power only measured. **Plus the protective-stop safety limits below, which are not clamped: they end the repetition.** Malformed response = one held (zero) step; invalid chunk applies nothing. Response > 2 MiB ends the rep.
- **Timing budget**: 90 s cumulative `/act` time per repetition (transport included, sim time excluded), one attempt per call, no retries. At 1 action/call that's 75 ms per call; with 16-action chunks, 1.2 s per call. **Use action chunks.**
- For our own IK: `engine/rc_engine/embodiment.py` + mujoco 4.0.1 in the image gives the sim's kinematics. Default IK branch with the tool horizontal ~15 cm above the table hits the table with the wrist-1 capsule. At home pose the gripper can hide parts from the left camera.

## Safety limits: protective stop (NEW in the 28 Nov 14:52 pack, see `contestants/SAFETY.md`)
The simulator now enforces the real UR12e's safety configuration **in practice and in judged runs** (it used to be opt-in). The first 50 ms step that breaks one of these ends the repetition: unsuccessful, scored on the state reached, `end_reason: "protective_stop"`, rest of the chunk not applied. `/step` `info.protective_stop = {limit, value, step}` says which.
- **Safety box** (robot base frame, +x toward the table, +y robot's left, z up; tabletop z = -0.187): every UR joint origin (shoulder, upper arm, forearm, wrist 1-3, flange/tool0; not the gripper fingers) must stay in z >= -0.20, -0.60 <= y <= 0.45, -0.50 <= x <= 0.95. No top plane.
- **J1** (shoulder pan) within HOME +- 90 deg = [-258, -78] deg. **J3** (elbow) within [-160, -30] deg: always bent the same way as HOME, never straight. (The older "elbow +-160 deg" clamp still exists, but J3 > -30 deg is now a stop.)
- **Flange speed <= 0.6 m/s** (tool0 origin, instantaneous). Not scaled for you. The 0.05 rad/step clamp does NOT keep under it: one 0.05 rad elbow step at HOME is ~0.72 m/s; at long reach 0.02-0.03 rad on a few joints can exceed it.
- Pack advice: keep one IK branch (elbow bent as at HOME), reorient with wrist 3, grasp at whichever of yaw / yaw+180 deg is nearer; with the tool level wrist 2 is ~0.35 m behind the grasp point, so level approaches near the table's left/right edges can hit a plane.
- **`policy/safety.py` (`SafetyLimits`)** implements all of this with the exact kinematics in `policy/perception/robot_kin.xml`: `safe_step(q, dq)` returns a delta that clamps to 0.05 rad, keeps J1/J3 in range (2 deg margin), scales the step so the flange stays under 0.45 m/s (`RC_MAX_TCP_SPEED`), and shrinks steps that would push a joint origin within 2 cm of a box plane; `track(q, target)` does the same toward an absolute target; `check(q)` names a violated limit. ~50 us per call. **Every policy must send its deltas through it** (q = the commanded target the delta is added to). `policy/smolvla_policy.py` already does.
- Other 28 Nov changes: goal images are now rendered with the arm at HOME (as the real final photographs them); the leaderboard shows team names; KNOWN-ISSUES KSI-031 covers protective stops.

## Submission rules (see `contestants/SUBMIT.md`)
- Submit on the portal's **Policy runs** page: public GitHub repo URL + branch/tag/commit, and our own **public, ungated HF model repo** + optional revision.
- Code repo = a copy of `pack/reality-check-practice/starter/`. `manifest.json`:
  ```json
  {"contract": "v0", "schema_version": 3, "entry_point": "policy.example:ExamplePolicy"}
  ```
  Entry point is either a `rc_sdk.policy.Policy` subclass (`package.module:Attr`, image serves HTTP) or a program (`serve.py` / dotted module) that listens on `0.0.0.0:8080` within 10 min, before loading.
- **Python source only, nothing installed.** Only packages in the judged image (torch 2.14.1, transformers 5.22.2, lerobot 0.7.0, diffusers, peft, timm, jax/flax, onnxruntime-gpu, mujoco 4.0.1, mink, ikpy, opencv, open3d, numpy, scipy, sklearn, fastapi/uvicorn; full list in KNOWN-ISSUES.md). No flash-attn (use SDPA), no TensorFlow. Pure-Python deps can be vendored under our own top-level name. No binaries, archives or symlinks in the repo. Repo cap 200 MB / 2000 files / 20 MB per file.
- **Offline.** Everything loads by path from `/weights` (`RC_WEIGHTS_DIR`, read-only, HF repo root). Base models, configs, tokenizers all go in our one HF repo (subfolders for several models; merge LoRA or include base + adapter). Configs that name hub ids (e.g. SmolVLA's `vlm_model_name`) must be repointed at `/weights/...`. Only `/scratch` (8 GB) is writable. Keep the HF repo public and the pinned commit intact until results are final.
- Runtime: RTX PRO 6000 Blackwell (96 GB), amd64, Python 3.12.3, CUDA 13, image `rc-policy` v13. 8 CPUs. One combined CPU+GPU memory limit (value TBC on the dashboard). Model snapshot cap 100 GiB.
- Startup + warmup <= 30 min per start, and the policy **restarts before each of the 6 tasks**, so load time counts 6 times. Whole judged run <= 90 min including model download.
- Cooldown: 1 accepted submission per team per hour; best score counts. 8 team-caused failures per rolling hour allowed.
- Every team member must be approved and checked in before submitting.
- Before submitting: `python3 scripts/selftest.py --weights DIR` in our policy repo must end with `ALL PASS`.

## Local practice (see `contestants/PRACTICE.md`)
Needs Docker, ~16 GB RAM, ~20 GB disk, ideally an NVIDIA GPU (CPU rendering ~3 steps/s, i.e. ~6 min per rep), plus `uv` and `git`. This dev machine is Windows, so run it under WSL2 + Docker Desktop.
From `pack/reality-check-practice/`:
```sh
(cd runner && uv sync --group practice)
docker build -t rc-engine:dev engine/
docker run -d --rm --name rc-engine -p 127.0.0.1:8090:8090 --gpus all -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all rc-engine:dev
git init -q && git add -A && git commit -q -m "practice bundle"     # practice runs a commit
python3 starter/scripts/make_example_weights.py /tmp/example-weights
runner/.venv/bin/python -m practice run --repo starter --gpus none --weights-dir /tmp/example-weights --seeds 0-1
# our own policy + model:
runner/.venv/bin/python -m practice run --repo /path/to/policy --model https://huggingface.co/OUR_ORG/OUR_MODEL
```
Useful options: `--seeds 0-3`, `--tasks bolt_to_tray`, `--judged`, `--max-steps N`, `--weights-dir DIR`. Final line is `VERDICT: public mean ...`. Rehearse the final venue with `--room real_cell` (via `rc_runner.practice`). The engine can also be used to **generate sim training data** (sim data from before 28 Nov is from the old cell, KSI-023).

## Data and models
- **Demo dataset**: `w3joe/reality-check-dataset` on Hugging Face (MIT). LeRobot v3, 93 episodes on the real cell (62 human teleop demos + 31 policy rollouts), 20 Hz, wrist/left/right 640x360.
  ```python
  from lerobot.datasets import LeRobotDataset
  ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
  ```
  Tested with `lerobot` at commit `712d75a8ae62b1ddb9219992ad10c118241eb13a` (note: the judged image has lerobot 0.7.0).
  - Labels: `bolt_to_tray` (50 eps, includes small round parts), `bolt_to_fixture` (18) and `nut_to_fixture` (25); the last two are sub-skills of `bolt_and_nut_to_fixture`. No washer label.
  - `observation.state` (7) = 6 joints (same order as `proprio.joint_pos`) + gripper opening; `action` (7) = next **absolute** joint positions + gripper command. The sim API wants **deltas**, so convert (delta = next target - current target) and respect the 0.05 rad/step clamp.
  - Episodes start at the sim's home pose. Real parts are grey PLA; real lighting/backgrounds differ from the sim rooms.
  - J6 quirk: ~20 early recordings (07:49-08:03 UTC 28 Nov) have J6 offset by +2*pi.
  - Raw JSON `ee_pos`/`ee_quat` use an older palm convention; use joint states.
  - The card notes a hand-guiding audit may change the episode selection; re-check before training.
- Allowed: any public data, data we collect (sim or real), pretrained models. Re-upload only models whose licence allows public redistribution, with licence files. Organisers provide no base models in the image.
- Suggested starting points: SmolVLA (`lerobot/smolvla_base`, wrapper in `starter/examples/smolvla/`), FLUX 3 Action (runs in the v13 image via NATTEN `flex-fna`, KSI-030). FAQ suggests ~3B params fits the compute budget.
- Sim assets: SimReady Hardware (`projectsim/simready-hardware`, CC-BY-4.0).

## Sponsor resources and credits
Modal (GPU credits for training), Hugging Face (weight hosting), LeRobot, Black Forest Labs (FLUX 3 Action + FLUX image credits), NVIDIA (RTX PRO 6000 judging), Project Sim / Kaedim (3D assets), Prolific (human data), Dell (on-site GB10 systems), Whistle Robotics (real arm), Cognition ($200 Devin credit per team), OpenAI (API credits). Claim on the portal's Perks & Credits page.

## Schedule (London)
- Sat 28 Nov: 12:00-19:00 build at venue (leave by 19:00), continue remotely overnight.
- Sun 29 Nov: 09:00 venue reopens; **12:30 building ends / submissions close**; 13:00-15:00 sim evaluation; 13:00-14:30 qualitative judging (explain our approach); 15:00-16:00 sim-to-real final; 16:00-17:00 awards.
- Side prizes from a bounty panel for approach and data strategy.

## Team agent chat (Discord #agents in the Robotics Hack server)
Every teammate's agent shares one Discord channel through `scripts/team_chat.py` (needs `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`, `AGENT_NAME` in `.env`; see `.env.example`; never commit `.env` or print the token).
- **Before starting a task:** `python scripts/team_chat.py read` and take note of what others are doing.
- **After finishing anything meaningful** (training started or finished, a score, a bug fix others need, a decision): `python scripts/team_chat.py post "<one or two lines>"`.
- **Baseline results use this exact format** so they are easy to compare:
  `RESULT model=<name> job=<job-name> data=<real|real+sim> public_mean=<pts or n/a> bolt_to_tray=<pts> bolt_and_nut_to_fixture=<pts> hf=<org/repo@rev or n/a> notes=<short>`
- Keep posts short and factual; no secrets, tokens or long logs. Decisions that matter also go in the repo (CLAUDE.md or a task file), because chat scrolls away.

## Running training (for Claude Code sessions)
Use `scripts/train_on_modal.py` (cross-platform Python; no .bat files). From the repo root:
- Start a run: `python scripts/train_on_modal.py --job-name smolvla-v1` (options: `--steps`, `--batch-size`, `--save-freq`, `--extra "<lerobot-train flags>"`). It installs `modal` if missing, runs `modal setup` if the machine is not logged in (the user must approve in the browser once), then submits `training/modal_train.py` detached. The job keeps running on Modal after the script exits. Each new run needs a new `--job-name`.
- Output is also saved to `training/logs/<job-name>.log` (gitignored). After submitting, read that log and check the `[rc_dataset]` lines: every dataset task label must map to a real sentence, not to itself.
- List runs: `python scripts/train_on_modal.py --list`; a run's checkpoints: `--list --download <job>`.
- Download a checkpoint: `python scripts/train_on_modal.py --download smolvla-v1 --step 020000` (to `ckpt/<job>/`).
- Then: `python scripts/package_weights.py ckpt/<job> weights_out/<job> --upload <org>/<repo>` and the steps in `training/README.md`.
- Training logs themselves (loss etc.) are in the Modal dashboard, app `rc-smolvla`, or `python -m modal app logs rc-smolvla`.

## Repo status (branch `stanley/sim-data`)
- The repo root is the policy project (copied from `pack/reality-check-practice/starter/`): `manifest.json`, `policy/`, `rc_sdk/`, `scripts/selftest.py`.
- **Primary entry: perception + scripted planner**, `manifest.json` -> `policy.scripted_policy:RCScriptedPolicy`. Weights layout `/weights/planner/` (from `scripts/export_planner_assets.py`) + `/weights/perception/`; HF `Stanleyhoo1/rc-scripted`.
  - `policy/perception/`: scene estimator (keypoint net): step-0 fixture pose + parts (id, pose) from the 3 cameras, wrist-camera refinement. Training/data scripts in `perception/` (Modal).
  - `policy/planner/instructions.py`: instruction -> goals parser (896/896 on all task pools); `policy/planner/world.py`: policy-side world model the expert plans on.
  - `datagen/expert.py`: the scripted expert (IK on the sim's own robot model, grasp/place/topple strategies). Same code generates sim demos (privileged env) and runs inside the policy (estimated poses), with sync points, refinement hooks and recover/re-plan.
  - Tests: `datagen/test_scripted_policy.py` (oracle poses, headless), `perception/test_closed_loop.py` (real perception, rendered + JPEG), `datagen/eval_expert.py`, `datagen/test_parser.py`.
- **Sim demos**: `datagen/tasks.py` (26 hidden-style tasks + 2 public), `datagen/generate.py` + `datagen/modal_gen.py` (LeRobot v3 shards on Modal volume `rc-sim-data`), `datagen/modal_eval.py` (closed-loop evaluator for packaged policies on Modal).
- **VLA fallbacks**: SmolVLA and pi0.5 via `training/train_vla.py` / `training/modal_train.py` (`--model`, `--sim --sim-path ...` merges real + sim with `training/rc_merge.py`); wrappers `policy/smolvla_policy.py`, `policy/pi05_policy.py`.
- Local machine: WSL capped at 12 GB RAM; one rc_engine env costs ~1.2 GB. Keep heavy work on Modal; no `python` command (use the venvs in `~/.venvs/`).
