# Isaac data → FLUX 3 Action pipeline — design

Date: 2026-11-28 (Sat). Submission cutoff: **Sun 29 Nov 12:30 London**.
Rulebook: the local contestant pack `reality-check-contestant-pack/reality-check-practice/`
(PUBLISHED_FROM `f864e36`), abbreviated `PACK/` below. Where this spec and the pack disagree,
the pack wins.

## Goal

Produce a policy that scores well in the pack's MuJoCo judge (to reach the top-3 real-arm final)
and transfers to the real UR12e cell. Team decisions (fixed): generate training data in **Isaac
Lab** with a **scripted expert** using privileged part poses, run on **Modal**, and fine-tune
**FLUX 3 Action** (BFL's 7B world action model). A teammate trains a VLA in parallel on the same
dataset; the team submits whichever scores better in MuJoCo practice.

## Gates (first ~2 h, in parallel)

| Gate | Pass criterion | If it fails |
|---|---|---|
| **G1 Isaac renders on Modal** | Isaac Lab 3.0 on a Modal L40S saves 3 RGB views (640×360) for 1 env | Same container on another L40S cloud (AWS g6e / Brev); else teammate RTX box |
| **G2 FLUX fits the judge's budget** | In `ghcr.io/lucasucal/rc-policy:v13` on Modal `RTX-PRO-6000`: per-call latency ≤ 0.8 s at chunk 16, 1–2 sampler steps, guidance 1.0; load + compile per start small enough for 6 starts + 24 reps in 90 min | FLUX is not submittable; team relies on the VLA, Isaac data still feeds it |
| **G3 Cell imports into Isaac** | rc_engine's MjSpec → `spec.to_xml()` → `mujoco-usd-converter` 0.10.0 → USD loads in Isaac Lab with `newton_mjwarp` physics; gripper closes with parallel pads | Isaac's UR10e + `Robotiq_2f_140` asset under PhysX, colliders copied from the pack |

## Components (team repo layout)

```
expert/      sim-agnostic scripted planner (no Isaac/MuJoCo imports in core)
isaac/       Isaac Lab 3.0 env: cell, actuator model, cameras, variation, scoring, goal render
data/        LeRobot v3 exporter, real-data prep, merge + upload
modal_app/   Modal functions: isaac_smoke, datagen workers, flux_train, practice/latency harness
flux/        FLUX 3 Action train config (ur12e), export, smoke-test scripts
submission/  the policy repo contents (copied to a fresh public GitHub repo per submission)
docs/        this spec, plans
```

### expert/ — scripted planner

- Input: part poses, fixture pose and yaw, task goal list (part → seat), current joint state.
  Output: per-step joint deltas (6, each clipped to ±0.05 rad) + absolute gripper target.
- Phases per placement: pre-grasp → descend → close → lift → transfer → align → insert/place →
  release → retract → wait ≥ 6 steps clear of the part.
- IK: damped least squares on UR10e kinematics (d1 0.1807, a2 −0.6127, a3 −0.57155,
  d4 0.17415, d5 0.11985, d6 0.11655), with the tool stack tool0 · Rz(157.5°) → TCP at
  (0, 0, 0.1314), quat (0.83147, 0, 0, 0.55557) in tool0. Keep TCP speed ≤ 1.2 m/s so the
  judge's 1.5 m/s scaling never triggers and the delta sum stays exact.
- Targets aim at the ideal bands (25% of each tolerance): hole 3 mm axis / 3 mm height / 10°
  tilt; nut 3.5 mm centre / 2 mm height / 10° tilt / 14.77° flat alignment; tray containment.
- Heuristics from the cell research: lying bolt grasped across the shank near the head; insert
  head-up with the tip 5–10 mm into the 45° chamfer and release; nut yaw = fixture yaw + 30°;
  tray drop over (0.594, 0.0825) at nominal. Avoid the wrist_1-into-table IK branch.
- First validated in the pack's MuJoCo engine (rc_engine, privileged poses + exact scoring),
  then run unchanged inside Isaac.
- Task coverage, in order: `bolt_to_tray` (bolt and washer variants) →
  `bolt_and_nut_to_fixture` → hidden-task-like variants using the parts package (other bolts
  into bores M24/M30, nuts into hex M24/M36, washer over hole / on standing bolt, ordered
  multi-part goals).

### isaac/ — the cell in Isaac Lab 3.0

- Versions: Isaac Lab 3.0.0 / Isaac Sim 6.2, image `nvcr.io/nvidia/isaac-lab:3.0.0`
  (`3.0.0-rc1` is the one Modal's example proves). Quaternions are **xyzw** in Isaac Lab 3.0;
  proprio `ee_quat` must be **wxyz** with MuJoCo's `mju_mat2Quat` sign behaviour.
- World: table top z = 0; UR base_link at (0, 0, 0.187), no rotation; fixture nominal
  (0.594, 0.009, 0), yaw −90°.
- Timing: `dt=0.005`, `decimation=10`, `render_interval=10` → 20 Hz control, one render per step.
- Actuator model (port of `tabletop.py` step): clamp each delta to ±0.05, add to target, clip
  target to ±2π (elbow ±2.7925), apply 1.5 m/s scaling; every substep
  `q_cmd += 0.05·(target − q_cmd)`, PD to q_cmd with kp (2000,2000,2000,500,500,500),
  kv (237,232,105,13,11,10), gravity compensation, armature 0.1.
- Gripper: command g → ctrl = 255·(1 − g); proprio = (q_right_driver + 0.8)/0.8; force cap ≈ 46 N
  per pad. Calibrate opening ↔ proprio against rc_engine before data generation.
- Cameras (640×360, principal point centred): wrist on the bracket, fovy 61.1°; left/right fixed
  from `cell.json`, fovy 54.9°. Per-episode side-camera jitter: judge uses ±1.5 cm / ±1.5°; we
  train with ±3–5 cm / ±3°.
- Variation (train wider than `variation/public.json`): part poses and start states, fixture
  ±6 cm / ±35°, lighting/tints, 4 rooms incl. the real-cell scan, 0–4 clutter parts.
- Every frame (current and goal) goes through Pillow JPEG q90, subsampling 0, then decode — the
  judge's pipeline.
- Goal views per episode: same layout/lighting, goal parts teleported to seated poses, arm at
  GOAL_ARM_Q (−0.5729, −1.8367, 1.9775, −1.9350, −1.1251, −0.86259), gripper open, settle 0.4 s,
  render 3 views.
- Success: port `_goal_ok`, `_occupies`, `evaluate` and the 6-step hold verbatim. Keep only
  successful episodes; log failures with reason.

### data/ — dataset contract (shared with the VLA teammate)

LeRobot v3.0 dataset, features **identical** to `w3joe/reality-check-dataset` (revision `v3.0`;
pin the commit SHA):

| key | dtype / shape | meaning |
|---|---|---|
| `observation.state` | float32[7] | 6 joints (rad, API order) + measured gripper opening (0 closed, 1 open) |
| `observation.velocity` | float32[6] | joint velocities, rad/s |
| `action` | float32[7] | **next measured** absolute joints (= state[t+1][:6]) + current gripper target |
| `observation.images.{left,right,wrist}` | video [360,640,3] | h264, yuv420p, fps 20, g=2, crf 18 |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index`, `next.done` | as real | |

- fps 20, `robot_type` `ur12e_robotiq_2f140`; per-frame `task_index` → `meta/tasks.parquet`
  holding the exact instruction phrasing used (one per episode, drawn from the public pools for
  public tasks; generated phrasings in the same style for variants).
- Isaac-only extras (drop when merging with real): `action.target` float32[7] (commanded
  target after the step + gripper), `action.joint_delta` float32[7] (applied delta + gripper).
- Side files: `goals/episode_{idx:06d}/{left,right,wrist}.jpg` (640×360 JPEG), and
  `meta/episodes_extra.jsonl` (source `isaac_expert`/`real`, task id, seed, success, precision,
  steps, instruction, start mode, engine/isaac commit).
- Real-data prep: 90 episodes (not 93); rescale gripper command and measured opening by ÷0.8,
  clip to 1; relabel instructions by sampling the matching public pool (keep originals with
  some probability); drop or down-weight the 14 off-HOME MCAP rollouts; recompute stats.
- Every Isaac episode starts at HOME_Q = (−2.932028, −1.278959, −2.076159, −1.365526, 1.570474,
  0.615173307) with the gripper open.

### modal_app/

- `isaac_smoke` (G1): L40S, image from registry, `ACCEPT_EULA=Y`, `PRIVACY_CONSENT=Y`,
  `OMNI_KIT_ACCEPT_EULA=YES`; writes PNGs to a Volume.
- `datagen_worker(task, seed_range)`: gpu `["L40S","RTX-PRO-6000","L4"]` (never A100/H100/
  H200/B200 — no RT cores), cpu 8–16, memory 32–64 GB, timeout 2–4 h. Boots Kit once, runs many
  env batches, writes shards to a Volume (version 2, one writer per file, periodic commit).
  Fan out with `.starmap()` within the plan's GPU concurrency (Starter: 10).
- `export_lerobot` (CPU): shards → LeRobot v3 → push to the team's HF dataset repo.
- `flux_train`: 8×H100 (FSDP, `torchrun --nproc_per_node 8`), Volume for checkpoints,
  `keep_checkpoints 2`.
- `latency_probe` (G2) and `practice`: run the judged policy image on `RTX-PRO-6000`.
- Secrets: `huggingface` (`HF_TOKEN`, account that accepted the FLUX Kommunity licence).

### flux/ — fine-tune

- Start from `black-forest-labs/flux-3-action-base` (full fine-tune; not the DROID package, not
  LoRA). New `action_modality` `action_ur12e`, `action_dim` 7, `camera_layout` `droid`,
  `camera_keys` [images.wrist, images.left, images.right], `canvas_hw` [544,736],
  `chunk_size` 16 = `n_action_steps`, `fps` 20, `action_parameterization` `joint_relative`,
  `absolute_action_dims` [6], `gripper_flip_dims` [].
- Index: `flux-action index-lerobot ... --action-parameterization joint_relative
  --absolute-action-dims 6 --chunk-size 16` over the merged dataset.
- Schedule: 3000–4000 updates, frozen/trunk-warmup/heads-warmup 200/600/200, global batch 128;
  run a 50-step smoke first and read step time / memory from `metrics.jsonl`.
- Export: `flux-action export-checkpoint --profile ema_0p10 --dtype bfloat16`.
- Goal images are not used in v1 (the droid layout has exactly 3 camera slots).

### submission/ — the policy

- Class form: `manifest.json` `{"contract": "v0", "schema_version": 3, "entry_point":
  "rcpolicy.flux_policy:FluxPolicy"}` (package name must not collide with image packages).
- Vendored `flux_action/` (pure Python, Apache-2.0, keep LICENSE/NOTICE; top-level name must
  stay `flux_action`). Set `F3_NATTEN_BACKEND=flex-fna` before import.
- `load()`: resolve `RC_WEIGHTS_DIR` (default `/weights`); load VAE + text encoder from local
  paths; `FluxActionPolicy.from_pretrained('/weights/policy', ...)`; `prepare_inference`;
  2–3 warmup calls on one dedicated GPU worker thread used for every later call; print timings
  with `flush=True`.
- `act(obs)`: per-episode state keyed by `episode_id` (reset at step 0 / new id); memoise
  (episode_id, step) → identical reply; decode 3 JPEGs to uint8 (1,3,360,640); state =
  joint_pos + [gripper]; instruction text; predict 16 absolute targets; convert with a tracked
  commanded target T (starts at HOME_Q): `d = clip(q̂_k − T, ±0.05)`, clip T + d to ±2π
  (elbow ±2.7925), `T += d`; gripper clipped to [0,1]; return an `action_chunk` of plain
  Python floats, no extra keys inside elements. FLUX predicts absolute commands in dataset
  units (next *measured* joints), which lag the commanded target by ~0.1 s; tune a lead of
  0–2 steps (aim T at q̂_{k+lead}) in practice runs. Re-sync T toward joint_pos only if the
  tracking error grows large (speed scaling or contact).
- HF model repo (public, ungated): `policy/` (bf16 export ≈ 13.9 GB), `video_vae.safetensors`
  (2.5 GB), `text_encoder/` (8.9 GB), `LICENSE.md` (FLUX Kommunity), `NOTICE` (exact BFL
  attribution notice + modification statement). No top-level `.cache/`.

## Work split

- **Claude (this session):** G1–G3, expert, Isaac env, datagen orchestration, FLUX training.
- **Devin (cloud sessions, PRs):** D1 `data/` exporter + real-data prep (against the contract
  above); D2 `submission/` wrapper with a stub model passing `selftest.py`; D3 `modal_app/`
  practice + latency harness.
- **Teammate:** VLA on the shared dataset.

## Timeline

- Sat 12:00–14:00 — G1–G3; expert solves `bolt_to_tray` in MuJoCo.
- Sat 14:00–19:00 — Isaac cell + expert port; datagen at scale; dataset v1 on HF.
- Sat 19:00–Sun 02:00 — FLUX smoke run, then full run; overnight more variant data + run 2.
- Sun 06:00–12:30 — export, practice runs, hourly submissions (best score counts).

## Risks

- Visual gap (Isaac RTX vs judge MuJoCo OpenGL): widened variation, matched JPEG/intrinsics,
  MuJoCo practice gate; contingency: re-render a share of Isaac trajectories in rc_engine.
- Physics gap (contacts, 1–65 g parts, closed-chain gripper): prefer Newton MuJoCo-Warp; measure
  expert success in Isaac vs rc_engine on the same seeds.
- FLUX latency / load time / memory: gate G2; serve without guidance, 1–2 steps.
- Licence: FLUX Kommunity is non-commercial; confirm with organisers that a prize event is fine.
- Modal: GPU concurrency cap (Starter 10) — datagen and 8-GPU training cannot overlap fully;
  credits must be on the active workspace (`yubowang2007`).
- Pack changes during the event: re-check PUBLISHED_FROM before each submission.

## Testing

- FK: HOME_Q → TCP base-frame position [0.5254, −0.0664, 0.3974].
- Unit tests: target tracking + clamping in the wrapper; JPEG round-trip; schema of exported
  dataset vs real `info.json`.
- `python3 scripts/selftest.py --weights DIR` ALL PASS before any submission.
- Expert success rate on the same seeds in rc_engine vs Isaac.
- Practice runner (`--judged --seeds 0-3`) on GPU: load seconds, peak memory, /act seconds per
  repetition, public-task scores.
