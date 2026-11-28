# The challenge, in short

## From the practice kit (`~/Downloads/reality-check-practice`, read 28 Nov)

The kit's own docs are the most detailed source: `contestants/RULES.md`, `SUBMIT.md`, `PRACTICE.md`, `KNOWN-ISSUES.md` and `docs/api.md`. These are the points that change our plan:

- **Real demonstrations:** `w3joe/reality-check-dataset` on Hugging Face. 93 episodes on the real cell, 20 Hz, three 640×360 cameras, LeRobot v3, MIT licence. `observation.state` is 6 joints plus the gripper. `action` is the next *absolute* joint positions, but the API wants *deltas*, so convert.
- **The simulator ships as Python source** (`engine/rc_engine`, MuJoCo). It runs natively on a Mac (`MUJOCO_GL=cgl`), and the code models the part poses and seats directly. So a scripted expert that reads the true state **is possible**.
- **Public tasks:** `bolt_to_tray` (an M30×100 bolt on even seeds, an M33 washer on odd seeds) and `bolt_and_nut_to_fixture` (the M16×50 bolt into its hole and the nut into its hex pocket, in either order).
- **Action:** 6 joint deltas, each **at most ±0.05 rad per step** (larger values are clamped), plus a gripper target from 0 (closed) to 1 (open). Or return a chunk of up to 16 actions.
- **`/act` budget:** the kit says **90 s** cumulative per repetition, but the platform page said 60 s. Plan for 60.
- **Startup:** the policy restarts before each of the 6 tasks, and load plus warmup gets 30 min each time. The whole judged run gets 90 min, including the model download.
- **Image:** Python 3.12, torch 2.14.1, lerobot 0.7.0, transformers 5.22.2, mujoco 4.0.1. No flash-attn (use SDPA). The code repo is limited to 200 MB, 2000 files and 20 MB per file.
- **Failures:** 8 team-caused failures allowed per rolling hour.
- **Decoys:** an extra part or decoy sitting in a goal's seat scores the repetition **0**.
- **Real-arm final:** the fixture sits at its nominal pose. The `real_cell` room in the sim is the final's venue.

Our notes from the organiser's session page (28 Nov 2026). If anything here disagrees with the organisers' page or Discord, theirs is right.

## Task

Control a UR12e arm with a Robotiq 2F-140 gripper so it sorts bolts, nuts and washers and seats them in a fixture: in its tray, its holes and its hex pockets.

**What the policy gets at each step:** a plain-language instruction, a goal image of the finished scene, three camera views (wrist, left, right) and the joint state.
**What it returns:** joint moves plus a gripper command, **20 times a second**.
**Model:** anything (a VLA, a world or action model, a visuomotor policy). The starter kit has a **SmolVLA** example (LeRobot). FLUX (Black Forest Labs) and LeRobot models are suggested starting points.

**Every run changes:** part positions, materials, lighting, room, fixture position and camera poses. The policy has to generalise. There are public tasks to practise on and hidden tasks for scoring, and **the hidden tasks count most**.

**Sim to real:** every team qualifies in simulation. The **top 3** teams by sim score then run on the real arm with 3D-printed parts.

## Scoring

Each repetition gets 60 s in sim (90 s on the real arm).

- **Finished run:** `70 + precision × (5 + 10 × log2(60 / time_s))`, where precision runs from 0 to 1 (how exactly every part is seated).
- **Not finished:** under 15 points, for partial progress.
- **Total:** `(public tasks + 1.5 × hidden tasks) / 8`

Finished runs at 100% precision: 60 s → 75, 30 s → 85, 15 s → 95, 7.5 s → 105.

What this means for us: **finishing at all is worth 70+, partial progress is under 15.** So reliability matters far more than speed. Each halving of the time only adds 10 × precision.

The 8 is just the total weight. There are **6 tasks: 2 public and 4 hidden**, so 2 + 1.5 × 4 = 8. The score is a weighted average per task, and **the hidden tasks are 75% of it**. We can only practise on a quarter of what's scored.

## Submission rules (from the Policy runs page, rules v7)

Team name on the platform: **botanical mews**.

**What we submit:**
- A **public GitHub repo** plus a ref (branch, tag or commit). A branch is pinned to its current commit when we submit.
- A **public, ungated Hugging Face model repo** that holds *all* weights, even unchanged pretrained ones, plus an optional revision. It's downloaded when the run starts, so keep it public and don't delete the pinned commit until results are final.
- A **`manifest.json` at the repo root** that declares the entry point. Every team runs on one pinned runtime image, `rc-policy-v13`, so **a Dockerfile is ignored**. Any dependency must already be in that image or come with our code.

**Run settings:**
- 6 tasks (2 public), 4 repetitions each, 60 s per repetition.
- **`/act` budget: 60 s per repetition.** That is the total time our policy may spend answering action requests in one repetition.
- Largest model allowed: 107.4 GB.

**Cooldown:** 60 minutes, shared by the team. It starts when a run is *accepted*, and **a failed run still uses it** unless the failure message says it wasn't charged. A broken manifest therefore costs an hour, so check everything before pressing submit. (The page also says "No submission cooldown" next to the button. The rules box says 60 min, so plan for 60.)

**Also:**
- 3–4 people per team, lead included. (The 27 Nov participant notice said *exactly* four, so check this with the organisers.)
- Scored on RTX PRO 6000s on Modal.
- Every team member must be approved and checked in. This is checked at the moment we submit.
- Submissions close **29 Nov, 12:30**.

## Schedule (London)

**Sat 28 Nov:** heads-down building from 12:00 to 19:00. The venue closes at 19:00 and we keep going remotely overnight.
**Sun 29 Nov:**
- 09:00 venue reopens
- **12:30 building ends**
- 13:00–15:00 sim evaluation
- 13:00–14:30 qualitative judging (we explain our approach)
- 15:00–16:00 sim-to-real final
- 16:00 awards

## Credits available

Devin (Cognition), OpenAI API, Modal GPUs, Kaedim sim-ready 3D assets, Prolific human data, Hugging Face hosting, FLUX credits for synthetic images. They're claimed on the session's Perks page.
