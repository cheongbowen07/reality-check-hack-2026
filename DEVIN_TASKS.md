# Devin tasks

Paste one task per Devin session. Each one works on its own branch and opens a PR into `main` for a human to review. **Devin never pushes to `main`** and never touches `manifest.json`, `policy/`, `rc_sdk/` or the Hugging Face submission repo.

**Before starting any of these:** Devin needs the practice kit's engine source (`engine/rc_engine`, MuJoCo) and the runner. They are not in this repo. They live in `~/Downloads/reality-check-practice/` on the team laptop. Give Devin access to them (for example, upload the kit, or a private repo that holds it). `expert/record.py` reads its location from `RC_KIT_ENGINE`.

Shared context for every task (paste it at the top):

> Repo: `krishnanefx/reality-check-hack-2026`. A robotics hackathon: a UR12e arm with a Robotiq 2F-140 gripper sorts bolts, nuts and washers into a fixture (its tray, holes and hex pockets) in a MuJoCo sim. There are 6 scored tasks: 2 public (`bolt_to_tray`, `bolt_and_nut_to_fixture`) and 4 hidden. The hidden ones count 1.5× each. We train SmolVLA on demonstrations from a scripted expert (`expert/scripted.py`) that reads the true poses from the sim. Recording to LeRobot v3 is done by `expert/record.py`. Read `CHALLENGE.md`, `PLAN.md` and `expert/README.md` first. Deadline: submissions close Sun 29 Nov 12:30 London. Small, working, tested changes beat large ones.

---

## Task 1: Extend the expert to new part and destination combinations

**Branch:** `devin/expert-combos`

**Goal:** the hidden tasks are almost certainly new combinations of the same parts (bolts, nuts, washers) and destinations (tray, holes, hex pockets). Make the expert solve as many of them as possible, so we can record demos for them.

**Steps:**
1. Read `rc_engine/tasks/` in the kit and list every task, part type, seat type and goal type the engine defines, including any that aren't used by the public tasks. Write the list into `expert/README.md`.
2. If the engine lets a task be built from a custom list of goals, add a way to define new tasks (for example `expert/tasks.py`): washers into the tray, nuts into the tray, washers onto bolts or into holes if that seat exists, all parts sorted together, and subsets of the fixture task.
3. Make `Expert` in `expert/scripted.py` solve them by reusing the grasps that already exist (the washer inside-grip already exists).
4. Make `scripted.py --task <name>` and `record.py --task <name>` accept the new tasks.

**Done when:** for each new task, `scripted.py --seeds 0-31` prints a success rate, and the README results table lists each one. Don't make the existing tasks worse: `bolt_to_tray` must stay at least 93/96 and `bolt_and_nut_to_fixture` at least 74/96 on seeds 0–95.

---

## Task 2: Vary the wording of the instructions

**Branch:** `devin/instruction-variants`

**Goal:** stop the policy memorising two sentences. Every recorded episode should carry one of many wordings of its instruction.

**Steps:**
1. Find where the engine builds the plain-language instruction for each task, and copy its style.
2. Add `expert/instructions.py` with a function `instruction(task_name, goals, rng) -> str`. It should give at least 15 different wordings per task, built from templates over the part names, counts and destinations. Fully offline, with no API calls.
3. In `record.py`, store the chosen instruction as the LeRobot `task` string of each episode, seeded so the results can be reproduced.

**Done when:** a unit test (`expert/test_instructions.py`, pytest) checks that every task gets at least 15 different strings, that each one names the right parts, and that output is the same for the same seed.

---

## Task 3: Generate demos on many Modal machines at once

**Branch:** `devin/modal-datagen`

**Goal:** generate thousands of successful episodes in minutes instead of hours.

**Steps:**
1. Add `scripts/modal_datagen.py`, modelled on `scripts/modal_smoke_test.py`. Build an image with MuJoCo, the kit engine and lerobot. Use `MUJOCO_GL=egl` on GPU machines or `osmesa` on CPU machines; check which one renders correctly.
2. Spread out the seeds: one call per block of about 20 seeds, each running `expert/record.py` logic into its own folder on a Modal Volume.
3. Combine the blocks into one LeRobot v3 dataset and push it to a **private** Hugging Face dataset repo named in an argument. Read the token from a Modal Secret, never from code.
4. Arguments: `--tasks`, `--seeds`, `--hf-repo`, `--workers`. Print the success rate per task and the total cost estimate.
5. Spending limit: refuse to run more than 64 workers unless `--yes-big` is passed.

**Done when:** a 64-seed run over both public tasks finishes on Modal, and the combined dataset loads with `LeRobotDataset(repo_id)` and plays back frames for all 3 cameras.

---

## Task 4: Score each model version on Modal

**Branch:** `devin/modal-eval`

**Goal:** score a model version on many seeds at once, so the team can pick the best one before each hourly submission slot.

**Steps:**
1. Add `scripts/modal_eval.py`. It takes `--hf-model <repo>@<revision>`, `--tasks`, `--seeds` and `--workers`.
2. In each call, start the engine (`python -m rc_engine`) and our policy server (`python -m rc_sdk`, with `RC_WEIGHTS_DIR` set to the downloaded snapshot) in the same container. Then run `rc_runner.practice --judged` against them for its block of seeds.
3. Collect the scores per task and seed, plus the time spent answering action requests. Write a summary table (Markdown) and a CSV to a Modal Volume and print the table.
4. Warn if any run used more than 50 s of answer time (the cap is 60 s per run) or if any `/act` call took more than 50 ms.

**Done when:** running it on the example weights (`scripts/make_example_weights.py`) over 8 seeds × 2 public tasks completes and prints a table. The dummy model scores about 0, which is expected.
