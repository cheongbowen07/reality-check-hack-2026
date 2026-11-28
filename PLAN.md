# Team plan (4 people)

## The idea in one paragraph

A finished run scores 70+ and an unfinished run scores under 15, so we aim for a policy that **finishes reliably**, not one that is fast. The most dependable route in 24 hours is a common robot-learning recipe:

1. Write a **scripted expert**: a hand-coded controller that is allowed to read the true part and fixture positions from the simulator.
2. Use it to generate **lots of successful demonstrations**, with the same randomisation the scoring uses (lighting, materials, part and fixture positions, camera poses).
3. Train the **SmolVLA starter** (or another LeRobot policy) to copy those demonstrations from camera images alone, since that is all it gets at test time.

More varied data is the best defence against the hidden tasks, which count 1.5×.

If the simulator doesn't let us read the true positions, or doesn't let us generate our own demos, this plan changes. Finding that out is the first job (see "Questions for the 11:00 Q&A").

## Status, Sat 28 Nov

- Starter copied into this repo. `scripts/selftest.py` gives **ALL PASS** with the example weights.
- Sim engine runs natively on the Mac. The example policy runs through the practice runner end to end and scores 0 (expected, since it's a dummy), with `/act` at about 1.5 ms per call.
- Answered from the kit: Q1 (yes, run the sim and generate our own data), Q2 (yes, the true poses are in the engine's Python), Q3 (93 real demos), Q4 (the practice runner is the local scorer).

Run it locally:
```bash
# Terminal 1, simulator (from the kit)
cd ~/Downloads/reality-check-practice/engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine
# Terminal 2, our policy
RC_WEIGHTS_DIR=/tmp/rc-example-weights PYTHONPATH=rc_sdk .venv/bin/python -m rc_sdk --port 8080
# Terminal 3, score it
cd ~/Downloads/reality-check-practice/runner && uv run python -m rc_runner.practice --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 --judged
```

## Should we split up?

Not at the start. For the first ~1.5 hours **all four of us work together** on one thing: getting the starter running and sending one baseline submission. Four people each half-understanding the starter in parallel wastes more time than it saves, and until a submission has gone through we don't know where the real problems are.

After that, split into **two pairs**, not four solo tracks. The work has two halves that rarely touch, and a pair can debug faster than one person while still sharing one laptop's context.

| Pair | Owns | Done when |
|---|---|---|
| **A: Data** | Scripted expert in sim, randomisation, recording demos in LeRobot dataset format | Expert finishes ≥ 80% of public tasks in sim; thousands of episodes recorded |
| **B: Training & submission** | Training on Modal, local eval on public tasks, packaging weights, the hourly submission slot | Each new checkpoint is scored locally and the best one goes into the hourly submission |

On top of their pair work, **one person (lead)** owns:
- The submission checklist: HF repo is public, weights load offline from `/weights`, everyone is approved and checked in
- Talking to the organisers on Discord
- The 13:00 judging story

These are small jobs, but they lose the whole event if nobody owns them.

Swap people between the pairs freely when one half is blocked. The split is about who owns what, not a wall.

## Timeline (London)

**Saturday**
- **11:00–12:00 Q&A and setup.** Ask the questions below. Everyone gets accounts working: platform, Modal, Hugging Face.
- **12:00–13:30 all together.** Run the starter, get the SmolVLA example acting in sim, and **send the baseline submission**. This tests the whole pipeline end to end, including weights loading offline from `/weights`.
- **13:30 split into pairs.**
- **16:00 checkpoint.** Does the scripted expert finish public tasks? If not, fall back: train only on whatever demo data the organisers provide, and spend the effort on augmentation (image randomisation, FLUX synthetic backgrounds).
- **18:30 before leaving.** Start the **big overnight training run** on Modal from the best dataset we have. Agree who watches it overnight (two people in shifts is enough) and how we contact each other.
- **19:00 venue closes.**

**Overnight (remote):** Watch the run. Score checkpoints locally. Use the hourly submission slots on the best checkpoint so far, so a valid score is always on the board.

**Sunday**
- **09:00 back at the venue.** Pick the best checkpoint by **local score on public tasks with fresh randomisation**, not by training loss.
- **11:00 freeze.** No new training. Only bug fixes.
- **12:00 final submission.** Leaves one spare hourly slot before **12:30**, in case it fails.
- **13:00 judging:** the lead explains the approach.

## Submissions are scarce: use them well

We get one submission per hour, so roughly 20 in total. Rules:
- Each submission is a checkpoint that already beat the previous one locally.
- Never let an hour go by without a valid submission on the board once we have one.
- Write down every submission's local score next to its real score. If they disagree, our local eval is wrong and needs fixing before anything else.

## Questions for the 11:00 Q&A

1. Can we run the simulator locally or on Modal ourselves, and generate our own demonstrations?
2. Can a script read the true part and fixture positions in sim (for the scripted expert)?
3. Is there a provided demonstration dataset, and how big is it?
4. Is the public scoring harness available to run locally?
5. Team size: 3–4 or exactly 4?
6. What GPU or time limits apply to inference? Our policy has to keep up with 20 actions per second.
7. Do we need a team-level Hugging Face org, or can a teammate's personal public repo hold the weights?

## Pre-submit checklist (a failed run still costs the hour)

- [ ] `manifest.json` at repo root, entry point matches the starter's example format
- [ ] Code runs with only what's in runtime image `rc-policy-v13`, so no extra pip installs we haven't checked
- [ ] All weights in our own public, ungated HF repo; revision noted
- [ ] GitHub repo is public; submit a **commit hash or tag**, not a moving branch, so we know exactly what ran
- [ ] Inference keeps up with 20 Hz and stays inside the 60 s `/act` budget per repetition
- [ ] All four teammates approved and checked in
- [ ] Logged: commit, HF revision, local score, time sent

## Things that would sink us

- Weights that need internet access at load time. Test loading from `/weights` with networking off early on.
- A teammate not approved or not checked in when we try to submit.
- The final submission sent at 12:25 and failing. Submit at 12:00.
- A policy that's too slow for 20 Hz on the RTX PRO 6000. Time the inference step during the baseline.
