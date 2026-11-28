# The challenge, in short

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

## Submission rules

- 3–4 people per team, lead included. (The 27 Nov participant notice said *exactly* four, so check this with the organisers.)
- 1 submission per team per hour. Scored on RTX PRO 6000s on Modal.
- Weights go in **one public Hugging Face repo**. They're loaded from `/weights` with no internet access.
- Every team member must be approved and checked in before we can submit.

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
