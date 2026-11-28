# pi0.5 score estimator

Install the Modal CLI (Python 3.11+), authenticate to the Modal workspace, and
unzip participant bundle `a4979fcf` into `reality-check-practice-a4979fcf/` next
to the repo, or set `RC_PRACTICE_PACK` to the directory containing its
`PUBLISHED_FROM`, `engine/`, and `runner/`. The workspace needs an
`hf-token` Modal secret with the key `HF_TOKEN`. Set the same environment
variable locally when resolving a private model's revision.

```sh
modal run eval/modal_eval_pi05.py::validate_planner
modal run eval/modal_eval_pi05.py --model cheongbowen07/pi05-rc-stock --reps 1
modal run eval/modal_eval_pi05.py --model cheongbowen07/pi05-rc-stock
```

`--revision` pins a Hugging Face commit, and `--tasks` accepts a comma-separated
list of public or planner-variant task IDs. Omitting `--tasks` runs both public
tasks and every planner variant. Omitting `--reps` uses 4 public and 2 proxy
repetitions, starting at seed 20000 per task. Only a complete task set yields
an overall estimate; the JSON and table still report every selected task.
The stock model is untrained; the datagen branch's optional `noisy` plan also
starts at 20000, so check that an evaluated fine-tune did not train on those
seeds before treating results as held out.

Each A10G or L40S Hugging Face worker downloads the pinned snapshot and runs
its task's repetitions sequentially. The bundle's engine and judged runner run in-process with CPU
MuJoCo rendering. An engine protective stop ends the repetition and discards
the rest of the chunk. The JSON records the engine's exact stop limit, value
and step; both the JSON and table break down end reasons and stop limits. The
timer covers policy `act()`, not HTTP transport, which
is absent here. The bundle does not ship the private judged variation profile;
the default is the team's `wide` profile from the datagen recorder. If an
authorized local task pack exposing `profiles/eval.json` is available, set
`RC_EVAL_TASK_PACK` to that directory to run one `eval` repetition per task and
the rest `public`. The first repetition uses `eval`; the secret judged assignment
is not known. No submissions are made.

The validation runs the updated planner (`4c7e8a7`) in the shared judged
repetition loop on both public tasks at seeds 0–3, then compares the
`bolt_to_tray` seed 0 outcome, steps and rounded score to
`datagen/mujoco_record.py --action target` on the same engine. The full
diagnostic results and the estimates are saved to the
`rc-eval` Modal volume. The reported cost uses measured worker time and the
assigned GPU, CPU and memory rates (not image builds or queues). The report
separates worker startup/queue, model loading, and repetition wall time.

The TCP-force column counts repetitions whose peak force exceeded 150 N,
using the same engine measurement as official practice. The JSON records
each repetition's peak in newtons. To reproduce official venue practice, use
`--room real_cell`; it uses public variation with the venue room override.
Without that flag these are notices on the graded scenes, not a real-cell
measurement. The default scoring profiles are unchanged.

To grade a training checkpoint without Hugging Face, pass `--ckpt` instead of
`--model`. The GPU workers mount `rc-train` read-only and load that directory
without copying its weights to Hugging Face. Checkpoint grades use the
`b72a14a` guarded adapter, as do Hugging Face model grades with `--guard`.
The results record the checkpoint path and whether the guard was used. For example:

```sh
modal run eval/modal_eval_pi05.py --ckpt rc-train:/ckpt/runs/pi05-smoke3/checkpoints/000050/pretrained_model
```

Checkpoint grades run one worker per repetition, with H100 preferred and
L40S fallback. Each worker keeps CPU MuJoCo rendering and uses 16 CPU threads.
Pass `--sequential` to use one worker per task instead. To prioritize the
eight public repetitions, pass `--tasks bolt_to_tray,bolt_and_nut_to_fixture`
without changing the repetition counts. This prints the public mean, not
the full estimator score.

To publish a fine-tuned checkpoint from Modal, pass its same path to
`publish_checkpoint`. It creates `cheongbowen07/pi05-rc-ft1` privately if
absent, and logs and saves the immutable Hugging Face commit SHA.

```sh
modal run eval/modal_eval_pi05.py::publish_checkpoint \
  --ckpt rc-train:/ckpt/runs/your-training-job/checkpoints/001000/pretrained_model
```

Use `--job` to grade the newest completed numeric checkpoint not yet graded
for a training job. It looks under `/ckpt/<job>/checkpoints` and the current
trainer's `/ckpt/runs/<job>/checkpoints`. It prints `nothing new` if all
visible checkpoints already have a full result in `rc-eval`. Partial runs
with `--tasks` or `--reps` do not count. To run the same check every 20 minutes,
deploy the private Modal app with `RC_EVAL_SCHEDULE_JOB`. Each tick skips when
the previous scheduled grade is still running. Stop the app to disable it.

```sh
modal run eval/modal_eval_pi05.py --job your-training-job
RC_EVAL_SCHEDULE_JOB=your-training-job modal deploy eval/modal_eval_pi05.py
```
