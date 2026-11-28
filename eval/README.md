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

Each L40S worker downloads the pinned snapshot and runs its task's repetitions
sequentially. The bundle's engine and judged runner run in-process with CPU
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

The validation runs the original planner in the shared judged repetition loop
on the public profile at seed 0, then compares its outcome, steps and rounded
score to `datagen/mujoco_record.py --action target` on the same engine. The full
diagnostic results and the estimates are saved to the
`rc-eval` Modal volume. The reported cost estimates measured worker time at
Modal's posted L40S, requested CPU and memory rates (not image builds or queues).

To enable 20-minute grading, deploy the same private Modal app with a model
repo set at deploy time. It resolves the repo's current revision for each run
unless you also set `RC_EVAL_SCHEDULE_REVISION` to pin one commit. Stop the Modal
app to disable the recurring GPU runs.

```sh
RC_EVAL_SCHEDULE_MODEL=your-org/your-checkpoint modal deploy eval/modal_eval_pi05.py
```
