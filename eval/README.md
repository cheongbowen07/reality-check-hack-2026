# pi0.5 score estimator

Install the Modal CLI (Python 3.11+), authenticate to the Modal workspace, and
unzip the participant bundle next to the repo, or set `RC_PRACTICE_PACK` to the
directory containing its `engine/` and `runner/`. The workspace needs an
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
MuJoCo rendering. The timer covers policy `act()`, not HTTP transport, which
is absent here. The bundle does not ship the private judged variation profile;
the default is the team's `wide` profile from the datagen recorder. If an
authorized local task pack exposing `profiles/eval.json` is available, set
`RC_EVAL_TASK_PACK` to that directory to run one `eval` repetition per task and
the rest `public`. The first repetition uses `eval`; the secret judged assignment
is not known. No submissions are made.

The validation runs the original planner in the shared judged repetition loop
on the public profile at seed 0, then runs the same direct planner rollout used
by `datagen/mujoco_record.py --action target`. Both scores must round to 106.95;
the recording mode changes the stored training label, not the action stepped
in MuJoCo. The full diagnostic results and the estimates are saved to the
`rc-eval` Modal volume. The reported cost estimates measured worker time at
Modal's posted L40S, requested CPU and memory rates (not image builds or queues).
