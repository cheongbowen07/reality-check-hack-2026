# VLA training (SmolVLA and pi0.5)

Fine-tune `lerobot/smolvla_base` (default) or `lerobot/pi05_base` on the Reality Check data
(real dataset, optionally plus our simulated demos), package the weights, and serve them
through `policy/smolvla_policy.py` or `policy/pi05_policy.py`.

## Files

| File | What it does |
|---|---|
| `training/train_vla.py` | `lerobot-train` with our per-model defaults (`--rc_model=smolvla\|pi05`) and dataset fixes |
| `training/train_smolvla.py` | Old entry point, same as `train_vla.py --rc_model=smolvla` |
| `training/rc_dataset.py` | Remaps the real dataset's 3 task labels to public instruction sentences (all other task strings, e.g. sim ones, are kept); fixes the J6 +2π offset; recomputes state/action stats (incl. quantiles) over all frames |
| `training/rc_merge.py` | For `--sim`: merges real + sim-only datasets into one (lerobot-train trains on one dataset), or uses a `...-with-real` dataset as is |
| `training/modal_train.py` | Runs training on a Modal H100; `::package` packages a checkpoint on Modal, runs the self-test and a latency benchmark, optionally uploads |
| `scripts/train_on_modal.py` | Cross-platform launcher for all of the above |
| `scripts/package_weights.py` | Turns a checkpoint (either model) into the `/weights` layout and uploads it to Hugging Face |
| `policy/smolvla_policy.py`, `policy/pi05_policy.py` | The policies the judges run: absolute joint targets -> clamped joint deltas, 16 per call. The pi05 one reuses the SmolVLA class's `act()` |

Commands below use `python`; on Stanley's WSL box that is `~/.venvs/rc-modal/bin/python`.

## 1. Train on Modal

```sh
python scripts/train_on_modal.py --job-name smolvla-v1                       # SmolVLA, real data
python scripts/train_on_modal.py --job-name pi05-v1 --model pi05             # pi0.5, real data
python scripts/train_on_modal.py --job-name smolvla-sim1 --sim --sim-path datasets/sim-v1
python scripts/train_on_modal.py --job-name pi05-sim1 --model pi05 --sim --sim-path datasets/sim-v1
```

Submits the job detached; it keeps running on Modal (app `rc-smolvla`). Each run needs a new
`--job-name`. Pass any `lerobot-train` flag with `--extra "..."`.

| | SmolVLA | pi0.5 |
|---|---|---|
| Base | `lerobot/smolvla_base` (`--policy.path`) | `lerobot/pi05_base` (`--policy.type=pi05 --policy.pretrained_path`) |
| Defaults | 20,000 steps, batch 32, save every 5,000 | 6,000 steps, batch 32, save every 1,500; bf16, gradient checkpointing |
| H100 speed (measured) | ~0.36 s/step, 10.5 GB | ~2.44 s/step, 45 GB -> 6,000 steps ~ 4 h |

If a job shows `Tasks 0` in `python -m modal app list` and prints no logs, it is queued for a
GPU: on 28 Nov a job queued while the datagen app held 10 GPU containers in the workspace.

Override with `--steps`, `--batch-size`, `--save-freq`. pi0.5's LR schedule (warmup 1,000,
cosine decay over 30,000) is scaled down to `--steps` automatically.

**Sim data (`--sim`).** Mounts the Modal volume `rc-sim-data` (`--sim-volume` to change) and
trains on the dataset at `--sim-path` in it (see what exists with
`python -m modal volume ls rc-sim-data datasets`):
- a sim-only dataset (e.g. `datasets/sim-v1`, or several comma-separated) is merged with
  `w3joe/reality-check-dataset@v3.0` first, with lerobot's own `merge_datasets` (no
  re-encoding). The merge is cached in `rc-smolvla-runs` under `_datasets/real-sim-<hash>/`, so
  the next run on the same data starts at once;
- a dataset that already contains the real data is used as is (`with_real: true` in its
  `datagen_summary.json`; without that file: name ends in `-with-real` or it holds the real task
  labels). Note `datasets/smoke-real` is sim-only (`with_real: false`), so it gets merged.

The sim features must equal the real ones (state 7, velocity 6, action 7, the three 360x640
videos, fps 20, robot_type `ur12e_robotiq_2f140`); otherwise the merge stops and lists every
difference. Sampling is uniform over frames, so the sim/real mix follows the frame counts.

Check the remote log once (`python -m modal app logs <app-id> --since 1h --tail 5000`): the three
real labels map to sentences, other tasks print `(kept as is)`, and
`[rc_dataset] recomputed state/action stats over N frames` shows the combined frame count.

## 2. Package (and upload) on Modal: recommended, especially for pi0.5

```sh
python scripts/train_on_modal.py --package pi05-sim1 --step last
python scripts/train_on_modal.py --package pi05-sim1 --step last --upload YOUR_ORG/rc-pi05
```

Builds the `/weights` folder on the volume (`<job>/weights/<step>/`), runs
`scripts/selftest.py` on it offline (must end with `ALL PASS`), then times 20 `act()` calls and
prints load time, latency, peak RAM/GPU memory. `--upload` (only after ALL PASS) needs a Modal
secret once: `python -m modal secret create huggingface HF_TOKEN=hf_...` (write token). It
prints the commit SHA to submit as the model revision. This avoids pulling a 7 GB pi0.5
checkpoint down to a laptop and pushing it up again.

## 2b. Or download and package locally

```sh
python scripts/train_on_modal.py --list --download smolvla-v1      # see which steps exist
python scripts/train_on_modal.py --download smolvla-v1 --step 020000
pip install -U huggingface_hub && hf auth login
python scripts/package_weights.py ckpt/smolvla-v1 weights_out/smolvla-v1 --upload YOUR_ORG/rc-smolvla
```

`package_weights.py` reads the model type from the checkpoint. Layouts:
- SmolVLA: `policy/` + `smolvlm/` (SmolVLM2 config/tokenizer files) + README.
- pi0.5: `policy/` + `paligemma_tokenizer/` + `licenses/` (Gemma Terms of Use, Prohibited Use
  Policy) + `NOTICE` + README with `license: gemma`. The Gemma terms require those files.

Both rewrite the saved preprocessor's `tokenizer_name` to the `/weights/...` folder, so nothing
loads a hub id at run time.

## 3. Switch the entry point and test

`manifest.json`:

```json
{"contract": "v0", "schema_version": 3, "entry_point": "policy.smolvla_policy:RCSmolVLAPolicy"}
{"contract": "v0", "schema_version": 3, "entry_point": "policy.pi05_policy:RCPi05Policy"}
```

Then `python3 scripts/selftest.py --weights <weights folder>` (must end with ALL PASS; the
`--package` step already ran it on Modal) and a practice run on the public tasks (see
`pack/reality-check-practice/contestants/PRACTICE.md`).

## pi0.5 notes

- Tokenizer: `google/paligemma-3b-pt-224` is gated, so training and packaging take its five
  tokenizer files from the ungated Gemma-licensed mirror `leo009/paligemma-3b-pt-224`, pinned
  to commit `39996beb`. Verified identical: `tokenizer.model` has the same sha256 as Google's
  public `gs://big_vision/paligemma_tokenizer.model`, and the config/special-token files have
  the same git blob ids as the google repo.
- Licence: `lerobot/pi05_base` is published by LeRobot as public, ungated, `license: gemma`.
  The Gemma Terms of Use (section 3.1) allow redistribution if the use restrictions are passed
  on, recipients get a copy of the terms, modified files are marked, and a NOTICE file ships.
  `package_weights.py` adds all of that.
- Inference: `RC_CHUNK` (1-16, default 16) sets the actions per call, as for SmolVLA.
- Measured with `--package` on an H100 (200-step smoke checkpoints): pi0.5 loads in ~9 s
  (the model is built on the GPU; `RC_INIT_ON_GPU=0` builds it on CPU instead: 91 s, 21 GB RAM),
  150-190 ms per 16-action call (~12-15 s of the 90 s `/act` budget per episode), peak 14.6 GB RAM
  + 17.7 GB GPU, 9.4 GB snapshot. SmolVLA: 11 s load, 184 ms per call, 6.5 GB RAM + 1.3 GB GPU,
  0.9 GB snapshot. Expect the judge's RTX PRO 6000 to be up to ~2x slower per call than an H100.

## Known limitations

- The real dataset's `bolt_to_tray` episodes include washers and small parts but all get "bolt"
  instructions (the dataset does not say which part).
- The commanded-target tracking is exact unless the simulator scales a step down for the
  1.5 m/s speed limit ("tcp_speed" on the results page).
