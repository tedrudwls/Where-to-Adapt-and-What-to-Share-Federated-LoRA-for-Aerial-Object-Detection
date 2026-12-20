# Grouped AOD-4 experiment runners

The package contains the 48 Primary runs, 12 decoder-only rank-35 runs, 12 backbone-only rank-10 runs and 12 joint rank-8 LoRA-FAIR runs. Each method or placement uses two group partition conditions, three partition seeds (42–44) and two training seeds (1042–1043). Frozen options and the historical selected checkpoints are recorded in `representative/provenance/new84_recipes.json`. This runner selects the earliest maximum of the fresh run's equal-client validation AP over 20 rounds.

| Study | Execution path | Held-out evaluation during training |
|---|---|---|
| Primary, Decoder, Backbone | Packaged RC1 detector through the grouped UID loader | Validation only |
| LoRA-FAIR | Same detector, original CPU correction after sample-weighted aggregation and before validation | Validation only |

## Validate and train

Start in `reproducibility/access-revision`. Use the Python environment documented in `representative/provenance/server_environment.json` and the RC1 instructions. The original setup used Python 3.9.18, Torch 2.5.1+cu124 and Ultralytics 8.4.126. Full training requires Linux, a CUDA GPU, original AOD-4 Images and the original RT-DETR-L weights.

```bash
PYTHON=python3
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" runners/grouped/run.py list
"$PYTHON" runners/grouped/run.py check
"$PYTHON" -m unittest discover -s runners/grouped/gates/tests -q
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PYTHON" -m unittest discover -s runners/grouped/fair/tests -q

RAW=/path/to/AOD4/Images
WEIGHTS=/path/to/rtdetr-l.pt
WORK=/path/to/new/experiment-work
PHYSICAL_GPU=2
mkdir -p "$WORK"
CUDA_VISIBLE_DEVICES="" "$PYTHON" representative/scripts/prepare_aod4.py build \
  --raw-root "$RAW" --output "$WORK/data_check" --project "$PWD/representative/core"

CELL=fair_ab_r8__group_random_reference__p42__t1042__lora
ARGS=(--work "$WORK" --raw-root "$RAW" --weights "$WEIGHTS")
"$PYTHON" runners/grouped/run.py check "${ARGS[@]}"
"$PYTHON" runners/grouped/run.py plan --run "$CELL" "${ARGS[@]}"
GPU_UUID=$(nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$PYTHON" runners/grouped/run.py train --run "$CELL" "${ARGS[@]}"
"$PYTHON" runners/grouped/run.py verify --run "$CELL" "${ARGS[@]}"
```

Use any name from `list` for `CELL`. Multiple serial runs can use the same work directory. Use `--data-check /path/to/data_check` for views rebuilt in another workspace with the same packaged loader. For parallel training, use separate work and data-check directories to isolate writable Ultralytics caches. The data preparation verifies video groups and original image UIDs. The six checked manifests cover 14,160 training, 4,046 validation and 2,023 test images.

`check` with no data arguments verifies the full 84-row matrix using the actual argument parser in a temporary workspace. It checks all split identities against the published bindings. Adding the paths in `ARGS` checks the pretrained weights and all six materialized split bindings. `train` launches one complete training cell and records its invocation, process status and checked result under `WORK/attempts/CELL`. The log is `WORK/logs/CELL.log`. Results, the run manifest and the selected checkpoint `weights/best_federated.pt` are in `WORK/results/CELL`. The original study-specific completion checks validate the 20-round training and communication histories, optimizer, split, local/global state policy, model capacity, best and last checkpoint checksums and earliest validation maximum. The FAIR check also verifies 66 factor blocks per round, all 1,000 refinement iterations per block and the preserved client states. Use `verify` to run these checks again. A new run can select a different validation round. Use a fresh workspace for a new attempt following an interruption.

## LoRA-FAIR

For FAIR training the worker binds a private copy of the 18,206 training and validation images to the same UIDs and labels. It uses local CPU threads for the 1,000-step correction with seed `training_seed + round`, learning rate 0.01, regularization coefficient 1.0 and epsilon 1e-8. Private views in `WORK/fair-data` are shared by serial FAIR runs. The first build needs disk for the private pixels and hardlink support beneath the workspace. Each job checks the view and writes the settings, per-round correction diagnostics and a completion receipt into its own result directory. A failed training process exits with a nonzero status and preserves the attempt.

The `fair_core.py` correction and `dataset_overlay.py` view implementation retain the collected source bytes. The runtime and hook modules retain the original aggregation and training hooks. The public entry point reconstructs site-specific paths. The dispatcher uses RC1's packaged core, whose config accepts explicit portable inputs. The original and packaged component digests are recorded in `source_bindings.json`. The original comparison refers to jmbian/LoRA-FAIR at commit `6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a`. The detector adaptation uses sample-count weighting, separate fused attention blocks and convolutional kernels. The CPU tests exercise both the numerical correction and the correction/validation/checkpoint order in the production federated loop using synthetic clients.
