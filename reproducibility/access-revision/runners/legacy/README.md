# Historical AOD-4 training and checkpoint evaluation

Run the following commands from the access-revision candidate directory containing `runners/` and `splits/`. Use the Python environment in `core/requirements.txt`. The historical runtime used Python 3.9 and Torch 2.5.1 with CUDA 12.4. Supply the licensed AOD-4 v6 raw images and annotations, arranged as `Images/{train,val,test}/_annotations.coco.json` with the corresponding images in each directory, and the original external RT-DETR-L weight. The runner verifies its SHA-256 and the raw data. It materializes private client and pooled views under a writable work directory on a filesystem supporting symbolic links.

| Family | Cells | Actual action |
| --- | ---: | --- |
| Historical | 96 | Per seed, run 6 solo, 2 centralized and 24 federated configurations. The 96 archived run manifests supply model placement, learning rates, ranks, seeds, MIA flags, evaluation intervals and other CLI arguments. |
| FedProx pilot | 12 | Train four methods with three candidate μ values each on seed 42. Persist validation results and a validation-selected checkpoint. |
| FedProx selected | 12 | Verify the full 12-candidate validation receipt. Evaluate the selected seed-42 pilot by restoring it. Train seeds 43 and 44 at the selected μ, then evaluate. |
| Source-filtered | 12 | Restore the published or original validation-selected α=0.4 models. Evaluate all three endpoints on the 2,241-image common test and on the 2,036 retained images. |

### Check, plan and run

```bash
RUNNER=runners/legacy/run.py
WORK=/scratch/aod4-reproduction
RAW=/datasets/AOD4/Images
BASE=/models/rtdetr-l.pt
COMMON=(--candidate "$PWD" --work "$WORK" --data-root "$RAW" --weights "$BASE")
python "$RUNNER" list
python "$RUNNER" check --candidate "$PWD"
python "$RUNNER" plan historical/seed_42/fl_lora_r8_a0.4 "${COMMON[@]}"
python "$RUNNER" smoke historical/seed_42/fl_lora_r8_a0.4 "${COMMON[@]}" --device cpu
python "$RUNNER" run historical/seed_42/fl_lora_r8_a0.4 "${COMMON[@]}" --device cuda:0
```

`check` verifies source projections, all nine public split SHA-256 values and 120 training or post-selection command lines against the real argument parser. Its score coverage is zero. `smoke` constructs one real data view, invokes the model preflight, and runs one labeled forward/backward batch. `run` invokes the training or evaluation code. Each data view is built once per split and work directory from the checked raw images, annotations and frozen membership. The dataset root and generated-tree hash change on relocation because the historical hash includes physical symlink targets and absolute YAML roots. The prepared manifest keeps all other fields; its receipt records the historical, public and local manifest digests. A new work directory is required when switching raw data roots.

### FedProx selection and paired summaries

```bash
set -e
for id in $(python "$RUNNER" list | grep '^fedprox-pilot/'); do
    python "$RUNNER" run "$id" "${COMMON[@]}" --device cuda:0
done
SELECT="$WORK/selection.json"
python runners/legacy/core/scripts/select_fedprox_mu.py \
    --results-root "$WORK/results/fedprox" --output "$SELECT"
for id in $(python "$RUNNER" list | grep '^fedprox-selected/'); do
    python "$RUNNER" run "$id" "${COMMON[@]}" --selection "$SELECT" --device cuda:0
done
# After running the matching 12 historical α=0.1 baselines in this work directory
python runners/legacy/core/scripts/summarize_fedprox_a01.py \
    --fedavg-root "$WORK/results/historical" --fedprox-root "$WORK/results/fedprox" \
    --selection-receipt "$SELECT" --output-dir "$WORK/summary"
```

Selection uses the equal-client validation AP of the chosen round, with exact ties resolved by the smaller μ. The archived μ values are 0.001 for FT and B, and 0.01 for AB and A. If a freshly reproduced pilot selects a different value, the selected-study launcher reports the discrepancy. Seed-42 post-selection evaluation uses the pilot’s result directory. Use a fresh external work directory for an independent repetition.

### Source-filtered evaluation

Obtain the twelve weights from the repository’s [paper-core checkpoint release](https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection/releases/tag/paper-core-checkpoints-v1.0.0). The released serialization has its own byte identity. The runner accepts either its published digest or the recorded historical digest for the specific cell. The model restoration validates the selected round, membership binding, frozen base, parameter compatibility and each local client factor.

```bash
CHECKPOINTS=/models/paper-core-checkpoints/checkpoints
for id in $(python "$RUNNER" list | grep '^source-filtered/'); do
    name=${id#source-filtered/}
    ckpt="$CHECKPOINTS/${name/\//__}__best_federated.pt"
    python "$RUNNER" run "$id" "${COMMON[@]}" --device cuda:0 --checkpoint "$ckpt"
done
```

The score file for each cell is `$WORK/results/source-filtered/seed_*/<method>/replay.json`. It contains raw and filtered AP, AP50 and AP75 on a 0–1 scale, endpoint and class metrics, and maximum disagreement with the archived results. The tolerance is 0.000001. The exact membership digest covers the 205 exclusions and 2,036 retained images. The historical rule groups pre-Roboflow filenames and exact image hashes. The video-grouped retraining study has its own loader and protocol.

### Provenance

`core_sources.json` maps each bundled core Python file to the SHA-256 of the archived server source and the packaged version. Two installation-specific data path strings were made portable. The server inventory records the captured core; it does not assign an original Git commit to every historical training invocation. The run catalog links the published arguments to original run manifests and validation results. Public SHA identities describe metadata and selected checkpoints. A real model score requires the raw inputs and compatible runtime.
