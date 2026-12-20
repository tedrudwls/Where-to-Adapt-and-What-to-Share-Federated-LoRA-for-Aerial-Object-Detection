# Reproduce the representative AOD-4 training run

The recipe uses Joint FedLoRA-AB on the video-derived AOD-4 group-random reference, partition seed 42 and training seed 1042. All three clients participate for 20 rounds and train five local epochs per round. Backbone and decoder both use rank 8 and alpha 16. Training records equal-client validation AP every round and selects the earliest maximum.

Use a new workspace outside the extracted package and the raw image directory. Install the declared Python and CUDA environment. Set `RAW` to the original AOD-4 Images directory with its `train`, `val` and `test` annotations and images, and `WEIGHTS` to the pretrained RT-DETR-L weights. Set `PHYSICAL_GPU` to the desired GPU. Run these commands from the extracted package root in Bash.

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
PYTHON=python3
RAW=/path/to/AOD4/Images
WEIGHTS=/path/to/rtdetr-l.pt
WORK=/path/to/new/representative-work
PHYSICAL_GPU=2

sha256sum -c SHA256SUMS
"$PYTHON" scripts/prepare_aod4.py check
mkdir -p "$WORK"
CUDA_VISIBLE_DEVICES="" "$PYTHON" scripts/prepare_aod4.py build \
  --raw-root "$RAW" --output "$WORK/data_check" --project "$PWD/core"
ARGS=(--work "$WORK" --raw-root "$RAW" --weights "$WEIGHTS")
"$PYTHON" representative/run.py plan "${ARGS[@]}"
"$PYTHON" representative/run.py check "${ARGS[@]}"
```

Start training after input verification. To address a physical GPU unambiguously when CUDA and the driver enumerate devices in different orders, resolve its UUID first.

```bash
GPU_UUID=$(nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$PYTHON" representative/run.py train "${ARGS[@]}"
"$PYTHON" representative/run.py verify "${ARGS[@]}"
```

Training writes the cell under `$WORK/results/group_random_reference__p42__t1042__lora` and its logs under `$WORK/logs`. The receipt in `$WORK/training_attempt/training_receipt.json` records the new selected round, checkpoint identity and runtime. Use the held-out test evaluator on that checkpoint to complete the representative replay.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$PYTHON" representative/representative_eval.py \
  --run-dir "$WORK/results/group_random_reference__p42__t1042__lora" \
  --output "$WORK/final_test"
```

The historical checkpoint identity and round are available for comparison in `representative/recipe.json`. The recorded launch options and file content establish the connection to that run. For the new execution, report its measured metrics and selected round. Record the released package version and the observed runtime with the new results.
