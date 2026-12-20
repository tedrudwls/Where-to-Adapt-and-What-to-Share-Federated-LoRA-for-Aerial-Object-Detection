#!/usr/bin/env bash
# Run exactly one frozen VisDrone2019-DET IID or alpha=0.1 FL cell.
# Usage: bash scripts/run_visdrone_cell.sh <alpha0.1|iid> <method> <42|43|44>

set -Eeuo pipefail
umask 077

CONDITION="${1:-}"
METHOD="${2:-}"
SEED="${3:-}"

case "$CONDITION" in
    alpha0.1|iid) ;;
    *)
        echo "Usage: $0 <alpha0.1|iid> <full_ft|lora|fedsa_lora|fixed_share_b_lora> <42|43|44>" >&2
        exit 2
        ;;
esac
case "$METHOD" in
    full_ft|lora|fedsa_lora|fixed_share_b_lora) ;;
    *)
        echo "[ERROR] Unsupported method: $METHOD" >&2
        exit 2
        ;;
esac
case "$SEED" in
    42|43|44) ;;
    *)
        echo "[ERROR] Publication replicate seed must be 42, 43, or 44" >&2
        exit 2
        ;;
esac

PROJECT_DIR="${PROJECT_DIR:?supply runtime directory}"
VISDRONE_ROOT="${VISDRONE_ROOT:?supply dataset directory}"
DATA_ROOT="${DATA_ROOT:-${VISDRONE_ROOT}/raw}"
PROTOCOL_ROOT="${PROTOCOL_ROOT:-${VISDRONE_ROOT}/derived/source_clean_fl_v1}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_DIR}/results/visdrone2019_det_source_clean_v1}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/logs/visdrone2019_det_source_clean_v1}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_DIR}/.venv/bin/python3}"
MODEL_WEIGHTS="${MODEL_WEIGHTS:-${PROJECT_DIR}/rtdetr-l.pt}"
CHECK_ONLY="${CHECK_ONLY:-0}"
DEVICE="${DEVICE:-cuda}"

NUM_CLIENTS="3"
BATCH_SIZE="8"
NUM_WORKERS="4"
CLOSE_MOSAIC_EPOCHS="10"

if [[ "$CONDITION" == "alpha0.1" ]]; then
    tag="visdrone2019_det_source_clean_dirichlet_a0.1_c${NUM_CLIENTS}_s${SEED}"
    condition_args=(--partition dirichlet --dirichlet_alpha 0.1)
    condition_name="a0.1"
else
    tag="visdrone2019_det_source_clean_iid_c${NUM_CLIENTS}_s${SEED}"
    # The result normalizes IID alpha to null, while the loader still verifies
    # the alpha=0.1 protocol family that produced this manifest.
    condition_args=(--partition iid --dirichlet_alpha 0.1)
    condition_name="iid"
fi

split_file="${PROTOCOL_ROOT}/manifests/split_${tag}.json"
yolo_root="${PROTOCOL_ROOT}/yolo/${tag}"
dataset_manifest="${PROTOCOL_ROOT}/dataset_manifest.json"

case "$METHOD" in
    full_ft)
        method_tag="full_ft"
        learning_rate="0.0001"
        ;;
    lora)
        method_tag="lora_r8"
        learning_rate="0.0003"
        ;;
    fedsa_lora)
        method_tag="fedsa_lora_r8"
        learning_rate="0.0003"
        ;;
    fixed_share_b_lora)
        method_tag="fixed_share_b_lora_r8"
        learning_rate="0.0003"
        ;;
esac
exp_name="fl_${method_tag}_${condition_name}"
output_dir="${RESULTS_ROOT}/seed_${SEED}"
log_dir="${LOG_ROOT}/seed_${SEED}"
exp_dir="${output_dir}/${exp_name}"
result_file="${exp_dir}/fl_results.json"
log_file="${log_dir}/${exp_name}.log"

if [[ ! -d "$PROJECT_DIR" ]]; then
    echo "[ERROR] PROJECT_DIR does not exist: $PROJECT_DIR" >&2
    exit 1
fi
cd "$PROJECT_DIR"
if [[ ! -f main.py || ! -f data/visdrone.py || \
      ! -f scripts/result_gate.sh || ! -f scripts/result_complete.py ]]; then
    echo "[ERROR] PROJECT_DIR is not the federated project: $PROJECT_DIR" >&2
    exit 1
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[ERROR] Missing virtual-environment Python: $PYTHON_BIN" >&2
    exit 1
fi
if [[ ! -f "$MODEL_WEIGHTS" ]]; then
    echo "[ERROR] Missing pretrained checkpoint: $MODEL_WEIGHTS" >&2
    exit 1
fi
if [[ ! -d "$DATA_ROOT" ]]; then
    echo "[ERROR] Missing official VisDrone raw root: $DATA_ROOT" >&2
    exit 1
fi
for artifact in \
    "$dataset_manifest" "${dataset_manifest}.sha256" \
    "$split_file" "${split_file}.sha256"; do
    if [[ ! -f "$artifact" ]]; then
        echo "[ERROR] Missing frozen VisDrone protocol artifact: $artifact" >&2
        exit 1
    fi
done
for view in full client_0 client_1 client_2; do
    if [[ ! -f "${yolo_root}/${view}/dataset.yaml" ]]; then
        echo "[ERROR] Missing generated VisDrone YOLO view: ${yolo_root}/${view}/dataset.yaml" >&2
        exit 1
    fi
done

source scripts/result_gate.sh
launch_args=(
    --dataset visdrone2019-det
    --data_root "$DATA_ROOT"
    --split_file "$split_file"
    --output_dir "$output_dir"
    --log_dir "$log_dir"
    --exp_name "$exp_name"
    --num_classes 10
    --min_bbox_area 0
    --min_bbox_side 0
    "${condition_args[@]}"
    --partition_seed "$SEED"
    --seed "$SEED"
    --num_clients "$NUM_CLIENTS"
    --mode fl
    --fl_method "$METHOD"
    --fl_rounds 20
    --local_epochs 5
    --lora_rank 8
    --lora_alpha 16
    --lora_dropout 0
    --apply_lora_backbone
    --apply_lora_decoder
    --backbone_min_channels 64
    --batch_size "$BATCH_SIZE"
    --img_size 640
    --num_workers "$NUM_WORKERS"
    --device "$DEVICE"
    --model_name rtdetr-l
    --model_weights "$MODEL_WEIGHTS"
    --lr "$learning_rate"
    --head_lr 0.0001
    --backbone_lr_ratio 0.1
    --weight_decay 0.0001
    --warmup_epochs 5.0
    --min_lr_ratio 0.01
    --grad_clip_norm 0.1
    --close_mosaic_epochs "$CLOSE_MOSAIC_EPOCHS"
    --fedprox_mu 0.0
    --patience 0
    --val_interval 5
    --no-amp
    --reset_optimizer_each_round
    --no-cross_client_eval
    --visualize_interval 0
    --vis_samples 0
)

# Check-only is strictly read-only and never claims a training cell.
if [[ "$CHECK_ONLY" == "1" ]]; then
    if [[ -f "$result_file" ]] && \
       result_matches_cli "$result_file" "${launch_args[@]}"; then
        echo "[PASS] Complete matching VisDrone result: $result_file"
        exit 0
    fi
    echo "[ERROR] Missing or invalid publication result during check-only: $result_file" >&2
    exit 1
fi

# The mkdir claim closes the check-then-launch race for duplicate invocations.
# A stale lock is deliberately not removed automatically after a crash.
lock_root="${RESULTS_ROOT}/.cell_locks/seed_${SEED}"
lock_dir="${lock_root}/${exp_name}.lock"
mkdir -p "$output_dir" "$log_dir" "$lock_root"
if ! mkdir "$lock_dir" 2>/dev/null; then
    echo "[ERROR] This VisDrone cell is already claimed: $lock_dir" >&2
    echo "[STOP] Inspect the running job or stale lock; no files were overwritten." >&2
    exit 1
fi
release_cell_lock() {
    rmdir "$lock_dir" 2>/dev/null || true
}
trap release_cell_lock EXIT

# Re-check only after the atomic claim. Publication-valid cells are reused;
# partial or mismatched directories are never overwritten automatically.
if [[ -f "$result_file" ]]; then
    if result_matches_cli "$result_file" "${launch_args[@]}"; then
        echo "[SKIP] Complete matching VisDrone result: $result_file"
        exit 0
    fi
    echo "[ERROR] Existing result is incomplete, corrupt, or from another protocol: $result_file" >&2
    echo "[STOP] Move the experiment directory aside after inspection; it will not be overwritten." >&2
    exit 1
fi
if [[ -e "$exp_dir" ]]; then
    echo "[ERROR] Partial experiment directory already exists: $exp_dir" >&2
    echo "[STOP] Inspect and move it aside before restarting this cell." >&2
    exit 1
fi
if [[ -e "$log_file" ]]; then
    echo "[ERROR] Orphaned experiment log already exists: $log_file" >&2
    echo "[STOP] Inspect and move it aside before restarting this cell." >&2
    exit 1
fi

# The paired IID/alpha queues share one physical GPU. Serialize Full-FT jobs
# across those queues even after skips or resumes change their relative timing.
echo ">>> VisDrone condition=${CONDITION}, method=${METHOD}, seed=${SEED}"
if [[ "$METHOD" == "full_ft" ]]; then
    if ! command -v flock >/dev/null; then
        echo "[ERROR] Full-FT queue safety requires the util-linux flock command" >&2
        exit 1
    fi
    visible_gpu="${CUDA_VISIBLE_DEVICES:-all}"
    if [[ ! "$visible_gpu" =~ ^[A-Za-z0-9_,.-]+$ ]]; then
        echo "[ERROR] Unsafe CUDA_VISIBLE_DEVICES value for the GPU lock: $visible_gpu" >&2
        exit 1
    fi
    gpu_lock_root="${RESULTS_ROOT}/.gpu_locks"
    if [[ -e "$gpu_lock_root" && ( ! -d "$gpu_lock_root" || -L "$gpu_lock_root" ) ]]; then
        echo "[ERROR] GPU lock root is not a regular directory: $gpu_lock_root" >&2
        exit 1
    fi
    mkdir -p "$gpu_lock_root"
    full_ft_lock="${gpu_lock_root}/full-ft-gpu-${visible_gpu}.lock"
    if [[ -e "$full_ft_lock" && ( ! -f "$full_ft_lock" || -L "$full_ft_lock" ) ]]; then
        echo "[ERROR] GPU lock path is not a regular file: $full_ft_lock" >&2
        exit 1
    fi
    echo "[WAIT] Acquiring exclusive Full-FT GPU lock: $full_ft_lock"
    flock -x "$full_ft_lock" "$PYTHON_BIN" main.py "${launch_args[@]}"
else
    "$PYTHON_BIN" main.py "${launch_args[@]}"
fi

if ! result_matches_cli "$result_file" "${launch_args[@]}"; then
    echo "[ERROR] Newly completed result failed the frozen VisDrone gate: $result_file" >&2
    exit 1
fi
echo "[PASS] Publication-valid VisDrone result: $result_file"
