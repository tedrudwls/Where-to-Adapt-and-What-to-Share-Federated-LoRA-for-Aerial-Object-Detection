#!/usr/bin/env bash
# Check the extracted candidate and rebuild the AOD-4 input in a fresh CPU workspace.
set -Eeuo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
PACKAGE=$(cd "$(dirname "$0")/.." && pwd -P)
: "${PYTHON_BIN:?set PYTHON_BIN}" "${RAW_ROOT:?set RAW_ROOT}" "${MODEL_WEIGHTS:?set MODEL_WEIGHTS}" "${WORK:?set WORK}"
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd -P)
cd "$PACKAGE"
exec > >(tee "$WORK/check_candidate.log") 2>&1
trap 'RC=$?; printf "cpu_preflight_exit=%d\n" "$RC" > "$WORK/cpu_exit.txt"' EXIT
export YOLO_CONFIG_DIR="$WORK/ultralytics_settings" MPLCONFIGDIR="$WORK/matplotlib" YOLO_AUTOINSTALL=False
sha256sum -c --quiet SHA256SUMS
printf '[PASS] Candidate file checksums\n'
"$PYTHON_BIN" scripts/verify_tables.py --output "$WORK/rebuilt_summary.csv"
"$PYTHON_BIN" scripts/prepare_aod4.py build --raw-root "$RAW_ROOT" --output "$WORK/data_check" --project "$PACKAGE/core"
ARGS=(--work "$WORK" --raw-root "$RAW_ROOT" --weights "$MODEL_WEIGHTS")
"$PYTHON_BIN" representative/run.py plan "${ARGS[@]}" > "$WORK/training_plan.txt"
"$PYTHON_BIN" representative/run.py check "${ARGS[@]}" > "$WORK/representative_inputs.json"
"$PYTHON_BIN" - "$WORK" "$PACKAGE" <<'PY'
import hashlib,json,pathlib,sys
work,package=map(pathlib.Path,sys.argv[1:])
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
data=json.loads((work/'data_check/portable_data_receipt.json').read_text())
assert data['status']=='pass' and len(data['manifests'])==6
record={'issue':'R2-04','status':'pass_cpu_candidate_inputs','ready_for':'one fresh Joint AB r8 training run',
        'gpu_training_performed':False,'test_scoring_performed':False,
        'release_ledger_sha256':sha(package/'SHA256SUMS'),'table_rows':14,
        'rebuilt_summary_sha256':sha(work/'rebuilt_summary.csv'),
        'data_receipt_sha256':sha(work/'data_check/portable_data_receipt.json'),
        'verified_partitions':len(data['manifests']),
        'training_inputs':json.loads((work/'representative_inputs.json').read_text())}
(work/'preflight_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print('[PASS] CPU candidate preflight. Receipt:', work/'preflight_receipt.json')
PY
