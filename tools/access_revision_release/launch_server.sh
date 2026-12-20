#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

: "${PROJECT:?Set PROJECT to the experiment project}"
: "${PREP_COMMIT:?Set the pinned preparation commit}"
: "${RELEASE_COMMIT:?Set the pinned release commit}"
PHYSICAL_GPU=${PHYSICAL_GPU:-2}
VERIFY_ONLY=${VERIFY_ONLY:-0}
[[ $PREP_COMMIT =~ ^[0-9a-f]{40}$ && $RELEASE_COMMIT =~ ^[0-9a-f]{40}$ ]]
[[ $PHYSICAL_GPU =~ ^[0-9]+$ && $VERIFY_ONLY =~ ^[01]$ ]]
PY="$PROJECT/.venv/bin/python3"
REVIEW="$PROJECT/review_evidence"
ZIP="$REVIEW/r204-integrated-runners-v1.zip"
WORK="$REVIEW/access_revision_v1_public_release"
URL="https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection.git"
TAG=access-revision-v1.0.0
mkdir -p -- "$WORK"
exec 9>"$WORK/launcher.lock"
if ! flock -n 9; then
  echo "A publication or verification is running. Log: $WORK/worker.log"
  exit 0
fi

test -x "$PY"
test -s "$PROJECT/rtdetr-l.pt"
test -d "$REVIEW/aod4_video_loader_check.f1OYTm"
nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=index,name,memory.free --format=csv,noheader
if [[ $VERIFY_ONLY == 0 ]]; then
  test -s "$ZIP"
  test -d "$REVIEW/r204_weight_candidates.K9E39B"
fi

RUN=$(mktemp -d "$WORK/run.XXXXXX")
SRC="$RUN/preparation"
git init -q "$SRC"
GIT_TERMINAL_PROMPT=0 git -C "$SRC" -c credential.helper= fetch --quiet --depth=1 "$URL" "$PREP_COMMIT"
git -C "$SRC" checkout -q --detach FETCH_HEAD
[[ $(git -C "$SRC" rev-parse HEAD) == "$PREP_COMMIT" ]]
TOOLS="$SRC/tools/access_revision_release"
cmp -- "$0" "$TOOLS/launch_server.sh"

if [[ $VERIFY_ONLY == 0 ]]; then
  if [[ -z ${GH_TOKEN:-} ]]; then
    GH_TOKEN=${GITHUB_TOKEN:-}
    if [[ -z $GH_TOKEN ]] && command -v gh >/dev/null; then
      GH_TOKEN=$(gh auth token --hostname github.com 2>/dev/null || true)
    fi
    if [[ -z $GH_TOKEN ]]; then
      printf 'GitHub token with repository Contents write access (hidden): ' >/dev/tty
      IFS= read -rs GH_TOKEN </dev/tty
      printf '\n' >/dev/tty
    fi
    [[ -n $GH_TOKEN ]]
  fi
  export GH_TOKEN
else
  unset GH_TOKEN
fi
unset GITHUB_TOKEN
export PROJECT REVIEW WORK SRC TOOLS TAG RUN PY PHYSICAL_GPU PREP_COMMIT RELEASE_COMMIT ZIP VERIFY_ONLY
touch "$RUN/worker.log"
ln -sfn -- "$RUN/worker.log" "$WORK/worker.log"
nohup bash -c '
  set -Eeuo pipefail
  trap '\''rc=$?; printf "%s\n" "$rc" > "$RUN/exit.txt"; echo "worker_exit=$rc" '\'' EXIT
  if [[ $VERIFY_ONLY == 0 ]]; then
    echo "Checking the 11 release TARs before publishing the tag"
    "$PY" -B - "$ZIP" "$REVIEW/r204_weight_candidates.K9E39B" <<PY
import csv, hashlib, io, sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as archive:
    rows = list(csv.DictReader(io.StringIO(archive.read("reproducibility/access-revision/artifacts/candidate_assets.csv").decode())))
if len(rows) != 11:
    raise SystemExit("Expected eleven weight TARs")
for row in rows:
    name = row["candidate_asset"]
    if Path(name).name != name:
        raise SystemExit("Invalid asset name")
    path = Path(sys.argv[2]) / name
    if path.is_symlink() or path.stat().st_size != int(row["candidate_bytes"]):
        raise SystemExit("Weight archive differs: " + name)
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            sha.update(block)
    if sha.hexdigest() != row["candidate_sha256"]:
        raise SystemExit("Weight archive digest differs: " + name)
    print("Verified " + name, flush=True)
PY
    "$PY" -B "$TOOLS/prepare_source.py" --repo "$SRC" --zip "$ZIP" --parent "$PREP_COMMIT" --publish "$RELEASE_COMMIT"
  fi
  options=()
  if [[ $VERIFY_ONLY == 1 ]]; then options+=(--verify-only); fi
  "$PY" -Bu "$TOOLS/publish_verify.py" --tag "$TAG" --commit "$RELEASE_COMMIT" --project "$PROJECT" --review-evidence "$REVIEW" --device-index "$PHYSICAL_GPU" --work "$WORK" "${options[@]}"
' </dev/null >"$RUN/worker.log" 2>&1 &
pid=$!
unset GH_TOKEN
printf 'pid=%s physical_gpu=%s\nlog=%s\nexit=%s\nreceipt=%s\n' "$pid" "$PHYSICAL_GPU" "$WORK/worker.log" "$RUN/exit.txt" "$WORK/public_release_verification.json"
