# Access revision release

The tag `access-revision-v1.0.0` binds the source, split manifests, per-run results and table scripts. The GitHub Release holds the weight archives. The study used AOD-4 and VisDrone2019-DET. Dataset files and the original RT-DETR-L initialization are supplied separately under their respective terms. [Runners and requirements](../reproducibility/access-revision/runners/README.md) · [Weight assets](https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection/releases/tag/access-revision-v1.0.0)

## Results

| Study | Evaluation records | Result table |
|---|---:|---|
| Original AOD-4 | 96 | [Historical configurations](../reproducibility/access-revision/tables/generated/historical96_summary.csv) |
| Source-filtered AOD-4 | 12 | [Evaluation of existing selected models on 2,036 retained test images](../reproducibility/access-revision/tables/generated/source_filtered12_summary.csv) |
| AOD-4 FedProx | 12 | [Validation-selected comparison](../reproducibility/access-revision/tables/generated/fedprox12_summary.csv) |
| Official-protocol VisDrone | 24 | [Ignored-region-aware per-condition results](../reproducibility/access-revision/tables/generated/visdrone_official24_summary.csv) |
| Video-derived AOD-4 | 84 | [Primary 48, matched Decoder 12, matched Backbone 12 and LoRA-FAIR 12](../reproducibility/access-revision/tables/generated/video84_summary.csv) |
| Independent representative retraining | 1 | [Comparison with the corresponding original run](../reproducibility/access-revision/tables/representative_comparison.csv) |
| **Total** | **229** | [Per-run metrics](../reproducibility/access-revision/results/run_metrics.json) |

The source-filtered rows reuse 12 original models, giving 217 distinct selected checkpoints. The FedProx sweep additionally includes 12 validation-only pilots. Run `python3 rebuild.py --output /path/to/new/tables` from the package's `tables/` directory to regenerate the five study summary CSVs. Their AP entries use the 0–100 scale. [Table units and grouping](../reproducibility/access-revision/tables/README.md)

## Choose a weight archive

| Release | Archive | Checkpoints |
|---|---|---:|
| [Paper core](https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection/releases/tag/paper-core-checkpoints-v1.0.0) | Original paper-core archive | 12 |
| Access revision | `aod4-historical-remaining-s42.tar`, `aod4-historical-remaining-s43.tar`, `aod4-historical-remaining-s44.tar` | 28 each |
| Access revision | `fedprox-selected.tar` | 12 |
| Access revision | `visdrone-selected.tar` | 24 |
| Access revision | `video84-primary-01.tar`, `video84-primary-02.tar` | 40 and 8 |
| Access revision | `video84-decoder-01.tar`, `video84-backbone-01.tar`, `video84-fair-01.tar` | 12 each |
| Access revision | `representative-replay.tar` | 1 |

The 11 revision TARs contain 205 checkpoints totaling 7,170,211,840 archive bytes. For those rows, use `candidate_asset` and `candidate_member` to identify the download and `candidate_sha256` to validate the extracted file. Headers containing “candidate” record packaging provenance. For the earlier 12 paper-core rows, use the existing public asset and member columns. [Archive hashes and sizes](../reproducibility/access-revision/artifacts/candidate_assets.csv) · [Checkpoint members and hashes](../reproducibility/access-revision/artifacts/checkpoints.csv)

## Download and restore one Backbone checkpoint

This Linux example needs the raw AOD-4 Images directory, the original RT-DETR-L weight file, and the Python environment for the grouped experiments. Set the first four variables for your host. The example retrieves a 22,405,120-byte TAR without a GitHub login. It rebuilds the grouped validation views and runs one inference for each of the three restored client models. [Grouped runner environment](../reproducibility/access-revision/runners/grouped/README.md)

```bash
bash <<'BASH'
set -Eeuo pipefail
RAW=/path/to/AOD4/Images
BASE=/path/to/rtdetr-l.pt
PYTHON=python3
PHYSICAL_GPU=2

WORK=$(mktemp -d)
printf 'Replay work: %s\n' "$WORK"
REPO=https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection
TAG=access-revision-v1.0.0
ASSET=video84-backbone-01.tar
CELL=backbone_ab_r10__group_random_reference__p42__t1042__lora
mkdir "$WORK/source"
curl -q -fsSL --retry 3 "$REPO/archive/refs/tags/$TAG.tar.gz" -o "$WORK/source.tar.gz"
tar -xzf "$WORK/source.tar.gz" --strip-components=1 -C "$WORK/source"
cd "$WORK/source/reproducibility/access-revision"
printf '%s  %s\n' 5331e7ee189c1ebef4cb119883b366b0600d7e09746f1f67cc57ecf77f04c697 SHA256SUMS | sha256sum -c -
sha256sum --quiet -c SHA256SUMS

curl -q -fsSL --retry 3 "$REPO/releases/download/$TAG/$ASSET" -o "$WORK/$ASSET"
printf '%s  %s\n' 3cbd239a04faf350068393f0444340b1e9ea83ed43ffcfe5951c232ea68ebc55 "$WORK/$ASSET" | sha256sum -c -
tar -xOf "$WORK/$ASSET" "checkpoints/AOD4_video_new84/$CELL/best_federated.pt" > "$WORK/selected.pt"
printf '%s  %s\n' deef61d58579f8edeb0bcd37d715697493f1194e2d672a1b6e79c62aad27ad48 "$WORK/selected.pt" | sha256sum -c -
printf '%s  %s\n' 6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f "$BASE" | sha256sum -c -

export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES="" "$PYTHON" representative/scripts/prepare_aod4.py build \
  --raw-root "$RAW" --output "$WORK/data_check" --project "$PWD/representative/core"
GPU_UUID=$(nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$PYTHON" runners/evaluate_grouped.py smoke \
  --run "$CELL" --checkpoint "$WORK/selected.pt" --weights "$BASE" \
  --data-check "$WORK/data_check" --output "$WORK/restore"
"$PYTHON" - "$WORK/restore/evaluation.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
if (result["status"], result["selected_round"], result["per_client_forwards"],
    result["test_metrics_computed"]) != ("pass", 5, [1, 1, 1], False):
    raise SystemExit("Unexpected restore receipt")
print("Verified downloaded round-5 Backbone checkpoint on three clients.")
PY
BASH
```

To score the full grouped test set, use the same `evaluate_grouped.py` invocation with action `test` and a fresh output directory. The independent representative is a separate joint rank-8 model. Its guide covers rebuilding the data, retraining and scoring on 2,023 held-out images. [Grouped weight evaluation](../reproducibility/access-revision/runners/README.md) · [Independent representative instructions](../reproducibility/access-revision/representative/representative/TRAINING.md)

## Third-party material

The VisDrone team distributes its original MATLAB evaluation toolkit for research use. The revision package records the upstream commit and file hashes for comparison with that evaluator. Obtain the original toolkit separately and cite the VisDrone authors when using it. [Official evaluator provenance](../reproducibility/access-revision/runners/visdrone/OFFICIAL_EVALUATOR_PROVENANCE.json) · [VisDrone toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit)

The aggregation comparison follows the LoRA-FAIR authors’ method. The repository's notices describe the terms for project-authored material, pretrained weights and upstream components. [LoRA-FAIR](https://github.com/jmbian/LoRA-FAIR) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Verification scope

The pre-publication server checks regenerated five tables and exercised training and evaluation entry points on real inputs. They included seven restored grouped configurations and an additional restore from the locally packaged Backbone TAR. The public-download commands above test a separate condition: availability of the tagged source and distributed checkpoint to an unauthenticated reader. A passing local pre-publication check alone does not establish that result.
