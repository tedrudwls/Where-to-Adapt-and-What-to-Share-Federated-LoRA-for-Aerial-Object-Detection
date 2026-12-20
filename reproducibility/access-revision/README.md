# Federated LoRA for aerial object detection — reproducibility materials

This directory accompanies the revision of *Where to Adapt and What to Share: Federated LoRA for Aerial Object Detection*. It can be added under `reproducibility/access-revision/` in the authors' repository. Commands below run from this directory.

| Location | Contents |
|---|---|
| `artifacts/results.csv` and `artifacts/checkpoints.csv` | Join on `checkpoint_cohort` and `checkpoint_run` to trace 229 evaluations to 217 selected checkpoints. AOD-4 source-filtered evaluations reuse 12 original models. The independent representative retraining has its own identity. |
| `artifacts/candidate_assets.csv` | TAR filenames, member counts, sizes and SHA-256 values for 205 private candidate checkpoints in 11 TARs. Existing Release information for 12 published checkpoints is in `artifacts/checkpoints.csv`. |
| `results/` | Scores for the 228 paper evaluation records and the original-versus-independent-retraining comparison. |
| `tables/` | Portable table inputs and executable generation script for five summary CSVs. |
| `splits/` | Split manifests for historical AOD-4 (9), video-grouped AOD-4 (6), and VisDrone (6), with UID assignments and dataset-root relocation instructions. |
| `representative/` | Frozen RC1 source, data contract, environment and instructions used to independently train and evaluate the representative rank-8 Joint FedLoRA-AB model. Its nested README and provenance describe that earlier build. |
| `runners/` | Study launchers, validation selection and final evaluation. See [commands by study](runners/README.md). |
| `verification/` | GPU evaluation receipt for the privately packaged representative weight, comparison of its seven headline metrics, and identities of the four source packages used to assemble this directory. |

## Check the materials

On a system with Python 3.9 and GNU sha256sum, run:

```bash
sha256sum -c SHA256SUMS
python3 splits/check_splits.py
python3 representative/scripts/verify_tables.py
python3 tables/rebuild.py --output /tmp/r204-reproduced-tables
diff -r tables/generated /tmp/r204-reproduced-tables
```

Use a fresh output directory when reproducing the tables. The split and table checks use Python's standard library. For representative training, use `cd representative` and follow `representative/TRAINING.md` there, with the original AOD-4 source images, annotations, RT-DETR-L pretrained weights and the documented GPU environment. The frozen RC1 directory retains its own checksum manifest. Some split inputs also appear under `splits/` so that the representative package and the standalone split verification remain independently usable.

## Verification scope and availability

The privately packaged representative checkpoint was restored on an NVIDIA RTX A6000 and evaluated on 2,023 held-out AOD-4 images. The validation-selected round was 5 for partition seed 42 and training seed 1042. Before and after packaging, common-test AP was 38.7105 points. All 499 compared floating-point values agreed exactly, including the seven headline metrics. These are packaging checks for one selected checkpoint. The original video-derived run with the same recipe and the independent retraining have separate entries in the index.

The 12 previously published weights have download links in the checkpoint index. The 205 newly packaged weights have verified private member and archive identities. At the time of this verification, publication, anonymous download and restoration from the final tag were pending. The [study runners](runners/README.md) cover the original and revision experiments. The integrated candidate has a separate server verification command and receipt.
