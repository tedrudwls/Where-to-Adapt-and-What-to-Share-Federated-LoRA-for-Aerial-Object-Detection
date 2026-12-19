# Where to Adapt and What to Share: Federated LoRA for Aerial Object Detection

Research code and reproducibility materials for an RT-DETR-L study of **where to place LoRA adapters** and **which adapter factors to share** in three-client federated aerial-object detection. The primary evaluation uses AOD-4, with an additional source-clean VisDrone2019-DET replication. The predefined reference configuration is **FedLoRA-AB, Backbone+Decoder, rank 8**.

**Revision artifacts.** The versioned package covers 229 evaluation records and 217 distinct selected checkpoints. It includes executable study runners, 21 split manifests, the five study summary tables and their regeneration scripts. Use the release guide to locate the weight TAR for a single run and verify a restored model on a held validation image. [Release guide](docs/ACCESS_REVISION.md) · [Weight assets](https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection/releases/tag/access-revision-v1.0.0) · [Regenerated tables](reproducibility/access-revision/tables/generated)

The sections below preserve the original submission's results. For the subsequent AOD-4 source-filtered evaluation, video-grouped retraining, parameter-matched placement comparison, LoRA-FAIR and FedProx comparisons, and official-protocol VisDrone rescoring, see the [revision results](docs/ACCESS_REVISION.md#results).

## Original submission at a glance

- **Primary task:** four-class detection (airplane, bird, drone, helicopter) on the official AOD-4 v6 COCO train/validation/test export.
- **Cross-dataset replication:** ten-class detection on a source-clean VisDrone2019-DET split, evaluated with derived COCO-style metrics rather than the official challenge protocol.
- **Model:** RT-DETR-L with adapters in eligible CNN backbone convolutions and decoder self-attention Q/K/V plus cross-attention value projections.
- **Federated policies:** full fine-tuning; shared LoRA A+B+task head (**FedLoRA-AB**); shared A+head with local B (**FedLoRA-A**); shared B+head with local A (**FedLoRA-B**).
- **Primary protocol:** three clients, Dirichlet ξ=0.4, seeds 42/43/44, 20 rounds × five local epochs, full participation, validation-selected checkpoint.
- **Main observation on AOD-4:** FedLoRA-AB retains 65.39 client-macro AP versus 67.51 for federated full fine-tuning while reducing accounted 20-round model-tensor payload by 98.65%. This is an **analytical tensor-byte comparison**, not measured network traffic.

![Accuracy–payload operating points](assets/operating_points.png)

## Original submission results

All AP values below are on a **0–100** scale. Entries are mean ± sample standard deviation over three paired `(training seed, partition seed)` runs. “Client-macro AP” averages each aligned model's AP on its own client's test partition; “common-test AP” evaluates each aligned model on the same complete official test split and averages the resulting AP values. The common-test score is not an ensemble.

| Federated method | Client-macro AP ↑ | Common-test AP ↑ | Worst-client AP ↑ | 20-round payload ↓ |
| --- | ---: | ---: | ---: | ---: |
| FedAvg full fine-tuning | 67.51 ± 3.82 | 67.46 ± 0.41 | 60.61 ± 10.15 | 15,783.24 MB |
| **FedLoRA-AB** | **65.39 ± 3.90** | **65.41 ± 0.68** | **58.71 ± 10.50** | **212.78 MB** |
| FedLoRA-A (share A, local B) | 60.58 ± 6.67 | 53.57 ± 5.49 | 53.74 ± 11.46 | 131.68 MB |
| FedLoRA-B (share B, local A) | 60.76 ± 7.29 | 56.29 ± 4.00 | 54.51 ± 10.76 | 85.05 MB |

The 98.65% saving compares the same three-client, 20-round bidirectional shared-state accounting boundary. It excludes the initial common state, the final selected-checkpoint redistribution, serialization and network overhead. Full-FT bytes include FP32 model state and INT64 counters. See [Results and metric definitions](docs/RESULTS.md).

### What the ablations show

At rank 8 under full A+B sharing, moving from **decoder-only → backbone-only → both** yields client-macro AP **55.41 → 65.11 → 65.39**. Backbone-only needs 165.59 MB, 22.18% less than both-targets, with a 0.28-point client-macro AP gap. These target sets have unequal trainable capacity; this is a practical configuration comparison, not a parameter-matched causal test.

Across IID and severe Dirichlet ξ=0.1 partitions, seed-aligned common-test AP falls by **2.13 ± 1.82** points for FedLoRA-AB, versus **14.48 ± 1.24** for FedLoRA-A and **11.25 ± 1.08** for FedLoRA-B. Full fine-tuning falls by **1.43 ± 0.45** points. Thus AB is the best-retaining **evaluated rank-8 LoRA sharing policy**, not the best method overall. Client assignments differ between partition regimes, so the changes are distribution-shift sensitivity estimates rather than identical-image causal effects.

### Cross-dataset replication on VisDrone2019-DET

The four Backbone+Decoder, rank-8 federated methods were also evaluated on VisDrone2019-DET under IID and Dirichlet ξ=0.1 partitions with seeds 42/43/44, yielding 24 runs. A frozen source-clean rule retained 6,174 training, 548 validation, and 1,610 test-dev images after excluding 297 training images whose strict filename-prefix or exact-SHA-256 source component also occurred in a higher-priority split. Source components were kept atomic across clients; no validation or test-dev image was moved.

| Federated method | IID common-test AP ↑ | ξ=0.1 common-test AP ↑ | 20-round payload ↓ |
| --- | ---: | ---: | ---: |
| FedAvg full fine-tuning | 22.36 ± 0.13 | 22.14 ± 0.13 | 15,789.15 MB |
| **FedLoRA-AB** | **18.98 ± 0.02** | **19.11 ± 0.14** | **218.70 MB** |
| FedLoRA-B (share B, local A) | 17.20 ± 0.23 | 17.12 ± 0.21 | 90.96 MB |
| FedLoRA-A (share A, local B) | 16.75 ± 0.32 | 16.62 ± 0.17 | 137.60 MB |

The ordering **FedAvg-FT > FedLoRA-AB > FedLoRA-B > FedLoRA-A** holds in every seed–regime common-test comparison. FedLoRA-AB reduces the accounted payload by 98.61% relative to full fine-tuning. The replication supports the method ordering and the accuracy–communication position of full-factor sharing, but it does **not** reproduce AOD-4's large skew-induced losses for the selective policies. These are derived ten-class COCO-style AP values under the study's conversion and evaluator, not official VisDrone challenge scores, and they should not be compared directly with leaderboard values.

### Qualitative case: no client-local helicopter training positives

Under the seed-43 Dirichlet ξ=0.4 partition, client 1 had no helicopter-positive image or box in its local training set, while the other two clients jointly had 5,528 helicopter training boxes. Client 1's validation partition contained 142 helicopter positives and was used for checkpoint selection. This is therefore a **zero local training support** case, not zero-shot or open-vocabulary detection.

On client 1's full 748-image local test partition, which contained 75 helicopter boxes in 75 positive images, client-local helicopter AP was **62.91** for FedLoRA-AB, **0.09** for FedLoRA-A (Share-A / local B), and **8.03** for FedLoRA-B (Share-B / local A), on the README's 0–100 scale. These AP values were computed over the full 748-image partition, so negative/background images and false positives contribute to the metric; they are not AP values restricted to the 75 positive images. A ground-truth-only rule froze three source-disjoint candidates at the p10, p50, and p90 ranks of normalized helicopter-box area before inference. For a compact display, the README shows the p10 and p50 cases. This two-image display subset is illustrative and is not used to compute or rank the quantitative results. All panels use the corresponding rank-8 validation-selected checkpoint and a fixed **0.25 display threshold**.

**Small target (p10; official-test image 62).**

![Small-target helicopter comparison for seed 43, client 1](assets/unseen_helicopter_s43_c1_small_image62.png)

**Median-size target (p50; official-test image 1114).**

![Median-size helicopter comparison for seed 43, client 1](assets/unseen_helicopter_s43_c1_median_image1114.png)

FedLoRA-AB labels the target as *helicopter* in both examples, whereas both selective-sharing endpoints label it as *drone*. In the small-target example, FedLoRA-AB and FedLoRA-A also emit off-target *drone* false positives at 0.287 and 0.425; these outputs are intentionally retained rather than hidden. The examples are consistent with the client-local per-class AP result for this single seed/client case, but they do not by themselves establish causal superiority. Federated updates can carry helicopter-relevant information from the other clients, and helicopter-positive validation data informed checkpoint selection. Source images: [AOD-4, Soni et al., Mendeley Data V1](https://doi.org/10.17632/cd5z895tr2.1), licensed [CC BY 4.0](https://data.mendeley.com/datasets/cd5z895tr2/1); model boxes, labels, and the small-target inset were added for this study.

## Reproduce the study

See [Reproducibility](docs/REPRODUCIBILITY.md) for environment setup, AOD-4 preparation, split verification, preflight checks, and commands for the primary, placement, rank, and heterogeneity experiments. The code's named AOD-4 entry points are:

```text
scripts/prepare_split.py            official-v6, source-group-aware client manifests
scripts/preflight.py                dataset/model/gradient validation
scripts/run_solo.sh                 three independent local baselines
scripts/run_centralized.sh          pooled-data reference models
scripts/run_fl.sh                   FedAvg-FT and three LoRA sharing policies
scripts/run_lora_grid.sh            full three-policy placement/rank grid
scripts/run_target_ablation.sh      historical FedLoRA-A target wrapper
scripts/run_rank_sensitivity.sh     historical FedLoRA-A rank wrapper
scripts/run_heterogeneity_cell.sh   IID and Dirichlet ξ=0.1 cells
scripts/mia_*audit.py               read-only endpoint-MIA sensitivity analyses
scripts/verify_checkpoint_assets.py read-only 96-checkpoint SHA-256 check
scripts/evaluate_checkpoint.py      P0 read-only representative-checkpoint AP replay
scripts/build_representative_release_bundle.py  path-sanitized minimal release builder
scripts/verify_representative_release_bundle.py safe outer/inner release verification
scripts/build_paper_core_release_bundle.py      streaming 12-checkpoint release builder
scripts/verify_paper_core_release_bundle.py     pinned streaming archive verifier
```

The evaluator's exact artifact hashes, safety boundary and artifact-host
acceptance commands are documented in [Read-only evaluation](docs/READ_ONLY_EVALUATION.md).
On 2026-09-23, the representative sanitized checkpoint passed an author-run,
read-only pre-release GPU replay on one recorded RTX A6000 environment. It
verified all 2,241 test images and reproduced the frozen client-local and
common-test metrics with maximum absolute error `0.0`; the path-free
[pre-release acceptance receipt](artifacts/representative_public_gpu_acceptance.json)
records the exact identities and scope. On 2026-09-24, the same checkpoint was
anonymously re-downloaded inside the published paper-core archive and repeated
the GPU replay with maximum absolute error `0.0`; see the
[public release acceptance receipt](artifacts/public_release_acceptance_receipt.json).
This is evaluation replay, not training reproduction.

The reported runs used Python 3.9.18, PyTorch 2.5.1+cu124, torchvision 0.20.1, and Ultralytics 8.4.126 on RTX A6000 GPUs. A fresh installation in a different environment should run the tests and preflight before any long training. The study used 640-pixel inputs, batch size eight, AdamW, five-effective-epoch warmup followed by cosine decay, no AMP, and no early stopping. **Do not use test AP to select a checkpoint.**

## Data and artifacts

- Download the public [AOD-4 dataset (Mendeley Data, Version 1)](https://doi.org/10.17632/cd5z895tr2.1) and use the historical AOD-4 v6 COCO export membership: 15,761 train, 4,514 validation, and 2,241 test images. The raw images are **not redistributed here**. See [Dataset and splits](docs/DATASET.md).
- The VisDrone runner guide documents acquisition of the source dataset, the six source-clean manifests, training and official-protocol evaluation. [VisDrone runners](reproducibility/access-revision/runners/visdrone/README.md)
- The revision package includes the nine historical AOD-4 manifests with portable data roots and records the original identities. [Split documentation](reproducibility/access-revision/splits/README.md)
- The revision checkpoint index connects each selected experiment to its distributed weight identity. For the 96 historical models, 12 are in the original paper-core archive and the other 84 are in the three historical TARs of the revision release. [Checkpoint catalog](reproducibility/access-revision/artifacts/checkpoints.csv)
- The [paper-core checkpoint release](docs/PAPER_CORE_RELEASE.md) contains Full FT, FedLoRA-AB, FedLoRA-A, and FedLoRA-B for seeds 42/43/44. Its 391,100,405-byte archive has SHA-256 `a6a09f7e89d72d09a426cd4dddf831d8dba937be43dde0ada3db9f6ba86aa116`; an unauthenticated clean download passed 12/12 structural verification, and the included seed-42 FedLoRA-A checkpoint passed the 2,241-image GPU replay with maximum absolute error `0.0`. The standalone representative archive described in the [preparatory procedure](docs/REPRESENTATIVE_RELEASE.md) was not separately published.
- The revision tag contains per-run metrics, source-result identities and table-generation inputs. The original result bundle digest is retained in the historical artifact inventory. [Revision metrics](reproducibility/access-revision/results/run_metrics.json) · [Original bundle identity](artifacts/result_bundle_sha256.txt)
- The [server-source comparison](provenance/SERVER_SOURCE_COMPARISON.md) distinguishes byte-identical experiment code from five documented release-only portability/comment edits; recovery/evidence utilities are a separate pending review.
- The [held-out qualitative protocol](docs/QUALITATIVE_TEST.md) documents the seed-43/client-1 zero-local-training-support case, the ground-truth-only p10/p50/p90 selection rule, and the reporting boundaries. The README displays the p10 and p50 static figures; the frozen, path-sanitized selection and prediction record is available as [qualitative metadata](artifacts/qualitative_unseen_helicopter_s43_c1.json). No additional case-specific visualization code is required to interpret the committed figures.

## Interpretation boundaries

The official export has 281 key/hash-connected source components spanning at least two train/validation/test splits, including two exact-SHA cross-split collision signals. Those numbers are **not counts of duplicated images**. The original split can place related frames on both sides of an evaluation. The revision therefore also reports a source-filtered test on 2,036 images and a separate video-derived experiment whose split keeps inferred source groups intact. [Revision study tables](reproducibility/access-revision/tables/generated) The endpoint membership-inference experiments are attack-specific observations, **not differential privacy, server-update protection, or a confidentiality guarantee**. See [Security audit scope](docs/SECURITY_AUDIT.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `main.py`, `federated_main.py` | Experiment entry points |
| `models/`, `trainers/`, `data/`, `configs/`, `utils/` | Detector adapters, training, data validation and metrics |
| `scripts/` | Split generation, run launchers, aggregation, audits |
| `tests/` | Unit/regression tests |
| `provenance/splits/` | Compact historical split summary and full-manifest SHA-256 inventory |
| `reproducibility/access-revision/` | Versioned revision runners, split manifests, per-run metrics, checkpoints index and table-generation inputs |
| `artifacts/checkpoint_index.json` | Expected checkpoint SHA-256, size and experiment ID; no binaries |
| `artifacts/*replay_manifest.json` | Path-free, hash-pinned representative test replay metadata |
| `artifacts/public_release_acceptance_receipt.json` | Path-free public-download, structural-verification and representative GPU-replay receipt |
| `docs/` | Reproduction, data, results, checkpoint and audit documentation |

## Citation and license

**Authors:** Gyeongjin Kim<sup>†</sup>, Yeongjin Jeon<sup>†</sup>, Kyuhyun Chae, Jae Kwan Park, and Hyukjin Kwon<sup>*</sup>

<sup>†</sup> These authors contributed equally to this work.<br>
<sup>*</sup> Corresponding author.

**Repository contributors:** [Yeongjin Jeon (@ipinid613)](https://github.com/ipinid613) and [Jae Kwan Park (@JAEKWANBLNR)](https://github.com/JAEKWANBLNR).

Use [`CITATION.cff`](CITATION.cff) to cite the software and include the exact commit; a preferred paper citation and persistent identifier will be added when available.

Project-authored code and documentation, and the validation-selected checkpoints released by the authors, are licensed under the **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)**. Third-party software, the Ultralytics pretrained model, AOD-4 data, and source imagery retain their respective terms. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The raw AOD-4 images are not redistributed here.
