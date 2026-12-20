# Federated LoRA for Aerial Object Detection — revision candidate

This directory contains the inputs, training recipe and test evaluator for one representative AOD-4 experiment, and the records needed to regenerate the final tables for the 84 video-derived AOD-4 experiments. The representative configuration uses joint backbone and decoder adaptation, full factor sharing at rank 8, the group-random reference, partition seed 42, and initialization seed 1042. The held-out test set has 2,023 images.

From the extracted directory, run `python3 scripts/verify_tables.py` to reproduce the 14 summary rows from the three client-level scores in each of 84 evaluations. Each group has six runs on a fixed test set. The standard deviation across the six runs is descriptive.

For dataset reconstruction, provide the original AOD-4 images and annotations. The 20,229-frame subset has 14,160 training, 4,046 validation and 2,023 test frames, with whole inferred source groups assigned to a single global role. The input checker verifies the three original annotations, the included and held UID lists, and the six client partitions. The dataset builder checks the source image hashes on the machine holding the files.

Use `representative/TRAINING.md` for the representative training and held-out test commands. The base model input has SHA-256 `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f`. The original training environment used Python 3.9.18 and Torch 2.5.1+cu124 with CUDA 12.4. The observed package versions are in `provenance/server_environment.json`. Core source comparisons in `provenance/core_sources.json` document the relative default data-root change. The training recipe supplies the actual root explicitly.

The checkpoint catalog identifies 216 selected server files across four cohorts. A public-identity column records the separately serialized copies of the original 12 paper-core weights. The source-filtered assessment reused these original runs. The new84 asset plan groups the 84 selected bundles according to their measured serialized sizes. The per-run recipes and hashes refer to the original training. A new training attempt records its own selected round, weight hash and test metrics.

Nine historical AOD-4 split manifests are under `historical/splits/`. Their data roots are relative. The original and distributable checksums are in `provenance/historical_split_identities.json`. Historical per-dataset summaries are included under `results/`.

The scope of this candidate is the representative training and evaluation path, the 84-run tables, the historical splits and the checkpoint catalog. Remaining release work includes hosting the selected weight assets, incorporating the other study runners into the versioned repository, documenting dataset and pretrained-weight acquisition, and recording a clean representative training and evaluation from the tagged package.
