# Rebuilding the AOD-4 video-derived study population

Provide the original AOD-4 export with `train/`, `val/`, and `test/` directories. Each directory must contain its original JPEG files and `_annotations.coco.json`. The COCO suffix describes the annotation format. The corpus is AOD-4. The optional annotation check also works with only the three original annotation files.

From the package root, use the study Python environment.

```bash
python scripts/prepare_aod4.py check
python scripts/prepare_aod4.py check --raw-root "$AOD4_RAW"
python scripts/prepare_aod4.py build --raw-root "$AOD4_RAW" --output "$WORK/data_check"
```

Use a fresh output outside the raw data and the package. On Linux, the CPU build creates image symlinks and hard-linked derived label files. Keep the raw data, package and output at their chosen locations throughout each run.

The check compares the original 22,516 UID/name/image-hash records against the frozen included and held ledgers. It reconstructs all six client allocations and verifies each against a digest derived from the corresponding historical manifest. The optional raw annotation check reads the three annotation files, verifies their exact SHA-256 values, and validates the UID/class/box contract of the original loader.

The build checks and decodes all 20,229 included images, constructs the 27 client/pooled data views, and checks one real CPU batch per view. It preserves 14,160 training images (137 groups), 4,046 validation images (80 groups), and 2,023 test images (68 groups). The class order is airplane, bird, drone, helicopter. All partitions share fixed validation and test folds. The build writes a local manifest and receipt for each path-dependent setup.

The runtime uses the original loader, CPU verifier, and training adapter. `source_inventory.json` contains the exact source-hash inventory object extracted from the historical split file. The portable wrapper binds the historical-manifest check to this public file's SHA-256 for this process. The loader continues to validate the raw annotation hashes, UID and group assignments, image hashes, classes and folds. `binding.json` records the original and public file identities. For comparing manifests across absolute directories, the normalization expresses the full and client YAML paths relative to the declared dataset root and replaces the root with a dot. All other fields, including ordered client memberships and class counts, participate in the digest.

A successful build produces `$WORK/data_check/portable_data_receipt.json`. The representative run uses `$WORK/data_check/dataset/cells/group_random_reference_s42/manifest.json`. Launch via the package's representative recipe to keep its settings and checkpoint-selection policy.

