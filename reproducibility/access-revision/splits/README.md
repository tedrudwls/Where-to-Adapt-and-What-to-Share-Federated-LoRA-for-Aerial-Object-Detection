# Frozen experiment splits

This component supplies the 21 accepted split manifests for the AOD-4 and VisDrone experiments. Run `python3 check_splits.py` after extracting the ZIP. The standard-library check verifies file hashes and record identities without loading raw images.

| Directory | Experiments and membership |
|---|---|
| `aod4_historical/` | The nine original AOD-4 manifests use IID, Dirichlet 0.4 and Dirichlet 0.1 partitions with seeds 42, 43 and 44. Resolve each client image ID within its named original train, val or test split. The embedded source inventory maps those split-specific IDs to original names and image hashes. |
| `aod4_video/` | Six client partitions share one fixed global split of the 20,229 included images, with 14,160 train, 4,046 validation and 2,023 test images. The two conditions cross partition seeds 42, 43 and 44. Both training seeds for a given cell use the same manifest. |
| `visdrone/` | Six unmodified source-clean IID/Dirichlet 0.1 manifests use seeds 42, 43 and 44. Resolve client `image_keys` against the adjacent `dataset_manifest.json`. Each retained image record gives its raw-file relative path, source-group identifier, original split and checksum. The historical metric label in the frozen manifests describes the original evaluation; the official ignored-region reevaluation has separate scores. |

### Data roots and runtime use

For historical AOD-4, `external/aod4/Images` in the manifest denotes the directory containing the original `train/`, `val/` and `test/` directories. To render a copy with an absolute root, run the following from the extracted component.

```bash
python3 check_splits.py --render aod4_historical/split_official_v6_iid_c3_s42.json /data/AOD4/Images historical_runtime.json
```

For video-derived AOD-4, the root `.` and the client YAML paths refer to the root of a prepared video-derived dataset. `aod4_video/frozen/included_images.jsonl` and `held_images.jsonl` map original split-scoped UIDs to file names and pixel-file hashes. Each included row supplies its video group and global role. In `assignments.json`, use `training_partitions` for the specified seed/condition and `fixed_evaluation_client_folds` for the validation and test clients. The derived numeric IDs are assigned from 1 in lexicographic order of `original_uid` across all included images. Dates and draft labels in these original records precede the accepted loader validation. Use the companion R2-04 dataset builder with the original images and annotations to create the images, labels and YAML views.

```bash
python3 check_splits.py --render aod4_video/manifests/group_random_reference_s42.json /data/prepared_video/dataset video_runtime.json
```

VisDrone paths use the `raw_layout` in the dataset manifest. Test client keys use the `test-dev/` prefix. Each manifest itself is usable under its original SHA-256. UIDs, source groups, and source-clean filtering retain their original protocol definitions.

`manifest_identities.json` lists the original and portable SHA-256 for all 21 manifests. For historical AOD-4 the only changed field is `metadata.data_root`. For video-derived AOD-4, normalization affects `dataset_root`, `client_yamls` and `full_yaml`; the canonical SHA-256 is also the one frozen during RC1. Rendered copies use hashes specific to the local data-root layout. This component contains metadata only. Obtain image files, annotations and pretrained weights through the corresponding study's data and model instructions.
