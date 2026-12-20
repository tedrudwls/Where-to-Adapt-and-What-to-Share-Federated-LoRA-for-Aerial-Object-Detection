"""Read-only runtime loader for the source-clean VisDrone FL protocol.

The expensive raw-image decode/archive audit belongs to
``scripts/prepare_visdrone_fl_data.py``.  Runtime loading instead verifies the
immutable JSON checksum chain, deterministically reconstructs the selected
client assignment from the dataset manifest, and checks every generated YAML,
label, and portable image symlink used by the selected experiment.  It never
writes a verification cache.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

import yaml

from data.dataset import (
    BACKGROUND_KEY,
    SOURCE_GROUP_FIELD,
    draw_client_proportions,
    partition_images,
    partition_images_iid,
    split_statistics,
    validate_source_group_assignments,
)
from scripts.prepare_visdrone_fl_data import (
    CLASS_NAMES,
    HOLDOUT_PRIORITY,
    MODEL_SPLIT,
    MODEL_SPLITS,
    PROTOCOL_ID,
    RAW_SPLITS,
    build_source_components,
    source_key,
)


SCHEMA_VERSION = 1
DATASET_ID = "visdrone2019-det"
DATASET_NAME = "VisDrone2019-DET"
METRIC_SCOPE = (
    "derived_10_class_coco_style_ap_not_official_visdrone_ignore_region_metric"
)
PARTITION_ALGORITHMS = {
    "iid": "seeded_label_blind_source_group_lpt_v1",
    "dirichlet": "multi_object_source_group_target_deficit_balance_v1",
}
MIA_SOURCE_POLICY = (
    "exclude_test_source_components_present_in_any_train_client"
)
_HEX_DIGITS = frozenset("0123456789abcdef")
_EXPECTED_CATEGORIES = [
    {"id": index + 1, "name": name}
    for index, name in enumerate(CLASS_NAMES)
]
_EXPECTED_YAML = {
    "path": "",
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": len(CLASS_NAMES),
    "names": list(CLASS_NAMES),
}


def _canonical_json_bytes(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _json_sha256(value) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"Non-finite JSON number is not permitted: {value}")


def _load_json(path: Path, label: str):
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"{label} must be a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_json_constant,
            )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid {label}: {path}: {error}") from error


def _is_sha256(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(_HEX_DIGITS)
    )


def _verify_checksum_sidecar(path: Path) -> str:
    sidecar = path.with_name(path.name + ".sha256")
    if not sidecar.is_file() or sidecar.is_symlink():
        raise FileNotFoundError(f"Checksum sidecar not found: {sidecar}")
    try:
        fields = sidecar.read_text(encoding="utf-8").strip().split()
    except UnicodeDecodeError as error:
        raise ValueError(f"Checksum sidecar is not UTF-8: {sidecar}") from error
    if (
        len(fields) != 2
        or not _is_sha256(fields[0])
        or fields[1] != path.name
    ):
        raise ValueError(f"Malformed checksum sidecar: {sidecar}")
    actual = _file_sha256(path)
    if actual != fields[0]:
        raise ValueError(
            f"Checksum mismatch for {path}: actual={actual}, sidecar={fields[0]}"
        )
    return actual


def _require_integer(value, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    return value


def _require_float(value, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric, got {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return result


def _float_equal(left, right, tolerance: float = 1e-12) -> bool:
    return math.isclose(
        _require_float(left, "left numeric value"),
        _require_float(right, "right numeric value"),
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def _argument(args, name: str):
    if not hasattr(args, name):
        raise ValueError(f"VisDrone runtime arguments are missing {name!r}")
    return getattr(args, name)


def _validate_cli(args) -> dict:
    dataset = _argument(args, "dataset")
    if dataset != DATASET_ID:
        raise ValueError(
            f"VisDrone loader requires --dataset {DATASET_ID}, got {dataset!r}"
        )
    num_clients = _require_integer(
        _argument(args, "num_clients"), "--num_clients", minimum=1
    )
    partition = _argument(args, "partition")
    if partition not in PARTITION_ALGORITHMS:
        raise ValueError(f"Unsupported VisDrone partition: {partition!r}")
    partition_seed = _require_integer(
        _argument(args, "partition_seed"), "--partition_seed", minimum=0
    )
    alpha = _require_float(_argument(args, "dirichlet_alpha"), "--dirichlet_alpha")
    if alpha <= 0:
        raise ValueError("--dirichlet_alpha must be positive")
    num_classes = _require_integer(
        _argument(args, "num_classes"), "--num_classes", minimum=1
    )
    if num_classes != len(CLASS_NAMES):
        raise ValueError(
            f"VisDrone protocol has {len(CLASS_NAMES)} classes, "
            f"but --num_classes={num_classes}"
        )
    min_bbox_area = _require_float(
        _argument(args, "min_bbox_area"), "--min_bbox_area"
    )
    min_bbox_side = _require_float(
        _argument(args, "min_bbox_side"), "--min_bbox_side"
    )
    if min_bbox_area != 0.0 or min_bbox_side != 0.0:
        raise ValueError(
            "The frozen VisDrone protocol requires --min_bbox_area=0 and "
            "--min_bbox_side=0"
        )
    rehash_source_images = getattr(args, "rehash_source_images", False)
    if not isinstance(rehash_source_images, bool):
        raise ValueError("--rehash_source_images must be boolean")
    return {
        "num_clients": num_clients,
        "partition": partition,
        "partition_seed": partition_seed,
        "alpha": alpha,
        "rehash_source_images": rehash_source_images,
    }


def _partition_tag(partition: str, seed: int, num_clients: int, alpha: float) -> str:
    if partition == "iid":
        return f"visdrone2019_det_source_clean_iid_c{num_clients}_s{seed}"
    return (
        "visdrone2019_det_source_clean_dirichlet_"
        f"a{alpha:g}_c{num_clients}_s{seed}"
    )


def _protocol_paths(args, cli: Mapping) -> tuple[Path, Path, Path, str]:
    split_file = Path(os.path.abspath(os.fspath(_argument(args, "split_file"))))
    if split_file.parent.name != "manifests":
        raise ValueError(
            "VisDrone split_file must be under <protocol_root>/manifests: "
            f"{split_file}"
        )
    if not split_file.is_file() or split_file.is_symlink():
        raise FileNotFoundError(
            f"VisDrone split manifest must be a regular file: {split_file}"
        )
    split_file = split_file.resolve(strict=True)
    tag = _partition_tag(
        str(cli["partition"]),
        int(cli["partition_seed"]),
        int(cli["num_clients"]),
        float(cli["alpha"]),
    )
    expected_name = f"split_{tag}.json"
    if split_file.name != expected_name:
        raise ValueError(
            "Split manifest path does not match the CLI partition protocol: "
            f"expected {expected_name}, got {split_file.name}"
        )
    protocol_root = split_file.parent.parent
    dataset_file = protocol_root / "dataset_manifest.json"
    yolo_root = protocol_root / "yolo" / tag
    if not protocol_root.is_dir() or protocol_root.is_symlink():
        raise ValueError(f"Protocol root must be a regular directory: {protocol_root}")
    if not yolo_root.is_dir() or yolo_root.is_symlink():
        raise FileNotFoundError(f"Generated YOLO view not found: {yolo_root}")
    return split_file, dataset_file, yolo_root, tag


def _portable_source_path(raw_root: Path, value, label: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} is not a portable POSIX relative path: {value!r}")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"{label} is not a portable relative path: {value!r}")
    path = raw_root.joinpath(*relative.parts)
    try:
        path.resolve(strict=True).relative_to(raw_root)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"{label} escapes or is missing from the raw root: {path}") from error
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} must identify a regular non-symlink file: {path}")
    return path


def _selection_digest(records: Iterable[dict]) -> str:
    return _json_sha256([
        [record["image_key"], record["image_sha256"], record["source_group_id"]]
        for record in sorted(records, key=lambda row: str(row["image_key"]))
    ])


def _validate_dataset_manifest(
    dataset: dict,
    raw_root: Path,
    *,
    rehash_source_images: bool,
) -> dict:
    if not isinstance(dataset, dict):
        raise ValueError("dataset_manifest.json root must be an object")
    expected_scalars = {
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET_NAME,
        "protocol_id": PROTOCOL_ID,
        "metric_scope": METRIC_SCOPE,
    }
    for key, expected in expected_scalars.items():
        if dataset.get(key) != expected:
            raise ValueError(
                f"Dataset manifest {key} mismatch: "
                f"expected={expected!r}, actual={dataset.get(key)!r}"
            )
    if dataset.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Dataset manifest class_names do not match the protocol")
    if dataset.get("category_to_label") != {
        str(category): category - 1 for category in range(1, 11)
    }:
        raise ValueError("Dataset manifest category_to_label is not raw IDs 1..10")

    conversion_policy = dataset.get("conversion_policy")
    expected_conversion_policy = {
        "trainable_categories": list(range(1, 11)),
        "ignored_categories": [0, 11],
        "drop_zero_area_rows": True,
        "drop_exact_duplicate_trainable_rows": True,
        "clip_boxes": False,
        "retain_background_images": True,
    }
    if conversion_policy != expected_conversion_policy:
        raise ValueError("Dataset manifest conversion policy is stale")
    source_policy = dataset.get("source_identity_policy")
    if not isinstance(source_policy, dict) or (
        source_policy.get("algorithm")
        != "strict_filename_prefix_or_exact_sha256_connected_components_v1"
        or source_policy.get("holdout_priority") != list(HOLDOUT_PRIORITY)
    ):
        raise ValueError("Dataset manifest source identity policy is stale")

    records = dataset.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset manifest has no records")
    by_key: dict[str, dict] = {}
    image_paths = set()
    annotation_paths = set()
    records_by_raw_split = {split: [] for split in RAW_SPLITS}
    for index, record in enumerate(records):
        label = f"dataset record {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{label} must be an object")
        image_key = record.get("image_key")
        raw_split = record.get("raw_split")
        stem = record.get("stem")
        if raw_split not in RAW_SPLITS or not isinstance(stem, str) or not stem:
            raise ValueError(f"{label} has invalid raw_split/stem")
        if image_key != f"{raw_split}/{stem}" or image_key in by_key:
            raise ValueError(f"{label} has a duplicate or malformed image_key")
        if record.get("filename_source_key") != source_key(stem):
            raise ValueError(f"{label} filename_source_key is inconsistent")
        for digest_key in (
            "image_sha256",
            "annotation_sha256",
            "derived_label_sha256",
            "source_group_id",
        ):
            if not _is_sha256(record.get(digest_key)):
                raise ValueError(f"{label} has invalid {digest_key}")
        width = _require_integer(record.get("width"), f"{label}.width", minimum=1)
        height = _require_integer(record.get("height"), f"{label}.height", minimum=1)
        if width <= 0 or height <= 0:
            raise ValueError(f"{label} has invalid dimensions")

        image_relative = record.get("image_relative_path")
        annotation_relative = record.get("annotation_relative_path")
        image_path = _portable_source_path(
            raw_root, image_relative, f"{label}.image_relative_path"
        )
        annotation_path = _portable_source_path(
            raw_root, annotation_relative, f"{label}.annotation_relative_path"
        )
        if (
            image_path.stem != stem
            or annotation_path.stem != stem
            or image_path.parent.name != "images"
            or annotation_path.parent.name != "annotations"
            or image_path.suffix.casefold() not in (".jpg", ".jpeg")
            or annotation_path.suffix.casefold() != ".txt"
        ):
            raise ValueError(f"{label} source paths do not match its stem/layout")
        if image_relative in image_paths or annotation_relative in annotation_paths:
            raise ValueError(f"{label} reuses a source path")
        image_paths.add(image_relative)
        annotation_paths.add(annotation_relative)
        if rehash_source_images:
            actual_image_sha256 = _file_sha256(image_path)
            actual_annotation_sha256 = _file_sha256(annotation_path)
            if actual_image_sha256 != record["image_sha256"]:
                raise ValueError(
                    f"{label} raw image checksum mismatch: {image_path}"
                )
            if actual_annotation_sha256 != record["annotation_sha256"]:
                raise ValueError(
                    f"{label} raw annotation checksum mismatch: {annotation_path}"
                )

        class_counts = record.get("derived_class_counts")
        if not isinstance(class_counts, dict):
            raise ValueError(f"{label}.derived_class_counts must be an object")
        normalized_counts = {}
        for key, count in class_counts.items():
            if key not in {str(value) for value in range(1, 11)}:
                raise ValueError(f"{label} has invalid raw category ID {key!r}")
            normalized_counts[key] = _require_integer(
                count, f"{label}.derived_class_counts[{key!r}]", minimum=1
            )
        audit = record.get("conversion_audit")
        if (
            not isinstance(audit, dict)
            or _require_integer(
                audit.get("trainable_rows"), f"{label}.trainable_rows", minimum=0
            )
            != sum(normalized_counts.values())
        ):
            raise ValueError(f"{label} conversion audit/counts disagree")
        retained = record.get("retained")
        owner = record.get("owner_split")
        if not isinstance(retained, bool) or owner not in RAW_SPLITS:
            raise ValueError(f"{label} has invalid holdout state")
        if retained != (owner == raw_split):
            raise ValueError(f"{label} retained/owner fields disagree")
        expected_reason = None if retained else f"source_group_owned_by_{owner}"
        if record.get("exclusion_reason") != expected_reason:
            raise ValueError(f"{label} has an invalid exclusion_reason")
        by_key[str(image_key)] = record
        records_by_raw_split[str(raw_split)].append(record)

    reconstructed_records = [dict(record) for record in records]
    reconstructed_audit = build_source_components(reconstructed_records)
    reconstructed_groups = {
        str(record["image_key"]): str(record["source_group_id"])
        for record in reconstructed_records
    }
    if any(
        reconstructed_groups[key] != str(record["source_group_id"])
        for key, record in by_key.items()
    ):
        raise ValueError("Dataset source_group_id values differ from reconstruction")
    if dataset.get("source_component_audit") != reconstructed_audit:
        raise ValueError("Dataset source component audit differs from reconstruction")

    priority = {split: index for index, split in enumerate(HOLDOUT_PRIORITY)}
    members_by_group = defaultdict(list)
    for record in records:
        members_by_group[str(record["source_group_id"])].append(record)
    excluded_by_pair: Counter = Counter()
    cross_before = 0
    for group_id, members in members_by_group.items():
        present = {str(record["raw_split"]) for record in members}
        owner = min(present, key=lambda value: priority[value])
        if len(present) > 1:
            cross_before += 1
        for record in members:
            if record["owner_split"] != owner:
                raise ValueError(f"Source group {group_id} has inconsistent owner")
            if not record["retained"]:
                excluded_by_pair[(str(record["raw_split"]), owner)] += 1
    retained_by_raw_split = {
        split: sorted(
            (record for record in records_by_raw_split[split] if record["retained"]),
            key=lambda record: str(record["image_key"]),
        )
        for split in RAW_SPLITS
    }
    retained_groups = {
        split: {str(record["source_group_id"]) for record in split_records}
        for split, split_records in retained_by_raw_split.items()
    }
    for left_index, left in enumerate(RAW_SPLITS):
        for right in RAW_SPLITS[left_index + 1:]:
            overlap = retained_groups[left] & retained_groups[right]
            if overlap:
                raise ValueError(
                    f"Retained source groups cross {left}/{right}: {sorted(overlap)[:5]}"
                )
    expected_holdout_audit = {
        "policy": "exclusive_highest_evaluation_priority_v1",
        "priority": list(HOLDOUT_PRIORITY),
        "moves_between_official_splits": 0,
        "cross_split_components_before": cross_before,
        "cross_split_components_after": 0,
        "raw_images": {
            split: len(records_by_raw_split[split]) for split in RAW_SPLITS
        },
        "retained_images": {
            split: len(retained_by_raw_split[split]) for split in RAW_SPLITS
        },
        "excluded_images": {
            split: len(records_by_raw_split[split]) - len(retained_by_raw_split[split])
            for split in RAW_SPLITS
        },
        "excluded_by_source_owner": {
            f"{source}->{owner}": int(count)
            for (source, owner), count in sorted(excluded_by_pair.items())
        },
    }
    if dataset.get("holdout_audit") != expected_holdout_audit:
        raise ValueError("Dataset holdout audit differs from its records")

    retained_records = [
        record for split_records in retained_by_raw_split.values()
        for record in split_records
    ]
    test_records = retained_by_raw_split["test-dev"]
    retained_digest = _selection_digest(retained_records)
    common_test_digest = _selection_digest(test_records)
    if dataset.get("retained_selection_sha256") != retained_digest:
        raise ValueError("Dataset retained-selection digest mismatch")
    if dataset.get("common_test_selection_sha256") != common_test_digest:
        raise ValueError("Dataset common-test selection digest mismatch")
    invariants = dataset.get("invariants")
    if not isinstance(invariants, dict) or any(
        invariants.get(key) is not expected
        for key, expected in {
            "raw_files_modified": False,
            "records_moved_between_official_splits": False,
            "official_split_complete_after_cleaning": False,
            "retained_records_keep_original_split_role": True,
            "retained_cross_split_source_groups": 0,
            "common_test_fixed_across_partitions": True,
        }.items()
    ):
        raise ValueError("Dataset manifest invariants are incomplete or stale")
    return {
        "records_by_key": by_key,
        "retained_by_raw_split": retained_by_raw_split,
        "common_test_selection_sha256": common_test_digest,
    }


def _coco_from_records(records: Sequence[dict]) -> tuple[dict, dict[int, dict]]:
    images = []
    annotations = []
    record_by_id: dict[int, dict] = {}
    annotation_id = 1
    seen_names = set()
    for image_id, record in enumerate(
        sorted(records, key=lambda row: str(row["image_key"])), start=1
    ):
        image_name = PurePosixPath(str(record["image_relative_path"])).name
        if image_name in seen_names:
            raise ValueError(f"Retained split contains a filename collision: {image_name}")
        seen_names.add(image_name)
        images.append({
            "id": int(image_id),
            "file_name": image_name,
            "width": int(record["width"]),
            "height": int(record["height"]),
            SOURCE_GROUP_FIELD: str(record["source_group_id"]),
            "_image_key": str(record["image_key"]),
        })
        record_by_id[int(image_id)] = record
        for raw_category in range(1, 11):
            count = int(record["derived_class_counts"].get(str(raw_category), 0))
            for _ in range(count):
                annotations.append({
                    "id": int(annotation_id),
                    "image_id": int(image_id),
                    "category_id": int(raw_category),
                    "iscrowd": 0,
                })
                annotation_id += 1
    return {
        "images": images,
        "annotations": annotations,
        "categories": [dict(value) for value in _EXPECTED_CATEGORIES],
    }, record_by_id


def _logical_yolo_tree_sha256(
    assignments: Mapping[str, Sequence[Sequence[str]]],
    retained_by_raw_split: Mapping[str, Sequence[dict]],
    num_clients: int,
) -> str:
    record_by_key = {
        str(record["image_key"]): record
        for records in retained_by_raw_split.values()
        for record in records
    }
    views = {
        f"client_{client_id}": {
            split: list(assignments[split][client_id]) for split in MODEL_SPLITS
        }
        for client_id in range(num_clients)
    }
    views["full"] = {
        MODEL_SPLIT[raw_split]: [record["image_key"] for record in records]
        for raw_split, records in retained_by_raw_split.items()
    }
    rows = []
    for view, selected_by_split in sorted(views.items()):
        for split, image_keys in sorted(selected_by_split.items()):
            for image_key in sorted(image_keys):
                record = record_by_key[image_key]
                rows.append([
                    view,
                    split,
                    image_key,
                    PurePosixPath(record["image_relative_path"]).name,
                    record["image_sha256"],
                    record["derived_label_sha256"],
                ])
    return _json_sha256({"yaml": _EXPECTED_YAML, "records": rows})


def _expected_split_manifest(
    cli: Mapping,
    coco_by_split: Mapping[str, dict],
    record_maps: Mapping[str, Mapping[int, dict]],
    retained_by_raw_split: Mapping[str, Sequence[dict]],
    dataset_sha256: str,
    common_test_sha256: str,
) -> tuple[dict, dict[str, list[list[int]]], dict[str, list[list[str]]]]:
    num_clients = int(cli["num_clients"])
    partition = str(cli["partition"])
    seed = int(cli["partition_seed"])
    alpha = float(cli["alpha"])
    proportions = draw_client_proportions(
        list(range(1, 11)), num_clients, partition, alpha, seed
    )
    split_seeds = {"train": seed, "val": seed + 1001, "test": seed + 2001}
    assignments_by_id = {}
    validation = {}
    stats = {}
    for split in MODEL_SPLITS:
        if partition == "iid":
            assignments = partition_images_iid(
                coco_by_split[split], num_clients, split_seeds[split],
                group_atomic=True,
            )
        else:
            assignments = partition_images(
                coco_by_split[split], num_clients, proportions, split_seeds[split],
                group_atomic=True,
            )
        assignments_by_id[split] = assignments
        validation[split] = validate_source_group_assignments(
            coco_by_split[split], assignments
        )
        stats[split] = split_statistics(coco_by_split[split], assignments)

    assignments_by_key = {
        split: [
            [str(record_maps[split][image_id]["image_key"]) for image_id in client]
            for client in assignments_by_id[split]
        ]
        for split in MODEL_SPLITS
    }
    clients = []
    for client_id in range(num_clients):
        split_payload = {}
        for split in MODEL_SPLITS:
            records = [
                record_maps[split][image_id]
                for image_id in assignments_by_id[split][client_id]
            ]
            row = dict(stats[split][client_id])
            row.pop("client_id", None)
            split_payload[split] = {
                **row,
                "num_source_groups": len({
                    str(record["source_group_id"]) for record in records
                }),
                "image_keys": assignments_by_key[split][client_id],
            }
        clients.append({"client_id": client_id, "splits": split_payload})

    quantity = {}
    for split in MODEL_SPLITS:
        counts = validation[split]["client_image_counts"]
        quantity[split] = {
            "client_image_counts": counts,
            "client_source_group_counts": validation[split][
                "client_source_group_counts"
            ],
            "max_min_image_gap": validation[split]["max_min_image_gap"],
            "largest_source_group_images": validation[split][
                "largest_source_group_images"
            ],
            "balance_bound_satisfied": (
                validation[split]["max_min_image_gap"]
                <= validation[split]["largest_source_group_images"]
            ),
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "partition": partition,
        "dirichlet_alpha": alpha if partition == "dirichlet" else None,
        "num_clients": num_clients,
        "partition_seed": seed,
        "split_seeds": split_seeds,
        "partition_algorithm": PARTITION_ALGORITHMS[partition],
        "client_target_proportions": proportions,
        "clients": clients,
        "quantity_balance": quantity,
        "downstream_checkpoint_selection": {
            "selection_split": "client-local validation partitions",
            "selection_metric": "equal-client macro validation AP",
            "selection_frequency": "after every communication round",
            "exact_tie_break": "earliest round via strict greater-than update",
            "test_access": "only after checkpoint selection",
            "selective_sharing_restore": (
                "selected-round shared state plus every client-local factor"
            ),
        },
        "evaluation_policy": {
            "common_test_view": "full/test",
            "common_test_fixed_across_methods_partitions_and_seeds": True,
            "metric_name": "derived 10-class COCO-style AP",
            "official_visdrone_ignore_metric": False,
        },
        "invariants": {
            "source_group_atomic": True,
            "disjoint_exact_client_cover": True,
            "all_clients_nonempty": True,
            "class_zero_support_allowed": True,
        },
        "dataset_manifest_sha256": dataset_sha256,
        "common_test_selection_sha256": common_test_sha256,
    }
    payload["logical_yolo_tree_sha256"] = _logical_yolo_tree_sha256(
        assignments_by_key, retained_by_raw_split, num_clients
    )
    return payload, assignments_by_id, assignments_by_key


def _non_cache_names(directory: Path) -> set[str]:
    return {
        path.name for path in directory.iterdir()
        if not path.name.endswith(".cache")
    }


def _require_directory(path: Path, label: str) -> None:
    if not path.is_dir() or path.is_symlink():
        raise ValueError(f"{label} must be a regular directory: {path}")


def _verify_view(
    view_root: Path,
    expected: Mapping[str, Sequence[str]],
    records_by_key: Mapping[str, dict],
    raw_root: Path,
) -> None:
    _require_directory(view_root, "YOLO view")
    if _non_cache_names(view_root) != {"dataset.yaml", *MODEL_SPLITS}:
        raise ValueError(f"Unexpected files or directories in YOLO view: {view_root}")
    yaml_path = view_root / "dataset.yaml"
    if not yaml_path.is_file() or yaml_path.is_symlink():
        raise ValueError(f"Dataset YAML must be a regular file: {yaml_path}")
    try:
        with yaml_path.open("r", encoding="utf-8") as handle:
            yaml_payload = yaml.safe_load(handle)
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid dataset YAML: {yaml_path}: {error}") from error
    if yaml_payload != _EXPECTED_YAML:
        raise ValueError(f"Portable dataset YAML mismatch: {yaml_path}")

    for split in MODEL_SPLITS:
        split_root = view_root / split
        image_dir = split_root / "images"
        label_dir = split_root / "labels"
        _require_directory(split_root, f"{split} split directory")
        if _non_cache_names(split_root) != {"images", "labels"}:
            raise ValueError(f"Unexpected files in generated split: {split_root}")
        _require_directory(image_dir, f"{split} image directory")
        _require_directory(label_dir, f"{split} label directory")
        selected_records = [records_by_key[key] for key in expected[split]]
        expected_images = {
            PurePosixPath(str(record["image_relative_path"])).name
            for record in selected_records
        }
        if len(expected_images) != len(selected_records):
            raise ValueError(f"Filename collision in expected {view_root}/{split}")
        expected_labels = {
            f"{Path(name).stem}.txt" for name in expected_images
        }
        if _non_cache_names(image_dir) != expected_images:
            raise ValueError(f"Image membership mismatch: {image_dir}")
        if _non_cache_names(label_dir) != expected_labels:
            raise ValueError(f"Label membership mismatch: {label_dir}")

        for record in selected_records:
            image_name = PurePosixPath(str(record["image_relative_path"])).name
            link = image_dir / image_name
            if not link.is_symlink():
                raise ValueError(f"Generated image is not a symlink: {link}")
            lexical_target = os.readlink(link)
            source_path = raw_root.joinpath(
                *PurePosixPath(str(record["image_relative_path"])).parts
            )
            expected_target = os.path.relpath(source_path, image_dir)
            if os.path.isabs(lexical_target) or lexical_target != expected_target:
                raise ValueError(f"Image link is not the expected portable link: {link}")
            if Path(os.path.realpath(link)) != source_path.resolve(strict=True):
                raise ValueError(f"Image link resolves to the wrong source file: {link}")

            label_path = label_dir / f"{Path(image_name).stem}.txt"
            if not label_path.is_file() or label_path.is_symlink():
                raise ValueError(f"Generated label must be a regular file: {label_path}")
            if _file_sha256(label_path) != record["derived_label_sha256"]:
                raise ValueError(f"Derived label checksum mismatch: {label_path}")


def _split_counts(coco_by_split: Mapping[str, dict]) -> dict:
    return {
        split: {
            "images": len(coco_by_split[split]["images"]),
            "annotations": len(coco_by_split[split]["annotations"]),
        }
        for split in MODEL_SPLITS
    }


def _realized_statistics(split_manifest: dict) -> dict:
    return {
        split: [
            {
                "client_id": int(client["client_id"]),
                **{
                    key: value
                    for key, value in client["splits"][split].items()
                    if key != "image_keys"
                },
            }
            for client in split_manifest["clients"]
        ]
        for split in MODEL_SPLITS
    }


def prepare_visdrone_data(args) -> dict:
    """Validate and load one immutable VisDrone client-partition manifest."""
    cli = _validate_cli(args)
    split_file, dataset_file, yolo_root, tag = _protocol_paths(args, cli)
    split_sha256 = _verify_checksum_sidecar(split_file)
    dataset_sha256 = _verify_checksum_sidecar(dataset_file)
    split_manifest = _load_json(split_file, "VisDrone split manifest")
    dataset_manifest = _load_json(dataset_file, "VisDrone dataset manifest")

    raw_root_argument = Path(os.path.abspath(os.fspath(_argument(args, "data_root"))))
    if not raw_root_argument.is_dir() or raw_root_argument.is_symlink():
        raise FileNotFoundError(
            f"VisDrone raw root must be a regular directory: {raw_root_argument}"
        )
    raw_root = raw_root_argument.resolve(strict=True)
    dataset_state = _validate_dataset_manifest(
        dataset_manifest,
        raw_root,
        rehash_source_images=bool(cli["rehash_source_images"]),
    )
    if not isinstance(split_manifest, dict):
        raise ValueError("VisDrone split manifest root must be an object")
    if split_manifest.get("dataset_manifest_sha256") != dataset_sha256:
        raise ValueError("Split manifest does not link to dataset_manifest.json")
    if (
        split_manifest.get("common_test_selection_sha256")
        != dataset_state["common_test_selection_sha256"]
    ):
        raise ValueError("Split and dataset manifests disagree on the common test view")

    manifest_checks = {
        "schema_version": (split_manifest.get("schema_version"), SCHEMA_VERSION),
        "protocol_id": (split_manifest.get("protocol_id"), PROTOCOL_ID),
        "num_clients": (split_manifest.get("num_clients"), cli["num_clients"]),
        "partition": (split_manifest.get("partition"), cli["partition"]),
        "partition_seed": (
            split_manifest.get("partition_seed"), cli["partition_seed"]
        ),
    }
    mismatches = [
        f"{key}: manifest={actual!r}, CLI/protocol={expected!r}"
        for key, (actual, expected) in manifest_checks.items()
        if actual != expected
    ]
    expected_alpha = cli["alpha"] if cli["partition"] == "dirichlet" else None
    actual_alpha = split_manifest.get("dirichlet_alpha")
    if (
        (expected_alpha is None and actual_alpha is not None)
        or (
            expected_alpha is not None
            and not _float_equal(actual_alpha, expected_alpha)
        )
    ):
        mismatches.append(
            f"dirichlet_alpha: manifest={actual_alpha!r}, CLI={expected_alpha!r}"
        )
    if mismatches:
        raise ValueError(
            "VisDrone split/CLI configuration mismatch:\n  " + "\n  ".join(mismatches)
        )

    retained_by_raw_split = dataset_state["retained_by_raw_split"]
    coco_by_split = {}
    record_maps = {}
    for raw_split in RAW_SPLITS:
        model_split = MODEL_SPLIT[raw_split]
        coco, record_map = _coco_from_records(retained_by_raw_split[raw_split])
        coco_by_split[model_split] = coco
        record_maps[model_split] = record_map
    expected_manifest, assignments_by_id, assignments_by_key = (
        _expected_split_manifest(
            cli,
            coco_by_split,
            record_maps,
            retained_by_raw_split,
            dataset_sha256,
            dataset_state["common_test_selection_sha256"],
        )
    )
    if split_manifest != expected_manifest:
        raise ValueError(
            "VisDrone split manifest differs from deterministic reconstruction"
        )

    records_by_key = dataset_state["records_by_key"]
    for client_id in range(int(cli["num_clients"])):
        _verify_view(
            yolo_root / f"client_{client_id}",
            {
                split: assignments_by_key[split][client_id]
                for split in MODEL_SPLITS
            },
            records_by_key,
            raw_root,
        )
    full_assignments = {
        MODEL_SPLIT[raw_split]: [
            str(record["image_key"])
            for record in retained_by_raw_split[raw_split]
        ]
        for raw_split in RAW_SPLITS
    }
    _verify_view(
        yolo_root / "full", full_assignments, records_by_key, raw_root
    )

    train_groups = {
        str(record["source_group_id"])
        for record in retained_by_raw_split["train"]
    }
    test_groups = {
        str(record["source_group_id"])
        for record in retained_by_raw_split["test-dev"]
    }
    source_overlap = train_groups & test_groups
    if source_overlap:
        raise ValueError(
            "Source-clean holdout is invalid; train/test groups overlap: "
            f"{sorted(source_overlap)[:5]}"
        )

    clients = split_manifest["clients"]
    client_sizes = [
        int(client["splits"]["train"]["num_images"]) for client in clients
    ]
    client_eval_sizes = [
        {
            split: int(client["splits"][split]["num_images"])
            for split in ("val", "test")
        }
        for client in clients
    ]
    client_mia_excluded_test_files = [[] for _ in clients]
    client_mia_source_audit = [
        {
            "policy": MIA_SOURCE_POLICY,
            "raw_test_images": int(client["splits"]["test"]["num_images"]),
            "excluded_source_overlap_images": 0,
            "eligible_nonmember_images": int(
                client["splits"]["test"]["num_images"]
            ),
            "member_nonmember_source_group_intersection": 0,
        }
        for client in clients
    ]
    split_metadata = {
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET_NAME,
        "dataset_id": DATASET_ID,
        "protocol_id": PROTOCOL_ID,
        "metric_scope": METRIC_SCOPE,
        "data_root": str(raw_root),
        "protocol_root": str(split_file.parent.parent),
        "split_tag": tag,
        "num_clients": int(cli["num_clients"]),
        "seed": int(cli["partition_seed"]),
        "partition_seed": int(cli["partition_seed"]),
        "partition": str(cli["partition"]),
        "dirichlet_alpha": (
            float(cli["alpha"]) if cli["partition"] == "dirichlet" else None
        ),
        "partition_algorithm": PARTITION_ALGORITHMS[str(cli["partition"])],
        "class_names": list(CLASS_NAMES),
        "cat_id_to_label": {
            str(category): category - 1 for category in range(1, 11)
        },
        "min_bbox_area": 0.0,
        "min_bbox_side": 0.0,
        "source_split_policy": "exclusive_highest_evaluation_priority_v1",
        "split_counts": _split_counts(coco_by_split),
        "realized_partition_statistics": _realized_statistics(split_manifest),
        "quantity_balance": split_manifest["quantity_balance"],
        "dataset_manifest_sha256": dataset_sha256,
        "common_test_selection_sha256": dataset_state[
            "common_test_selection_sha256"
        ],
        "logical_yolo_tree_sha256": split_manifest[
            "logical_yolo_tree_sha256"
        ],
        "holdout_audit": dataset_manifest["holdout_audit"],
    }
    return {
        "train_coco": coco_by_split["train"],
        "client_splits": assignments_by_id["train"],
        "client_yamls": [
            str(yolo_root / f"client_{client_id}" / "dataset.yaml")
            for client_id in range(int(cli["num_clients"]))
        ],
        "client_sizes": client_sizes,
        "client_eval_sizes": client_eval_sizes,
        "full_yaml": str(yolo_root / "full" / "dataset.yaml"),
        "class_names": list(CLASS_NAMES),
        "num_train_images": len(coco_by_split["train"]["images"]),
        "split_metadata": split_metadata,
        "split_manifest_sha256": split_sha256,
        "client_mia_excluded_test_files": client_mia_excluded_test_files,
        "client_mia_source_audit": client_mia_source_audit,
    }


def prepare_data(args) -> dict:
    """Compatibility entry point used by ``main.py``."""
    return prepare_visdrone_data(args)


__all__ = ["prepare_data", "prepare_visdrone_data"]
