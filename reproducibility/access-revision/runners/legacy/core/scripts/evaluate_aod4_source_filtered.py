#!/usr/bin/env python3
"""Read-only AOD-4 source-filtered evaluation of the 12 primary FL endpoints.

The training, validation selection, and checkpoint files are immutable inputs.
This script reconstructs the schema-v7 key/hash source components, removes the
205 official-test images whose component also occurs in train or validation,
and evaluates the already selected checkpoints on the remaining 2,036 images.

Nothing below calls ``prepare_data()``, ``main.py --resume``, or any training
entry point.  YOLO labels and caches are created only inside a temporary
directory.  Persistent files are written only below ``--output-dir``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import random
import re
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Optional, Sequence


sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SEEDS = (42, 43, 44)
METRICS = ("AP", "AP50", "AP75")
CLASS_NAMES = ("airplane", "bird", "drone", "helicopter")
EXPECTED_RAW_TEST_IMAGES = 2241
EXPECTED_EXCLUDED_TEST_IMAGES = 205
EXPECTED_FILTERED_TEST_IMAGES = 2036
EXPECTED_CHECKPOINTS = 12
EXPECTED_RAW_TEST_SUPPORT = {
    "images": 2241,
    "annotations": 3171,
    "background_images": 56,
    "class_annotations": {
        "airplane": 767,
        "bird": 821,
        "drone": 796,
        "helicopter": 787,
    },
}
FILTER_POLICY = (
    "exclude_official_test_images_whose_key_hash_source_component_occurs_"
    "in_official_train_or_validation"
)
IDENTITY_POLICY = "roboflow_source_key_or_exact_sha256_connected_components"
OUTPUT_SCHEMA_VERSION = 1
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
RUNTIME_SOURCE_FILES = (
    "scripts/evaluate_aod4_source_filtered.py",
    "data/dataset.py",
    "trainers/trainer.py",
    "trainers/fl_server.py",
    "utils/dataset_paths.py",
    "models/rtdetr_lora.py",
    "models/lora.py",
)
FEDERATED_PAYLOAD_POLICIES = {
    "full_ft": "global_full_model_state",
    "lora": "global_A_B_plus_global_task_head",
    "fedsa_lora": "global_A_plus_global_task_head__local_B",
    "fixed_share_b_lora": "global_B_plus_global_task_head__local_A",
}
SHARED_FACTOR_ROLES = {
    "full_ft": None,
    "lora": "A+B",
    "fedsa_lora": "A",
    "fixed_share_b_lora": "B",
}


class FilteredEvaluationError(RuntimeError):
    """A fail-closed input, protocol, or evaluation-contract error."""


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    experiment_name: str
    local_factor_role: Optional[str]
    rank: Optional[int]


METHODS = (
    MethodSpec("full_ft", "FedAvg-FT", "fl_full_ft_a0.4", None, None),
    MethodSpec("lora", "FedLoRA-AB", "fl_lora_r8_a0.4", None, 8),
    MethodSpec("fedsa_lora", "FedLoRA-A", "fl_fedsa_lora_r8_a0.4", "B", 8),
    MethodSpec(
        "fixed_share_b_lora",
        "FedLoRA-B",
        "fl_fixed_share_b_lora_r8_a0.4",
        "A",
        8,
    ),
)
METHOD_BY_KEY = {item.key: item for item in METHODS}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _runtime_contract() -> dict:
    """Bind cached evidence to the exact evaluation code and core runtime."""
    try:
        versions = {
            name: importlib_metadata.version(name)
            for name in ("numpy", "torch", "ultralytics")
        }
    except importlib_metadata.PackageNotFoundError as error:
        raise FilteredEvaluationError(
            f"Cannot identify the evaluation runtime: {error}"
        ) from error

    sources = {}
    for relative in RUNTIME_SOURCE_FILES:
        path = _require_file(PROJECT_ROOT / relative, f"runtime source {relative}")
        sources[relative] = {
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    payload = {
        "schema_version": 1,
        "python": platform.python_version(),
        "dependencies": versions,
        "sources": sources,
    }
    payload["contract_sha256"] = json_sha256(payload)
    return payload


def _absolute_path_pointers(value: Any, pointer: str = "") -> list[str]:
    """Return JSON pointers whose string values are absolute local paths."""
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            found.extend(_absolute_path_pointers(child, f"{pointer}/{escaped}"))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_absolute_path_pointers(child, f"{pointer}/{index}"))
    elif isinstance(value, str):
        if value.startswith(("/", "file://")) or _WINDOWS_ABSOLUTE_PATH.match(value):
            found.append(pointer or "/")
    return found


def _assert_path_free_json(payload: Any, label: str) -> None:
    pointers = _absolute_path_pointers(payload)
    if pointers:
        raise FilteredEvaluationError(
            f"{label} contains absolute local path value(s): {pointers[:10]}"
        )


def _atomic_json(path: Path, payload: Any) -> None:
    _assert_path_free_json(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(
            payload,
            stream,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _load_json(path: Path, label: str) -> dict:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FilteredEvaluationError(f"Cannot read {label}: {path}: {error}") from error
    if not isinstance(value, dict):
        raise FilteredEvaluationError(f"{label} must be a JSON object: {path}")
    return value


def _require_file(path: Path, label: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as error:
        raise FilteredEvaluationError(f"Missing {label}: {path}") from error
    if not resolved.is_file():
        raise FilteredEvaluationError(f"{label} is not a regular file: {path}")
    return resolved


def _require_directory(path: Path, label: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as error:
        raise FilteredEvaluationError(f"Missing {label}: {path}") from error
    if not resolved.is_dir():
        raise FilteredEvaluationError(f"{label} is not a directory: {path}")
    return resolved


def _relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def validate_output_location(
    output_dir: Path,
    *,
    results_root: Path,
    data_root: Path,
    split_dir: Path,
) -> Path:
    output = output_dir.expanduser().resolve()
    protected = {
        "results root": results_root.resolve(),
        "raw data root": data_root.resolve(),
        "split directory": split_dir.resolve(),
    }
    conflicts = [
        label
        for label, root in protected.items()
        if _relative_to(output, root) or _relative_to(root, output)
    ]
    if conflicts:
        raise FilteredEvaluationError(
            f"Output directory must be separate from primary inputs; inside {conflicts}: "
            f"{output}"
        )
    return output


def _normalized_name(value: Any) -> str:
    name = str(value).replace("\\", "/")
    pure = PurePosixPath(name)
    if (
        pure.is_absolute()
        or _WINDOWS_ABSOLUTE_PATH.match(name)
        or not pure.parts
        or any(part in ("", ".", "..") for part in pure.parts)
    ):
        raise FilteredEvaluationError(f"Unsafe dataset filename: {value!r}")
    return pure.as_posix()


def partition_test_by_source_overlap(
    coco_by_split: Mapping[str, dict],
    *,
    source_group_field: str,
) -> dict:
    """Return a deterministic test keep/exclude partition by source component."""
    required = {"train", "val", "test"}
    if set(coco_by_split) != required:
        raise FilteredEvaluationError(
            f"Source catalog must contain exactly {sorted(required)}"
        )
    train_val_groups = set()
    for split in ("train", "val"):
        for image in coco_by_split[split].get("images", []):
            group = image.get(source_group_field)
            if not isinstance(group, str) or not group:
                raise FilteredEvaluationError(
                    f"{split} image {image.get('id')} has no source component"
                )
            train_val_groups.add(group)

    keep_rows, excluded_rows = [], []
    observed_ids = set()
    for image in coco_by_split["test"].get("images", []):
        image_id = int(image["id"])
        if image_id in observed_ids:
            raise FilteredEvaluationError(f"Duplicate test image id: {image_id}")
        observed_ids.add(image_id)
        group = image.get(source_group_field)
        if not isinstance(group, str) or not group:
            raise FilteredEvaluationError(f"Test image {image_id} has no source component")
        row = {
            "image_id": image_id,
            "file_name": _normalized_name(image["file_name"]),
            "source_group_id": group,
        }
        (excluded_rows if group in train_val_groups else keep_rows).append(row)

    keep_rows.sort(key=lambda row: (row["file_name"], row["image_id"]))
    excluded_rows.sort(key=lambda row: (row["file_name"], row["image_id"]))
    kept_ids = {row["image_id"] for row in keep_rows}
    excluded_ids = {row["image_id"] for row in excluded_rows}
    if kept_ids & excluded_ids or len(kept_ids | excluded_ids) != len(observed_ids):
        raise FilteredEvaluationError("Filtered test partition is not an exact partition")
    if {
        row["source_group_id"] for row in keep_rows
    } & train_val_groups:
        raise FilteredEvaluationError("Retained test set still overlaps train/validation")
    if any(row["source_group_id"] not in train_val_groups for row in excluded_rows):
        raise FilteredEvaluationError("Excluded test set contains a non-overlap image")

    canonical = {
        "policy": FILTER_POLICY,
        "identity_policy": IDENTITY_POLICY,
        "raw_test_images": len(observed_ids),
        "excluded_test_images": len(excluded_rows),
        "filtered_test_images": len(keep_rows),
        "retained": keep_rows,
        "excluded": excluded_rows,
    }
    canonical["selection_sha256"] = json_sha256(canonical)
    return canonical


def enforce_real_filter_gate(selection: Mapping[str, Any]) -> None:
    observed = (
        int(selection.get("raw_test_images", -1)),
        int(selection.get("excluded_test_images", -1)),
        int(selection.get("filtered_test_images", -1)),
    )
    expected = (
        EXPECTED_RAW_TEST_IMAGES,
        EXPECTED_EXCLUDED_TEST_IMAGES,
        EXPECTED_FILTERED_TEST_IMAGES,
    )
    if observed != expected:
        raise FilteredEvaluationError(
            f"AOD-4 source-filter gate mismatch: observed={observed}, expected={expected}"
        )


def _metric_triplet(value: Mapping[str, Any], label: str) -> dict:
    output = {}
    for metric in METRICS:
        try:
            number = float(value[metric])
        except (KeyError, TypeError, ValueError) as error:
            raise FilteredEvaluationError(f"{label} has invalid {metric}") from error
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise FilteredEvaluationError(f"{label} {metric} outside [0,1]: {number}")
        output[metric] = number
    return output


def _delta_triplet(value: Mapping[str, Any], label: str) -> dict:
    output = {}
    for metric in METRICS:
        try:
            number = float(value[metric])
        except (KeyError, TypeError, ValueError) as error:
            raise FilteredEvaluationError(f"{label} has invalid {metric}") from error
        if not math.isfinite(number) or not -1.0 <= number <= 1.0:
            raise FilteredEvaluationError(f"{label} {metric} outside [-1,1]: {number}")
        output[metric] = number
    return output


def _expected_compatibility(seed: int, spec: MethodSpec) -> dict:
    uses_lora = spec.key != "full_ft"
    return {
        "fl_method": spec.key,
        "model_name": "rtdetr-l",
        "num_classes": 4,
        "num_clients": 3,
        "fl_rounds": 20,
        "local_epochs": 5,
        "batch_size": 8,
        "img_size": 640,
        "num_workers": 4,
        "lr": 0.0001 if spec.key == "full_ft" else 0.0003,
        "head_lr": 0.0001,
        "backbone_lr_ratio": 0.1,
        "weight_decay": 0.0001,
        "warmup_epochs": 5.0,
        "min_lr_ratio": 0.01,
        "grad_clip_norm": 0.1,
        "close_mosaic_epochs": 10,
        "fedprox_mu": 0.0,
        "reset_optimizer_each_round": True,
        "amp": False,
        "seed": seed,
        "partition_seed": seed,
        "partition": "dirichlet",
        "dirichlet_alpha": 0.4,
        "lora_rank": spec.rank,
        "lora_alpha": 16.0 if uses_lora else None,
        "lora_dropout": 0.0 if uses_lora else None,
        "apply_lora_backbone": True if uses_lora else None,
        "apply_lora_decoder": True if uses_lora else None,
        "backbone_min_channels": 64 if uses_lora else None,
    }


def _sample_mean_sd(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise FilteredEvaluationError("Cannot summarize an empty metric sequence")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return float(mean), 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return float(mean), float(math.sqrt(variance))


def summarize_cells(cells: Sequence[Mapping[str, Any]]) -> dict:
    """Validate and summarize exactly one cell per seed and primary method."""
    expected = {(seed, method.key) for seed in SEEDS for method in METHODS}
    observed = []
    for cell in cells:
        observed.append((int(cell["seed"]), str(cell["method"])))
    if len(observed) != EXPECTED_CHECKPOINTS or set(observed) != expected:
        raise FilteredEvaluationError(
            "Filtered evaluation must contain exactly the 12 primary cells; "
            f"missing={sorted(expected - set(observed))}, "
            f"extra={sorted(set(observed) - expected)}, duplicates={len(observed)-len(set(observed))}"
        )
    selection_hashes = {str(cell["filter_selection_sha256"]) for cell in cells}
    if len(selection_hashes) != 1:
        raise FilteredEvaluationError("Cells were evaluated on different filtered subsets")

    methods = []
    for spec in METHODS:
        rows = sorted(
            (cell for cell in cells if cell["method"] == spec.key),
            key=lambda cell: int(cell["seed"]),
        )
        summary = {
            "method": spec.key,
            "display_name": spec.display_name,
            "seeds": [int(row["seed"]) for row in rows],
        }
        for scope in ("filtered_common_macro", "official_common_macro", "filtered_minus_official"):
            summary[scope] = {}
            for metric in METRICS:
                values = [float(row[scope][metric]) for row in rows]
                mean, sample_sd = _sample_mean_sd(values)
                summary[scope][metric] = {
                    "mean": mean,
                    "sample_sd": sample_sd,
                    "values": values,
                }
        for summary_key, cell_key in (
            ("filtered_common_per_class", "filtered_common_per_class_macro"),
            ("official_common_per_class", "official_common_per_class_macro"),
            ("filtered_minus_official_per_class", "filtered_minus_official_per_class"),
        ):
            summary[summary_key] = {}
            for class_name in CLASS_NAMES:
                summary[summary_key][class_name] = {}
                for metric in METRICS:
                    values = [float(row[cell_key][class_name][metric]) for row in rows]
                    mean, sample_sd = _sample_mean_sd(values)
                    summary[summary_key][class_name][metric] = {
                        "mean": mean,
                        "sample_sd": sample_sd,
                        "values": values,
                    }
                if cell_key != "filtered_minus_official_per_class":
                    supports = {
                        int(row[cell_key][class_name]["support"]) for row in rows
                    }
                    if len(supports) != 1:
                        raise FilteredEvaluationError(
                            f"{spec.display_name}: {class_name} support differs across seeds"
                        )
                    summary[summary_key][class_name]["support"] = next(iter(supports))
        methods.append(summary)

    order_by_seed = []
    for seed in SEEDS:
        rows = [cell for cell in cells if int(cell["seed"]) == seed]
        ordered = sorted(
            rows,
            key=lambda cell: (-float(cell["filtered_common_macro"]["AP"]), cell["method"]),
        )
        order_by_seed.append({
            "seed": seed,
            "descending_filtered_common_AP": [row["display_name"] for row in ordered],
        })
    mean_order = sorted(
        methods,
        key=lambda row: (-float(row["filtered_common_macro"]["AP"]["mean"]), row["method"]),
    )
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "metric_scale": "0_to_1",
        "method_summaries": methods,
        "ordering": {
            "per_seed": order_by_seed,
            "descending_mean_filtered_common_AP": [
                row["display_name"] for row in mean_order
            ],
            "same_order_all_seeds": len({
                tuple(row["descending_filtered_common_AP"]) for row in order_by_seed
            }) == 1,
        },
        "filter_selection_sha256": next(iter(selection_hashes)),
    }


def _load_release_contract(release_spec_path: Path, checkpoint_index_path: Path) -> dict:
    release = _load_json(release_spec_path, "paper-core release specification")
    if release.get("status") != "public_identities_pinned":
        raise FilteredEvaluationError("Paper-core release identities are not pinned")
    if int(release.get("expected_record_count", -1)) != EXPECTED_CHECKPOINTS:
        raise FilteredEvaluationError("Paper-core release does not contain 12 checkpoints")
    index_contract = release.get("checkpoint_index")
    if not isinstance(index_contract, dict):
        raise FilteredEvaluationError("Release specification has no checkpoint-index contract")
    expected_hash = str(index_contract.get("sha256", "")).lower()
    actual_hash = sha256_file(checkpoint_index_path)
    if actual_hash != expected_hash:
        raise FilteredEvaluationError(
            f"Checkpoint index SHA-256 mismatch: expected={expected_hash}, actual={actual_hash}"
        )
    protocol = release.get("protocol", {})
    required_protocol = {
        "mode": "fl",
        "partition": "dirichlet",
        "dirichlet_alpha": 0.4,
        "client_count": 3,
        "training_seeds": list(SEEDS),
        "partition_seed_equals_training_seed": True,
        "lora_rank": 8,
        "lora_targets": "backbone_and_decoder",
    }
    if protocol != required_protocol:
        raise FilteredEvaluationError("Paper-core release protocol changed")
    return release


def _select_checkpoint_records(index: Mapping[str, Any]) -> dict[tuple[int, str], dict]:
    records = index.get("records")
    if not isinstance(records, list):
        raise FilteredEvaluationError("Checkpoint index has no records list")
    selected = {}
    for seed in SEEDS:
        for spec in METHODS:
            experiment_id = f"seed_{seed}/{spec.experiment_name}"
            matches = [record for record in records if record.get("experiment_id") == experiment_id]
            if len(matches) != 1:
                raise FilteredEvaluationError(
                    f"Expected one checkpoint-index record for {experiment_id}, got {len(matches)}"
                )
            record = matches[0]
            checks = {
                "mode": (record.get("mode"), "fl"),
                "method": (record.get("method"), spec.key),
                "partition": (record.get("partition"), "dirichlet"),
                "partition_seed": (int(record.get("partition_seed", -1)), seed),
                "training_seed": (int(record.get("training_seed", -1)), seed),
                "rank": (record.get("rank"), spec.rank),
            }
            mismatches = {key: values for key, values in checks.items() if values[0] != values[1]}
            if mismatches:
                raise FilteredEvaluationError(
                    f"Checkpoint-index protocol mismatch for {experiment_id}: {mismatches}"
                )
            selected[(seed, spec.key)] = record
    if len(selected) != EXPECTED_CHECKPOINTS:
        raise FilteredEvaluationError("Checkpoint-index primary selection is incomplete")
    return selected


def _snapshot_files(paths: Iterable[Path]) -> dict:
    output = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        value = path.stat()
        output[str(path)] = {
            "bytes": int(value.st_size),
            "mtime_ns": int(value.st_mtime_ns),
            "ctime_ns": int(value.st_ctime_ns),
            "mode": stat.S_IMODE(value.st_mode),
            "sha256": sha256_file(path),
        }
    return output


def _snapshot_file_stats(paths: Iterable[Path]) -> dict:
    """Record cheap mutation signals for already content-hashed image files."""
    output = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        value = path.stat()
        output[str(path)] = {
            "bytes": int(value.st_size),
            "mtime_ns": int(value.st_mtime_ns),
            "ctime_ns": int(value.st_ctime_ns),
            "mode": stat.S_IMODE(value.st_mode),
        }
    return output


def _assert_snapshot_unchanged(snapshot: Mapping[str, Mapping[str, Any]]) -> None:
    changed = []
    for raw_path, expected in snapshot.items():
        path = Path(raw_path)
        if not path.is_file():
            changed.append({"path": raw_path, "status": "missing"})
            continue
        value = path.stat()
        actual = {
            "bytes": int(value.st_size),
            "mtime_ns": int(value.st_mtime_ns),
            "ctime_ns": int(value.st_ctime_ns),
            "mode": stat.S_IMODE(value.st_mode),
            "sha256": sha256_file(path),
        }
        if actual != expected:
            changed.append({"path": raw_path, "status": "changed"})
    if changed:
        raise FilteredEvaluationError(
            "Primary input changed during filtered evaluation: "
            + json.dumps(changed, sort_keys=True)
        )


def _assert_file_stats_unchanged(snapshot: Mapping[str, Mapping[str, Any]]) -> None:
    changed = []
    for raw_path, expected in snapshot.items():
        path = Path(raw_path)
        if not path.is_file():
            changed.append({"path": raw_path, "status": "missing"})
            continue
        value = path.stat()
        actual = {
            "bytes": int(value.st_size),
            "mtime_ns": int(value.st_mtime_ns),
            "ctime_ns": int(value.st_ctime_ns),
            "mode": stat.S_IMODE(value.st_mode),
        }
        if actual != expected:
            changed.append({"path": raw_path, "status": "changed"})
    if changed:
        raise FilteredEvaluationError(
            "Raw test image changed during filtered evaluation: "
            + json.dumps(changed, sort_keys=True)
        )


def _manifest_path(split_dir: Path, seed: int) -> Path:
    return split_dir / f"split_official_v6_dirichlet_a0.4_c3_s{seed}.json"


def _validate_manifests(
    split_dir: Path,
    records: Mapping[tuple[int, str], Mapping[str, Any]],
) -> tuple[dict[int, dict], dict[int, str]]:
    manifests, digests = {}, {}
    source_inventory_hashes = set()
    source_inventory_payloads = set()
    annotation_identities = set()
    for seed in SEEDS:
        path = _require_file(_manifest_path(split_dir, seed), f"seed-{seed} split manifest")
        digest = sha256_file(path)
        manifests[seed] = _load_json(path, f"seed-{seed} split manifest")
        digests[seed] = digest
        expected = {str(records[(seed, spec.key)].get("split_manifest_sha256", "")) for spec in METHODS}
        if expected != {digest}:
            raise FilteredEvaluationError(
                f"Seed {seed} checkpoint records disagree with split manifest: {expected} vs {digest}"
            )
        metadata = manifests[seed].get("metadata")
        if not isinstance(metadata, dict):
            raise FilteredEvaluationError(f"Seed {seed} manifest lacks metadata")
        checks = {
            "schema_version": (metadata.get("schema_version"), 7),
            "partition": (metadata.get("partition"), "dirichlet"),
            "dirichlet_alpha": (float(metadata.get("dirichlet_alpha", float("nan"))), 0.4),
            "num_clients": (int(metadata.get("num_clients", -1)), 3),
            "seed": (int(metadata.get("seed", -1)), seed),
            "source_split_policy": (metadata.get("source_split_policy"), "official_aod4_v6"),
            "source_identity_policy": (metadata.get("source_identity_policy"), IDENTITY_POLICY),
            "class_names": (tuple(metadata.get("class_names", ())), CLASS_NAMES),
        }
        mismatches = {key: pair for key, pair in checks.items() if pair[0] != pair[1]}
        if mismatches:
            raise FilteredEvaluationError(f"Seed {seed} manifest protocol mismatch: {mismatches}")
        inventory = metadata.get("source_hash_inventory")
        if not isinstance(inventory, dict):
            raise FilteredEvaluationError(f"Seed {seed} has no source hash inventory")
        source_inventory_hashes.add(str(inventory.get("inventory_sha256", "")))
        source_inventory_payloads.add(json_sha256(inventory))
        annotation_identities.add(json_sha256(metadata.get("annotation_sha256", {})))
    if (
        len(source_inventory_hashes) != 1
        or len(source_inventory_payloads) != 1
        or len(annotation_identities) != 1
    ):
        raise FilteredEvaluationError(
            "Seed manifests do not share the same raw source inventory/annotations"
        )
    return manifests, digests


def _load_source_catalog(manifest: dict, data_root: Path) -> tuple[dict, dict, dict]:
    """Reconstruct the immutable official catalog and cryptographically bind images."""
    from data.dataset import (
        SOURCE_GROUP_FIELD,
        apply_source_split_policy,
        canonicalize_aod4_categories,
        filter_annotations,
        image_tree_sha256,
        load_coco_annotations,
        validate_source_hash_inventory,
    )

    metadata = manifest["metadata"]
    canonical = {}
    annotation_paths = {}
    for split in ("train", "val", "test"):
        annotation_path = _require_file(
            data_root / split / "_annotations.coco.json", f"{split} annotation"
        )
        if sha256_file(annotation_path) != metadata["annotation_sha256"][split]:
            raise FilteredEvaluationError(f"{split} annotation SHA-256 differs from manifest")
        raw = load_coco_annotations(str(annotation_path))
        canonical[split], _ = canonicalize_aod4_categories(raw)
        annotation_paths[split] = annotation_path

    inventory = metadata["source_hash_inventory"]
    inventory_maps = validate_source_hash_inventory(canonical, inventory)
    selected, audit = apply_source_split_policy(
        canonical, inventory, policy=metadata["source_split_policy"]
    )
    if audit != metadata.get("cross_split_source_audit"):
        raise FilteredEvaluationError("Reconstructed source audit differs from manifest")
    selected = {
        split: filter_annotations(
            selected[split],
            float(metadata["min_bbox_area"]),
            float(metadata["min_bbox_side"]),
            drop_empty_images=False,
        )
        for split in ("train", "val", "test")
    }
    for split in ("train", "val", "test"):
        actual = image_tree_sha256(selected[split], str(data_root / split))
        expected = inventory["per_split_image_tree_sha256"][split]
        if actual != expected:
            raise FilteredEvaluationError(
                f"{split} raw image tree differs from immutable inventory"
            )

    selection = partition_test_by_source_overlap(
        selected, source_group_field=SOURCE_GROUP_FIELD
    )
    enforce_real_filter_gate(selection)
    # Add content hashes only after the exact membership gate.  This makes the
    # published selection identity independent of local absolute paths.
    for key in ("retained", "excluded"):
        for row in selection[key]:
            row["image_sha256"] = inventory_maps["test"][row["image_id"]]["sha256"]
    unsigned = {key: value for key, value in selection.items() if key != "selection_sha256"}
    selection["selection_sha256"] = json_sha256(unsigned)
    return selected, selection, annotation_paths


def _filtered_coco(test_coco: dict, keep_ids: set[int]) -> dict:
    value = {
        key: test_coco[key]
        for key in test_coco
        if key not in ("images", "annotations")
    }
    value["images"] = [
        image for image in test_coco["images"] if int(image["id"]) in keep_ids
    ]
    value["annotations"] = [
        annotation
        for annotation in test_coco["annotations"]
        if int(annotation["image_id"]) in keep_ids
    ]
    if len(value["images"]) != len(keep_ids):
        raise FilteredEvaluationError("Filtered COCO image count differs from selection")
    return value


def _support_summary(coco: dict) -> dict:
    category_names = {int(row["id"]): str(row["name"]) for row in coco["categories"]}
    counts = {name: 0 for name in CLASS_NAMES}
    annotated = set()
    for annotation in coco["annotations"]:
        name = category_names[int(annotation["category_id"])]
        counts[name] += 1
        annotated.add(int(annotation["image_id"]))
    return {
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "background_images": len(coco["images"]) - len(annotated),
        "class_annotations": counts,
    }


def _write_test_view(coco: dict, image_root: Path, output_dir: Path) -> Path:
    from data.dataset import coco_to_yolo_labels, create_dataset_yaml

    for image in coco["images"]:
        _normalized_name(image["file_name"])
    category_ids = sorted(int(row["id"]) for row in coco["categories"])
    category_names = {
        int(row["id"]): str(row["name"]) for row in coco["categories"]
    }
    observed_names = tuple(category_names[category_id] for category_id in category_ids)
    if observed_names != CLASS_NAMES:
        raise FilteredEvaluationError(
            f"Canonical category order changed: {observed_names} != {CLASS_NAMES}"
        )
    category_map = {category_id: offset for offset, category_id in enumerate(category_ids)}
    image_dir = coco_to_yolo_labels(
        coco,
        str(image_root),
        str(output_dir),
        image_ids=sorted(int(image["id"]) for image in coco["images"]),
        cat_id_to_label=category_map,
    )
    return Path(create_dataset_yaml(
        str(output_dir), image_dir, image_dir, image_dir, list(CLASS_NAMES)
    ))


def _args_from_checkpoint(
    compatibility: Mapping[str, Any],
    *,
    data_root: Path,
    split_file: Path,
    model_weights: Path,
    device: str,
) -> SimpleNamespace:
    values = dict(compatibility)
    required = {
        "fl_method", "model_name", "num_classes", "num_clients", "fl_rounds",
        "local_epochs", "batch_size", "img_size", "num_workers", "lr", "head_lr",
        "backbone_lr_ratio", "weight_decay", "warmup_epochs", "min_lr_ratio",
        "grad_clip_norm", "close_mosaic_epochs", "fedprox_mu",
        "reset_optimizer_each_round", "amp", "seed", "partition_seed",
        "partition", "dirichlet_alpha", "lora_rank", "lora_alpha", "lora_dropout",
        "apply_lora_backbone", "apply_lora_decoder", "backbone_min_channels",
    }
    missing = sorted(required - set(values))
    if missing:
        raise FilteredEvaluationError(f"Checkpoint compatibility is incomplete: {missing}")
    values.update({
        "dataset": "aod4",
        "data_root": str(data_root),
        "split_file": str(split_file),
        "model_weights": str(model_weights),
        "device": device,
        "min_bbox_area": 0.0,
        "min_bbox_side": 0.0,
        "rehash_source_images": False,
        "run_mia": False,
        "cross_client_eval": False,
        "visualize_interval": 0,
        "vis_samples": 0,
        "mia_max_samples": 1000,
        "mia_calibration_fraction": 0.5,
        "patience": 0,
        "val_interval": 5,
    })
    return SimpleNamespace(**values)


def _validate_primary_result(
    payload: Mapping[str, Any],
    *,
    seed: int,
    spec: MethodSpec,
    split_sha256: str,
    checkpoint: Path,
) -> dict:
    checks = {
        "result_schema_version": (int(payload.get("result_schema_version", -1)), 2),
        "status": (payload.get("status"), "complete"),
        "mode": (payload.get("mode"), "fl"),
        "dataset": (payload.get("dataset", "aod4"), "aod4"),
        "fl_method": (payload.get("fl_method"), spec.key),
        "seed": (int(payload.get("seed", -1)), seed),
        "partition_seed": (int(payload.get("partition_seed", -1)), seed),
        "partition": (payload.get("partition"), "dirichlet"),
        "num_clients": (int(payload.get("num_clients", -1)), 3),
        "rounds_planned": (int(payload.get("rounds_planned", -1)), 20),
        "rounds_executed": (int(payload.get("rounds_executed", -1)), 20),
        "local_epochs": (int(payload.get("local_epochs", -1)), 5),
        "lora_rank": (payload.get("lora_rank"), spec.rank),
        "apply_lora_backbone": (
            payload.get("apply_lora_backbone"),
            True if spec.rank is not None else None,
        ),
        "apply_lora_decoder": (
            payload.get("apply_lora_decoder"),
            True if spec.rank is not None else None,
        ),
        "federated_payload_policy": (
            payload.get("federated_payload_policy"),
            FEDERATED_PAYLOAD_POLICIES[spec.key],
        ),
        "shared_lora_factor_role": (
            payload.get("shared_lora_factor_role"),
            SHARED_FACTOR_ROLES[spec.key],
        ),
        "client_local_lora_factor_role": (
            payload.get("client_local_lora_factor_role"), spec.local_factor_role
        ),
    }
    try:
        alpha = float(payload.get("dirichlet_alpha"))
    except (TypeError, ValueError):
        alpha = float("nan")
    if alpha != 0.4:
        checks["dirichlet_alpha"] = (alpha, 0.4)
    stored_split = payload.get("split_manifest_sha256", payload.get("split_file_sha256"))
    checks["split_manifest_sha256"] = (str(stored_split).lower(), split_sha256)
    selection = payload.get("selection")
    if not isinstance(selection, dict):
        raise FilteredEvaluationError(f"{spec.display_name} seed {seed}: no selection block")
    checks.update({
        "selection.criterion": (
            selection.get("criterion"), "best_macro_client_local_val_AP"
        ),
        "selection.checkpoint": (
            Path(str(selection.get("checkpoint", ""))).name, checkpoint.name
        ),
    })
    try:
        selected_round = int(selection.get("round", -1))
    except (TypeError, ValueError):
        selected_round = -1
    if not 1 <= selected_round <= 20:
        checks["selection.round"] = (selected_round, "integer in [1,20]")
    mismatches = {key: pair for key, pair in checks.items() if pair[0] != pair[1]}
    if mismatches:
        raise FilteredEvaluationError(
            f"{spec.display_name} seed {seed}: primary result mismatch: {mismatches}"
        )
    official = payload.get("common_test")
    if not isinstance(official, dict):
        raise FilteredEvaluationError(f"{spec.display_name} seed {seed}: no common_test")
    return {
        "selection": selection,
        "official": official,
        "architecture": payload.get("architecture", {}),
    }


def _common_macro_triplet(value: Mapping[str, Any], label: str) -> dict:
    """Normalize raw FL metric summaries and the compact cached representation."""
    has_direct = all(metric in value for metric in METRICS)
    direct = _metric_triplet(value, f"{label} direct") if has_direct else None
    macro = value.get("macro")
    nested = None
    if isinstance(macro, Mapping):
        if all(isinstance(macro.get(metric), Mapping) for metric in METRICS):
            nested = _metric_triplet(
                {
                    metric: macro[metric].get("macro_mean")
                    for metric in METRICS
                },
                f"{label} nested macro_mean",
            )
        elif all(metric in macro for metric in METRICS):
            nested = _metric_triplet(macro, f"{label} compact macro")
    if direct is None and nested is None:
        raise FilteredEvaluationError(f"{label}: no valid common-test macro")
    if direct is not None and nested is not None:
        for metric in METRICS:
            if not math.isclose(
                direct[metric], nested[metric], rel_tol=0.0, abs_tol=1e-12
            ):
                raise FilteredEvaluationError(
                    f"{label}: direct/nested macro mismatch for {metric}"
                )
    reference = value.get("reference_metrics")
    if reference is not None:
        normalized_reference = _metric_triplet(reference, f"{label} reference")
        target = direct or nested
        for metric in METRICS:
            if not math.isclose(
                normalized_reference[metric], target[metric],
                rel_tol=0.0, abs_tol=1e-12,
            ):
                raise FilteredEvaluationError(
                    f"{label}: reference macro mismatch for {metric}"
                )
    return direct or nested


def _normalize_common(value: Mapping[str, Any], label: str) -> dict:
    rows = value.get("per_client_model")
    if not isinstance(rows, list) or len(rows) != 3:
        raise FilteredEvaluationError(f"{label}: expected three per-client model rows")
    normalized_rows = []
    class_supports = set()
    for expected_client, row in enumerate(rows):
        if int(row.get("client_id", -1)) != expected_client:
            raise FilteredEvaluationError(f"{label}: client rows are not ordered 0,1,2")
        metrics = row.get("metrics", row)
        class_support = metrics.get("class_support", {})
        per_class = metrics.get("per_class", {})
        normalized_per_class = {}
        for class_name in CLASS_NAMES:
            if class_name not in per_class:
                raise FilteredEvaluationError(
                    f"{label} client {expected_client}: missing per-class metrics for {class_name}"
                )
            normalized_per_class[class_name] = {
                **_metric_triplet(
                    per_class[class_name],
                    f"{label} client {expected_client} class {class_name}",
                ),
                "support": int(per_class[class_name].get("support", -1)),
            }
            if normalized_per_class[class_name]["support"] != int(
                class_support.get(class_name, -2)
            ):
                raise FilteredEvaluationError(
                    f"{label} client {expected_client}: support mismatch for {class_name}"
                )
        normalized_rows.append({
            "client_id": expected_client,
            **_metric_triplet(metrics, f"{label} client {expected_client}"),
            "per_class": normalized_per_class,
            "class_support": class_support,
        })
        class_supports.add(json_sha256(class_support))
    if len(class_supports) != 1:
        raise FilteredEvaluationError(f"{label}: endpoint class supports differ")
    return {
        "per_client_model": normalized_rows,
        "macro": _common_macro_triplet(value, f"{label} macro"),
        "class_support": normalized_rows[0]["class_support"],
    }


def _common_class_macro(common: Mapping[str, Any]) -> dict:
    output = {}
    rows = common["per_client_model"]
    for class_name in CLASS_NAMES:
        output[class_name] = {
            metric: sum(float(row["per_class"][class_name][metric]) for row in rows)
            / len(rows)
            for metric in METRICS
        }
        output[class_name]["support"] = int(common["class_support"][class_name])
    return output


def _require_class_support(
    common: Mapping[str, Any], expected: Mapping[str, int], label: str
) -> None:
    observed = common.get("class_support")
    try:
        normalized = {name: int(observed[name]) for name in CLASS_NAMES}
    except (KeyError, TypeError, ValueError) as error:
        raise FilteredEvaluationError(f"{label}: invalid class-support mapping") from error
    if normalized != dict(expected):
        raise FilteredEvaluationError(
            f"{label}: class support mismatch: observed={normalized}, expected={dict(expected)}"
        )


def _max_common_difference(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    differences = []
    for metric in METRICS:
        differences.append(abs(float(left["macro"][metric]) - float(right["macro"][metric])))
    for left_row, right_row in zip(left["per_client_model"], right["per_client_model"]):
        if left_row["client_id"] != right_row["client_id"]:
            raise FilteredEvaluationError("Cannot compare differently aligned endpoints")
        for metric in METRICS:
            differences.append(abs(float(left_row[metric]) - float(right_row[metric])))
        for class_name in CLASS_NAMES:
            for metric in METRICS:
                differences.append(abs(
                    float(left_row["per_class"][class_name][metric])
                    - float(right_row["per_class"][class_name][metric])
                ))
    return max(differences)


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass


@contextlib.contextmanager
def _isolated_runtime(root: Path):
    keys = (
        "YOLO_CONFIG_DIR",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
    )
    old = {key: os.environ.get(key) for key in keys}
    old_cwd = Path.cwd()
    values = {
        "YOLO_CONFIG_DIR": root / "ultralytics",
        "MPLCONFIGDIR": root / "matplotlib",
        "TORCH_HOME": root / "torch",
        "XDG_CACHE_HOME": root / "cache",
        "TRITON_CACHE_DIR": root / "triton",
        "CUDA_CACHE_PATH": root / "cuda",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _validated_cell_inputs(
    *,
    seed: int,
    spec: MethodSpec,
    record: Mapping[str, Any],
    results_root: Path,
    split_sha256: str,
) -> tuple[Path, str, dict, dict]:
    """Load no model, but fully bind a result and restricted checkpoint payload."""
    import torch

    experiment_dir = results_root / f"seed_{seed}" / spec.experiment_name
    checkpoint = _require_file(
        experiment_dir / "weights" / "best_federated.pt",
        f"{spec.display_name} seed-{seed} checkpoint",
    )
    result_path = _require_file(
        experiment_dir / "fl_results.json", f"{spec.display_name} seed-{seed} result"
    )
    expected_relative = (
        f"results/official_v6/seed_{seed}/{spec.experiment_name}/"
        "weights/best_federated.pt"
    )
    if record.get("historical_project_relative_path") != expected_relative:
        raise FilteredEvaluationError(
            f"Checkpoint-index path changed for {spec.display_name} seed {seed}"
        )
    checkpoint_sha = sha256_file(checkpoint)
    if (
        checkpoint_sha != str(record.get("sha256", "")).lower()
        or checkpoint.stat().st_size != int(record.get("bytes", -1))
    ):
        raise FilteredEvaluationError(
            f"Checkpoint identity mismatch for {spec.display_name} seed {seed}"
        )
    primary = _validate_primary_result(
        _load_json(result_path, f"{spec.display_name} seed-{seed} result"),
        seed=seed,
        spec=spec,
        split_sha256=split_sha256,
        checkpoint=checkpoint,
    )
    try:
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except Exception as error:
        raise FilteredEvaluationError(
            f"Restricted checkpoint load failed for {spec.display_name} seed {seed}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise FilteredEvaluationError("Checkpoint payload is not a dictionary")
    selection = primary["selection"]
    checks = {
        "schema_version": (int(payload.get("schema_version", -1)), 5),
        "checkpoint_kind": (payload.get("checkpoint_kind"), "federated_personalized"),
        "resume_capability": (
            payload.get("resume_capability"),
            "evaluation_only_no_optimizer_scheduler_or_rng_state",
        ),
        "dataset": (payload.get("dataset", "aod4"), "aod4"),
        "method": (payload.get("fl_method"), spec.key),
        "num_clients": (int(payload.get("num_clients", -1)), 3),
        "round": (int(payload.get("round", -1)), int(selection.get("round", -2))),
        "checkpoint_index.selected_at": (
            int(record.get("selected_at", -1)), int(selection.get("round", -2))
        ),
        "selection": (payload.get("selection"), selection.get("criterion")),
        "training_rounds_executed": (
            int(payload.get("training_rounds_executed", -1)), 20
        ),
        "split_manifest_sha256": (
            str(payload.get("split_manifest_sha256", "")).lower(), split_sha256
        ),
        "local_factor_role": (
            payload.get("local_lora_factor_role"), spec.local_factor_role
        ),
        "shared_factor_role": (
            payload.get("shared_lora_factor_role"), SHARED_FACTOR_ROLES[spec.key]
        ),
        "federated_payload_policy": (
            payload.get("federated_payload_policy"),
            FEDERATED_PAYLOAD_POLICIES[spec.key],
        ),
        "nonfloating_state_policy": (
            payload.get("nonfloating_state_policy"),
            "retain_previous_server_value",
        ),
        "class_names": (tuple(payload.get("class_names", ())), CLASS_NAMES),
    }
    mismatches = {key: pair for key, pair in checks.items() if pair[0] != pair[1]}
    if mismatches:
        raise FilteredEvaluationError(
            f"Checkpoint/result contract mismatch for {spec.display_name} seed {seed}: "
            f"{mismatches}"
        )
    compatibility = payload.get("compatibility")
    if not isinstance(compatibility, dict):
        raise FilteredEvaluationError("Checkpoint has no compatibility manifest")
    expected_compatibility = _expected_compatibility(seed, spec)
    compatibility_mismatches = {
        key: (compatibility.get(key), value)
        for key, value in expected_compatibility.items()
        if compatibility.get(key) != value
    }
    if compatibility_mismatches:
        raise FilteredEvaluationError(
            f"Checkpoint compatibility mismatch for {spec.display_name} seed {seed}: "
            f"{compatibility_mismatches}"
        )
    shared_state = payload.get("shared_state")
    if not isinstance(shared_state, dict) or not shared_state:
        raise FilteredEvaluationError(
            f"Checkpoint has no shared tensor state for {spec.display_name} seed {seed}"
        )
    sample_counts = payload.get("client_sample_counts")
    if (
        not isinstance(sample_counts, list)
        or len(sample_counts) != 3
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
               for value in sample_counts)
    ):
        raise FilteredEvaluationError(
            f"Checkpoint client sample counts are invalid for {spec.display_name} seed {seed}"
        )
    local_states = payload.get("local_personalized_states")
    if spec.local_factor_role is None:
        if local_states is not None:
            raise FilteredEvaluationError(
                f"{spec.display_name} unexpectedly contains personalized states"
            )
    elif (
        not isinstance(local_states, list)
        or len(local_states) != 3
        or any(not isinstance(state, dict) or not state for state in local_states)
    ):
        raise FilteredEvaluationError(
            f"{spec.display_name} must contain three nonempty local "
            f"{spec.local_factor_role} states"
        )
    return checkpoint, checkpoint_sha, primary, payload


def _evaluate_cell(
    *,
    seed: int,
    spec: MethodSpec,
    record: Mapping[str, Any],
    results_root: Path,
    split_path: Path,
    split_sha256: str,
    manifest: dict,
    model_weights: Path,
    data_root: Path,
    full_yaml: Path,
    filtered_yaml: Path,
    filter_selection_sha256: str,
    checkpoint_index_sha256: str,
    runtime_contract_sha256: str,
    device: str,
    verify_official_replay: bool,
    replay_tolerance: float,
    raw_class_support: Mapping[str, int],
    filtered_class_support: Mapping[str, int],
) -> dict:
    from trainers.fl_server import _apply_checkpoint, _evaluate_common_test, _new_client_models

    checkpoint, checkpoint_sha, primary, payload = _validated_cell_inputs(
        seed=seed,
        spec=spec,
        record=record,
        results_root=results_root,
        split_sha256=split_sha256,
    )
    compatibility = payload["compatibility"]
    args = _args_from_checkpoint(
        compatibility,
        data_root=data_root,
        split_file=split_path,
        model_weights=model_weights,
        device=device,
    )
    clients = sorted(manifest["clients"], key=lambda row: int(row["client_id"]))
    data_info = {
        "class_names": list(CLASS_NAMES),
        "client_sizes": [int(row["splits"]["train"]["num_images"]) for row in clients],
        "split_manifest_sha256": split_sha256,
        "split_metadata": manifest["metadata"],
        "full_yaml": str(filtered_yaml),
    }
    _set_seed(seed)
    client_models = _new_client_models(args, data_info)
    _apply_checkpoint(payload, client_models, args, data_info)
    observed_roles = [model.local_personalized_factor_role() for model in client_models]
    if observed_roles != [spec.local_factor_role] * 3:
        raise FilteredEvaluationError(
            f"Reconstructed role mismatch for {spec.display_name}: {observed_roles}"
        )

    official_replay = None
    replay_error = None
    if verify_official_replay:
        data_info["full_yaml"] = str(full_yaml)
        official_replay = _normalize_common(
            _evaluate_common_test(client_models, data_info, args),
            f"{spec.display_name} seed {seed} official replay",
        )
        archived = _normalize_common(
            primary["official"], f"{spec.display_name} seed {seed} archived official"
        )
        _require_class_support(
            official_replay, raw_class_support,
            f"{spec.display_name} seed {seed} official replay",
        )
        _require_class_support(
            archived, raw_class_support,
            f"{spec.display_name} seed {seed} archived official",
        )
        replay_error = _max_common_difference(official_replay, archived)
        if replay_error > replay_tolerance:
            raise FilteredEvaluationError(
                f"Official replay mismatch for {spec.display_name} seed {seed}: "
                f"max_abs_error={replay_error}, tolerance={replay_tolerance}"
            )
    else:
        archived = _normalize_common(
            primary["official"], f"{spec.display_name} seed {seed} archived official"
        )
        _require_class_support(
            archived, raw_class_support,
            f"{spec.display_name} seed {seed} archived official",
        )

    data_info["full_yaml"] = str(filtered_yaml)
    filtered = _normalize_common(
        _evaluate_common_test(client_models, data_info, args),
        f"{spec.display_name} seed {seed} filtered",
    )
    _require_class_support(
        filtered, filtered_class_support,
        f"{spec.display_name} seed {seed} filtered",
    )
    official_class_macro = _common_class_macro(archived)
    filtered_class_macro = _common_class_macro(filtered)
    class_delta = {
        class_name: {
            metric: float(filtered_class_macro[class_name][metric])
            - float(official_class_macro[class_name][metric])
            for metric in METRICS
        }
        for class_name in CLASS_NAMES
    }
    delta = {
        metric: float(filtered["macro"][metric]) - float(archived["macro"][metric])
        for metric in METRICS
    }
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": "pass",
        "seed": seed,
        "method": spec.key,
        "display_name": spec.display_name,
        "experiment_id": f"seed_{seed}/{spec.experiment_name}",
        "metric_scale": "0_to_1",
        "filter_selection_sha256": filter_selection_sha256,
        "runtime_contract_sha256": runtime_contract_sha256,
        "checkpoint": {
            "file_name": checkpoint.name,
            "bytes": checkpoint.stat().st_size,
            "sha256": checkpoint_sha,
            "checkpoint_index_sha256": checkpoint_index_sha256,
            "selection_criterion": payload["selection"],
            "selected_round": int(payload["round"]),
            "training_rounds_executed": int(payload["training_rounds_executed"]),
            "validation_reselected": False,
            "retrained": False,
        },
        "official_common_macro": archived["macro"],
        "official_common_per_class_macro": official_class_macro,
        "official_replay": {
            "enabled": verify_official_replay,
            "max_absolute_error": replay_error,
            "tolerance": replay_tolerance if verify_official_replay else None,
            "metrics": official_replay,
        },
        "filtered_common_macro": filtered["macro"],
        "filtered_common_per_class_macro": filtered_class_macro,
        "filtered_minus_official": delta,
        "filtered_minus_official_per_class": class_delta,
        "filtered_common": filtered,
    }


def _prepare_output(output_dir: Path, resume: bool) -> None:
    allowed_files = {
        "execution_contract.json",
        "runtime_contract.json",
        "source_filter_audit.json",
        "source_filter_selection.json",
        "preflight_report.json",
        "source_filtered_results.json",
        "source_filtered_summary.json",
        "source_filtered_individual_results.csv",
        "source_filtered_summary.csv",
        "SHA256SUMS",
    }
    if output_dir.exists():
        if not resume:
            raise FilteredEvaluationError(
                f"Output already exists; choose a new directory or pass --resume: {output_dir}"
            )
        if not output_dir.is_dir():
            raise FilteredEvaluationError(f"Output path is not a directory: {output_dir}")
        for child in output_dir.iterdir():
            if child.is_symlink():
                raise FilteredEvaluationError(
                    f"Resume output contains a forbidden symlink: {child}"
                )
            if child.name == "cells":
                if not child.is_dir():
                    raise FilteredEvaluationError(
                        f"Resume cells path is not a directory: {child}"
                    )
                for cell in child.iterdir():
                    if (
                        cell.is_symlink()
                        or not cell.is_file()
                        or not re.fullmatch(
                            r"seed_(42|43|44)__(full_ft|lora|fedsa_lora|fixed_share_b_lora)\.json",
                            cell.name,
                        )
                    ):
                        raise FilteredEvaluationError(
                            f"Resume cells directory has an unexpected entry: {cell}"
                        )
            elif child.name not in allowed_files or not child.is_file():
                raise FilteredEvaluationError(
                    f"Resume output contains an unexpected entry: {child}"
                )
    else:
        output_dir.mkdir(parents=True, mode=0o700)
    cells_dir = output_dir / "cells"
    if cells_dir.exists() and (cells_dir.is_symlink() or not cells_dir.is_dir()):
        raise FilteredEvaluationError(f"Unsafe cells directory: {cells_dir}")
    cells_dir.mkdir(exist_ok=True, mode=0o700)


def _bind_execution_contract(output_dir: Path, mode: str) -> dict:
    if mode not in ("preflight_only", "full_evaluation"):
        raise FilteredEvaluationError(f"Invalid execution mode: {mode!r}")
    contract = {"schema_version": 1, "mode": mode}
    path = output_dir / "execution_contract.json"
    if path.is_file():
        previous = _load_json(path, "execution contract")
        if previous != contract:
            raise FilteredEvaluationError(
                "Cannot resume an output directory created in a different mode"
            )
        return contract

    # A prior-version or manually populated directory has no trustworthy mode
    # binding.  Only a newly created directory containing the empty cells/
    # scaffold may receive its first contract.
    existing = []
    for child in output_dir.iterdir():
        if child.name == "cells" and child.is_dir() and not any(child.iterdir()):
            continue
        existing.append(child.name)
    if existing:
        raise FilteredEvaluationError(
            "Cannot resume an unbound nonempty output directory: "
            f"{sorted(existing)}"
        )
    _atomic_json(path, contract)
    return contract


def _cell_cache_contract(
    *, seed: int, spec: MethodSpec, filter_sha: str, checkpoint_sha: str,
    primary_result_sha: str, split_sha: str, model_sha: str, index_sha: str,
    verify_replay: bool, tolerance: float, runtime_contract_sha: str,
) -> dict:
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "seed": seed,
        "method": spec.key,
        "filter_selection_sha256": filter_sha,
        "checkpoint_sha256": checkpoint_sha,
        "primary_result_sha256": primary_result_sha,
        "split_manifest_sha256": split_sha,
        "pretrained_model_sha256": model_sha,
        "checkpoint_index_sha256": index_sha,
        "runtime_contract_sha256": runtime_contract_sha,
        "verify_official_replay": verify_replay,
        "replay_tolerance": tolerance,
    }


def _validate_cached_result(
    cached: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    seed: int,
    spec: MethodSpec,
    selected_round: int,
    selection_criterion: str,
    raw_class_support: Mapping[str, int],
    filtered_class_support: Mapping[str, int],
) -> dict:
    if (
        int(cached.get("schema_version", -1)) != OUTPUT_SCHEMA_VERSION
        or cached.get("status") != "pass"
        or cached.get("cache_contract") != dict(contract)
    ):
        raise FilteredEvaluationError("Cached cell envelope/contract differs")
    result = cached.get("result")
    if not isinstance(result, dict):
        raise FilteredEvaluationError("Cached cell has no result object")
    identity_checks = {
        "schema_version": (int(result.get("schema_version", -1)), OUTPUT_SCHEMA_VERSION),
        "status": (result.get("status"), "pass"),
        "seed": (int(result.get("seed", -1)), seed),
        "method": (result.get("method"), spec.key),
        "display_name": (result.get("display_name"), spec.display_name),
        "experiment_id": (
            result.get("experiment_id"), f"seed_{seed}/{spec.experiment_name}"
        ),
        "metric_scale": (result.get("metric_scale"), "0_to_1"),
        "filter_selection_sha256": (
            result.get("filter_selection_sha256"),
            contract["filter_selection_sha256"],
        ),
        "runtime_contract_sha256": (
            result.get("runtime_contract_sha256"),
            contract["runtime_contract_sha256"],
        ),
    }
    checkpoint = result.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise FilteredEvaluationError("Cached result has no checkpoint identity")
    identity_checks.update({
        "checkpoint.sha256": (
            checkpoint.get("sha256"), contract["checkpoint_sha256"]
        ),
        "checkpoint.index": (
            checkpoint.get("checkpoint_index_sha256"),
            contract["checkpoint_index_sha256"],
        ),
        "checkpoint.selection_criterion": (
            checkpoint.get("selection_criterion"), selection_criterion
        ),
        "checkpoint.selected_round": (
            int(checkpoint.get("selected_round", -1)), selected_round
        ),
        "checkpoint.training_rounds_executed": (
            int(checkpoint.get("training_rounds_executed", -1)), 20
        ),
        "checkpoint.validation_reselected": (
            checkpoint.get("validation_reselected"), False
        ),
        "checkpoint.retrained": (checkpoint.get("retrained"), False),
    })
    mismatches = {
        key: pair for key, pair in identity_checks.items() if pair[0] != pair[1]
    }
    if mismatches:
        raise FilteredEvaluationError(f"Cached cell identity mismatch: {mismatches}")

    official_macro = _metric_triplet(
        result.get("official_common_macro", {}), "cached official macro"
    )
    filtered_macro = _metric_triplet(
        result.get("filtered_common_macro", {}), "cached filtered macro"
    )
    delta = _delta_triplet(
        result.get("filtered_minus_official", {}), "cached filtered delta"
    )
    for metric in METRICS:
        expected_delta = filtered_macro[metric] - official_macro[metric]
        if not math.isclose(delta[metric], expected_delta, rel_tol=0.0, abs_tol=1e-15):
            raise FilteredEvaluationError(
                f"Cached macro delta mismatch for {metric}: "
                f"{delta[metric]} != {expected_delta}"
            )

    class_scopes = (
        ("official_common_per_class_macro", raw_class_support, False),
        ("filtered_common_per_class_macro", filtered_class_support, False),
        ("filtered_minus_official_per_class", None, True),
    )
    normalized_classes = {}
    for scope, supports, is_delta in class_scopes:
        values = result.get(scope)
        if not isinstance(values, dict) or set(values) != set(CLASS_NAMES):
            raise FilteredEvaluationError(f"Cached {scope} has incomplete classes")
        normalized_classes[scope] = {}
        for class_name in CLASS_NAMES:
            normalized_classes[scope][class_name] = (
                _delta_triplet(values[class_name], f"cached {scope} {class_name}")
                if is_delta
                else _metric_triplet(values[class_name], f"cached {scope} {class_name}")
            )
            if supports is not None and int(values[class_name].get("support", -1)) != int(
                supports[class_name]
            ):
                raise FilteredEvaluationError(
                    f"Cached {scope} support mismatch for {class_name}"
                )
    for class_name in CLASS_NAMES:
        for metric in METRICS:
            expected_delta = (
                normalized_classes["filtered_common_per_class_macro"][class_name][metric]
                - normalized_classes["official_common_per_class_macro"][class_name][metric]
            )
            observed_delta = normalized_classes[
                "filtered_minus_official_per_class"
            ][class_name][metric]
            if not math.isclose(
                observed_delta, expected_delta, rel_tol=0.0, abs_tol=1e-15
            ):
                raise FilteredEvaluationError(
                    f"Cached per-class delta mismatch for {class_name} {metric}"
                )

    filtered_common = _normalize_common(
        result.get("filtered_common", {}), "cached filtered common"
    )
    _require_class_support(
        filtered_common, filtered_class_support, "cached filtered common"
    )
    if filtered_common["macro"] != filtered_macro:
        raise FilteredEvaluationError("Cached filtered macro differs from endpoint metrics")
    recomputed_filtered_classes = _common_class_macro(filtered_common)
    for class_name in CLASS_NAMES:
        stored_class = result["filtered_common_per_class_macro"][class_name]
        if int(recomputed_filtered_classes[class_name]["support"]) != int(
            stored_class["support"]
        ):
            raise FilteredEvaluationError(
                f"Cached filtered class support differs for {class_name}"
            )
        for metric in METRICS:
            if not math.isclose(
                recomputed_filtered_classes[class_name][metric],
                float(stored_class[metric]),
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise FilteredEvaluationError(
                    "Cached filtered per-class macro differs from endpoint metrics "
                    f"for {class_name} {metric}"
                )

    replay = result.get("official_replay")
    if not isinstance(replay, dict) or replay.get("enabled") != bool(
        contract["verify_official_replay"]
    ):
        raise FilteredEvaluationError("Cached official-replay contract mismatch")
    if contract["verify_official_replay"]:
        try:
            replay_error = float(replay["max_absolute_error"])
            replay_tolerance = float(replay["tolerance"])
        except (KeyError, TypeError, ValueError) as error:
            raise FilteredEvaluationError("Cached official replay is incomplete") from error
        if (
            not math.isfinite(replay_error)
            or replay_error < 0
            or replay_error > replay_tolerance
            or replay_tolerance != float(contract["replay_tolerance"])
        ):
            raise FilteredEvaluationError("Cached official replay did not pass its gate")
        replay_metrics = _normalize_common(
            replay.get("metrics", {}), "cached official replay"
        )
        _require_class_support(
            replay_metrics, raw_class_support, "cached official replay"
        )
        replay_class_macro = _common_class_macro(replay_metrics)
        for metric in METRICS:
            if abs(replay_metrics["macro"][metric] - official_macro[metric]) > replay_tolerance:
                raise FilteredEvaluationError(
                    f"Cached official macro exceeds replay tolerance for {metric}"
                )
        for class_name in CLASS_NAMES:
            archived_class = result["official_common_per_class_macro"][class_name]
            for metric in METRICS:
                if abs(
                    replay_class_macro[class_name][metric]
                    - float(archived_class[metric])
                ) > replay_tolerance:
                    raise FilteredEvaluationError(
                        "Cached official per-class macro exceeds replay tolerance for "
                        f"{class_name} {metric}"
                    )
    elif any(replay.get(key) is not None for key in ("max_absolute_error", "tolerance", "metrics")):
        raise FilteredEvaluationError("Disabled cached replay unexpectedly contains metrics")
    return result


def _write_checksums(output_dir: Path, artifact_names: Iterable[str]) -> None:
    names = sorted(set(artifact_names))
    checksum_rows = []
    for name in names:
        pure = PurePosixPath(name)
        if (
            pure.is_absolute()
            or not pure.parts
            or any(part in ("", ".", "..") for part in pure.parts)
            or "\\" in name
        ):
            raise FilteredEvaluationError(f"Unsafe checksum artifact name: {name!r}")
        path = output_dir.joinpath(*pure.parts)
        if path.is_symlink() or not path.is_file():
            raise FilteredEvaluationError(f"Checksum artifact is unsafe/missing: {name}")
        checksum_rows.append(f"{sha256_file(path)}  {name}")
    _atomic_text(output_dir / "SHA256SUMS", "\n".join(checksum_rows) + "\n")


def _write_final_outputs(output_dir: Path, cells: Sequence[dict], summary: dict, audit: dict) -> None:
    ordered = sorted(cells, key=lambda row: (int(row["seed"]), list(METHOD_BY_KEY).index(row["method"])))
    _atomic_json(output_dir / "source_filtered_results.json", {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": "pass",
        "protocol": {
            "filter_policy": FILTER_POLICY,
            "identity_policy": IDENTITY_POLICY,
            "post_hoc_sensitivity_analysis": True,
            "semantic_video_sequence_disjointness_established": False,
            "checkpoint_selection_repeated": False,
            "training_repeated": False,
        },
        "filter_audit": audit,
        "cells": ordered,
    })
    _atomic_json(output_dir / "source_filtered_summary.json", summary)

    individual_rows = []
    for cell in ordered:
        row = {
            "seed": cell["seed"],
            "method": cell["display_name"],
            "implementation_key": cell["method"],
            "selected_round": cell["checkpoint"]["selected_round"],
            "filter_selection_sha256": cell["filter_selection_sha256"],
        }
        for metric in METRICS:
            row[f"filtered_common_{metric}"] = cell["filtered_common_macro"][metric]
            row[f"official_common_{metric}"] = cell["official_common_macro"][metric]
            row[f"filtered_minus_official_{metric}"] = cell["filtered_minus_official"][metric]
        for class_name in CLASS_NAMES:
            for metric in METRICS:
                row[f"filtered_{class_name}_{metric}"] = cell[
                    "filtered_common_per_class_macro"
                ][class_name][metric]
                row[f"official_{class_name}_{metric}"] = cell[
                    "official_common_per_class_macro"
                ][class_name][metric]
                row[f"delta_{class_name}_{metric}"] = cell[
                    "filtered_minus_official_per_class"
                ][class_name][metric]
        individual_rows.append(row)
    individual_fields = [
        "seed", "method", "implementation_key", "selected_round",
        "filter_selection_sha256",
        *[f"filtered_common_{metric}" for metric in METRICS],
        *[f"official_common_{metric}" for metric in METRICS],
        *[f"filtered_minus_official_{metric}" for metric in METRICS],
        *[
            f"{prefix}_{class_name}_{metric}"
            for class_name in CLASS_NAMES
            for metric in METRICS
            for prefix in ("filtered", "official", "delta")
        ],
    ]
    _atomic_csv(output_dir / "source_filtered_individual_results.csv", individual_fields, individual_rows)

    summary_rows = []
    for row in summary["method_summaries"]:
        flat = {"method": row["display_name"], "implementation_key": row["method"]}
        for scope in ("filtered_common_macro", "official_common_macro", "filtered_minus_official"):
            for metric in METRICS:
                flat[f"{scope}_{metric}_mean"] = row[scope][metric]["mean"]
                flat[f"{scope}_{metric}_sample_sd"] = row[scope][metric]["sample_sd"]
        for scope in (
            "filtered_common_per_class",
            "official_common_per_class",
            "filtered_minus_official_per_class",
        ):
            for class_name in CLASS_NAMES:
                for metric in METRICS:
                    flat[f"{scope}_{class_name}_{metric}_mean"] = row[scope][class_name][metric]["mean"]
                    flat[f"{scope}_{class_name}_{metric}_sample_sd"] = row[scope][class_name][metric]["sample_sd"]
        summary_rows.append(flat)
    summary_fields = list(summary_rows[0])
    _atomic_csv(output_dir / "source_filtered_summary.csv", summary_fields, summary_rows)

    artifact_names = [
        "execution_contract.json",
        "runtime_contract.json",
        "source_filter_audit.json",
        "source_filter_selection.json",
        "source_filtered_results.json",
        "source_filtered_summary.json",
        "source_filtered_individual_results.csv",
        "source_filtered_summary.csv",
    ]
    artifact_names.extend(
        path.relative_to(output_dir).as_posix()
        for path in sorted((output_dir / "cells").glob("*.json"))
    )
    if (output_dir / "preflight_report.json").is_file():
        artifact_names.append("preflight_report.json")
    _write_checksums(output_dir, artifact_names)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--model-weights", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-index", type=Path,
        default=PROJECT_ROOT / "artifacts" / "checkpoint_index.json",
    )
    parser.add_argument(
        "--release-spec", type=Path,
        default=PROJECT_ROOT / "artifacts" / "paper_core_checkpoint_release_spec.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--verify-official-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reproduce archived 2,241-image common-test metrics before filtered evaluation",
    )
    parser.add_argument(
        "--replay-tolerance",
        type=float,
        default=1e-6,
        help="Absolute metric tolerance; matches the accepted public GPU replay gate",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--preflight-only", action="store_true",
        help="Verify every data/checkpoint/result identity and build no models",
    )
    return parser


def run(argv: Optional[Sequence[str]] = None) -> dict:
    args = _build_parser().parse_args(argv)
    if not math.isfinite(args.replay_tolerance) or args.replay_tolerance < 0:
        raise FilteredEvaluationError("--replay-tolerance must be finite and nonnegative")
    data_root = _require_directory(args.data_root, "AOD-4 data root")
    results_root = _require_directory(args.results_root, "official-v6 results root")
    split_dir = _require_directory(args.split_dir, "split directory")
    model_weights = _require_file(args.model_weights, "pretrained RT-DETR weights")
    checkpoint_index_path = _require_file(args.checkpoint_index, "checkpoint index")
    release_spec_path = _require_file(args.release_spec, "paper-core release specification")
    output_dir = validate_output_location(
        args.output_dir,
        results_root=results_root,
        data_root=data_root,
        split_dir=split_dir,
    )
    _prepare_output(output_dir, args.resume)

    _bind_execution_contract(
        output_dir,
        "preflight_only" if args.preflight_only else "full_evaluation",
    )

    runtime_contract = _runtime_contract()
    runtime_contract_path = output_dir / "runtime_contract.json"
    if runtime_contract_path.is_file():
        previous_runtime = _load_json(runtime_contract_path, "runtime contract")
        if previous_runtime != runtime_contract:
            raise FilteredEvaluationError(
                "Runtime/source contract differs from the resumed output; "
                "use a new output directory"
            )
    else:
        _atomic_json(runtime_contract_path, runtime_contract)
    runtime_contract_sha = runtime_contract["contract_sha256"]

    release = _load_release_contract(release_spec_path, checkpoint_index_path)
    expected_model_sha = release.get("external_pretrained_model", {}).get("sha256")
    model_sha = sha256_file(model_weights)
    evaluator_sha = sha256_file(Path(__file__).resolve())
    if model_sha != expected_model_sha:
        raise FilteredEvaluationError(
            f"Pretrained-model SHA-256 mismatch: expected={expected_model_sha}, actual={model_sha}"
        )
    index = _load_json(checkpoint_index_path, "checkpoint index")
    records = _select_checkpoint_records(index)
    pretrained_identities = {
        str(record.get("pretrained_sha256", "")).lower()
        for record in records.values()
    }
    if pretrained_identities != {model_sha}:
        raise FilteredEvaluationError(
            "Selected checkpoint records do not share the pinned pretrained model"
        )
    manifests, split_hashes = _validate_manifests(split_dir, records)
    selected, filter_selection, annotation_paths = _load_source_catalog(
        manifests[SEEDS[0]], data_root
    )
    # _validate_manifests requires the complete embedded source inventory and
    # annotation identities to be byte-for-byte equivalent across seeds.  One
    # disk reconstruction therefore verifies the shared test membership while
    # avoiding three full rehashes of the raw image tree.

    protected_paths = [
        Path(__file__).resolve(), checkpoint_index_path, release_spec_path, model_weights,
        *(PROJECT_ROOT / relative for relative in RUNTIME_SOURCE_FILES),
        *(_manifest_path(split_dir, seed) for seed in SEEDS),
        *annotation_paths.values(),
    ]
    for seed in SEEDS:
        for spec in METHODS:
            experiment_dir = results_root / f"seed_{seed}" / spec.experiment_name
            protected_paths.extend((
                _require_file(experiment_dir / "weights" / "best_federated.pt", "checkpoint"),
                _require_file(experiment_dir / "fl_results.json", "primary result"),
            ))
    protected_before = _snapshot_files(protected_paths)
    raw_test_paths = [
        data_root / "test" / _normalized_name(image["file_name"])
        for image in selected["test"]["images"]
    ]
    raw_test_stats_before = _snapshot_file_stats(raw_test_paths)

    raw_test_support = _support_summary(selected["test"])
    if raw_test_support != EXPECTED_RAW_TEST_SUPPORT:
        raise FilteredEvaluationError(
            "AOD-4 official test support changed: "
            f"observed={raw_test_support}, expected={EXPECTED_RAW_TEST_SUPPORT}"
        )
    filtered_coco = _filtered_coco(
        selected["test"], {row["image_id"] for row in filter_selection["retained"]}
    )
    filtered_test_support = _support_summary(filtered_coco)
    filter_audit = {
        "filter_policy": FILTER_POLICY,
        "identity_policy": IDENTITY_POLICY,
        "raw_test": raw_test_support,
        "filtered_test": filtered_test_support,
        "raw_test_images": filter_selection["raw_test_images"],
        "excluded_test_images": filter_selection["excluded_test_images"],
        "filtered_test_images": filter_selection["filtered_test_images"],
        "selection_sha256": filter_selection["selection_sha256"],
        "evaluator_sha256": evaluator_sha,
        "post_hoc_sensitivity_analysis": True,
        "semantic_video_sequence_disjointness_established": False,
    }
    _atomic_json(output_dir / "source_filter_audit.json", filter_audit)
    _atomic_json(output_dir / "source_filter_selection.json", {
        **filter_selection,
        "note": (
            "This key/hash component rule is reproducible but is not a semantic "
            "video-sequence identifier."
        ),
    })
    if args.preflight_only:
        for seed in SEEDS:
            for spec in METHODS:
                _validated_cell_inputs(
                    seed=seed,
                    spec=spec,
                    record=records[(seed, spec.key)],
                    results_root=results_root,
                    split_sha256=split_hashes[seed],
                )
        _assert_snapshot_unchanged(protected_before)
        _assert_file_stats_unchanged(raw_test_stats_before)
        report = {
            "schema_version": OUTPUT_SCHEMA_VERSION,
            "status": "pass",
            "mode": "preflight_only",
            "checkpoint_count": EXPECTED_CHECKPOINTS,
            "restricted_checkpoint_metadata_validated": EXPECTED_CHECKPOINTS,
            "filter_audit": filter_audit,
            "protected_files_unchanged": len(protected_before),
        }
        _atomic_json(output_dir / "preflight_report.json", report)
        _write_checksums(output_dir, (
            "execution_contract.json",
            "runtime_contract.json",
            "source_filter_audit.json",
            "source_filter_selection.json",
            "preflight_report.json",
        ))
        return report

    index_sha = sha256_file(checkpoint_index_path)
    cells = []
    try:
        with tempfile.TemporaryDirectory(prefix="aod4-source-filtered-") as temporary:
            runtime_root = Path(temporary)
            with _isolated_runtime(runtime_root):
                full_yaml = _write_test_view(
                    selected["test"], data_root / "test", runtime_root / "full_test"
                )
                filtered_yaml = _write_test_view(
                    filtered_coco, data_root / "test", runtime_root / "filtered_test"
                )
                for seed in SEEDS:
                    for spec in METHODS:
                        record = records[(seed, spec.key)]
                        checkpoint_path = (
                            results_root / f"seed_{seed}" / spec.experiment_name
                            / "weights" / "best_federated.pt"
                        )
                        primary_result_path = (
                            results_root / f"seed_{seed}" / spec.experiment_name
                            / "fl_results.json"
                        )
                        contract = _cell_cache_contract(
                            seed=seed,
                            spec=spec,
                            filter_sha=filter_selection["selection_sha256"],
                            checkpoint_sha=sha256_file(checkpoint_path),
                            primary_result_sha=sha256_file(primary_result_path),
                            split_sha=split_hashes[seed],
                            model_sha=model_sha,
                            index_sha=index_sha,
                            verify_replay=args.verify_official_replay,
                            tolerance=args.replay_tolerance,
                            runtime_contract_sha=runtime_contract_sha,
                        )
                        cell_path = output_dir / "cells" / f"seed_{seed}__{spec.key}.json"
                        if args.resume and cell_path.is_file():
                            _, _, cached_primary, _ = _validated_cell_inputs(
                                seed=seed,
                                spec=spec,
                                record=record,
                                results_root=results_root,
                                split_sha256=split_hashes[seed],
                            )
                            cached = _load_json(cell_path, "cached filtered cell")
                            cells.append(_validate_cached_result(
                                cached,
                                contract=contract,
                                seed=seed,
                                spec=spec,
                                selected_round=int(cached_primary["selection"]["round"]),
                                selection_criterion=str(
                                    cached_primary["selection"]["criterion"]
                                ),
                                raw_class_support=raw_test_support["class_annotations"],
                                filtered_class_support=filtered_test_support[
                                    "class_annotations"
                                ],
                            ))
                            print(f"[REUSE] seed={seed} method={spec.display_name}")
                            continue
                        print(f"[EVAL] seed={seed} method={spec.display_name}")
                        cell = _evaluate_cell(
                            seed=seed,
                            spec=spec,
                            record=record,
                            results_root=results_root,
                            split_path=_manifest_path(split_dir, seed),
                            split_sha256=split_hashes[seed],
                            manifest=manifests[seed],
                            model_weights=model_weights,
                            data_root=data_root,
                            full_yaml=full_yaml,
                            filtered_yaml=filtered_yaml,
                            filter_selection_sha256=filter_selection["selection_sha256"],
                            checkpoint_index_sha256=index_sha,
                            runtime_contract_sha256=runtime_contract_sha,
                            device=args.device,
                            verify_official_replay=args.verify_official_replay,
                            replay_tolerance=args.replay_tolerance,
                            raw_class_support=raw_test_support["class_annotations"],
                            filtered_class_support=filtered_test_support["class_annotations"],
                        )
                        _atomic_json(cell_path, {
                            "schema_version": OUTPUT_SCHEMA_VERSION,
                            "status": "pass",
                            "cache_contract": contract,
                            "result": cell,
                        })
                        cells.append(cell)
                        _assert_snapshot_unchanged(protected_before)
                        _assert_file_stats_unchanged(raw_test_stats_before)
    finally:
        _assert_snapshot_unchanged(protected_before)
        _assert_file_stats_unchanged(raw_test_stats_before)

    summary = summarize_cells(cells)
    _write_final_outputs(output_dir, cells, summary, filter_audit)
    _assert_snapshot_unchanged(protected_before)
    _assert_file_stats_unchanged(raw_test_stats_before)
    report = {
        "status": "pass",
        "checkpoint_count": len(cells),
        "filtered_test_images": EXPECTED_FILTERED_TEST_IMAGES,
        "selection_sha256": filter_selection["selection_sha256"],
        "output_dir": str(output_dir),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        run(argv)
    except Exception as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
