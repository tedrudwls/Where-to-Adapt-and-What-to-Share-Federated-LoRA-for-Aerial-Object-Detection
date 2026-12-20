#!/usr/bin/env python3
"""Build and verify a source-clean federated VisDrone2019-DET protocol.

This module is deliberately separate from the AOD-4 preparation path.  It
never edits the official VisDrone extraction.  Instead it:

1. audits and converts the ten trainable VisDrone classes;
2. constructs filename-derived/SHA-256 connected source groups;
3. applies a fixed test-dev > val > train exclusive holdout policy;
4. creates source-group-atomic IID and Dirichlet client partitions; and
5. writes portable manifests plus local YOLO views atomically.

The resulting metrics are for the fixed derived ten-class protocol.  They are
not the official VisDrone benchmark metric because category 0/11 ignore-region
semantics are excluded from the YOLO labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import (  # noqa: E402
    BACKGROUND_KEY,
    SOURCE_GROUP_FIELD,
    draw_client_proportions,
    generated_yolo_tree_sha256,
    partition_images,
    partition_images_iid,
    split_statistics,
    validate_source_group_assignments,
)


SCHEMA_VERSION = 1
PROTOCOL_ID = "visdrone2019_det_source_clean_10class_v1"
RAW_SPLITS = ("train", "val", "test-dev")
MODEL_SPLIT = {"train": "train", "val": "val", "test-dev": "test"}
MODEL_SPLITS = ("train", "val", "test")
HOLDOUT_PRIORITY = ("test-dev", "val", "train")
CLASS_NAMES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
CATEGORIES = [
    {"id": index + 1, "name": name}
    for index, name in enumerate(CLASS_NAMES)
]
EXPECTED_COUNTS = {
    "train": 6471,
    "val": 548,
    "test-dev": 1610,
}
EXPECTED_ARCHIVES = {
    "VisDrone2019-DET-train.zip": {
        "bytes": 1549875511,
        "sha256": "86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84",
    },
    "VisDrone2019-DET-val.zip": {
        "bytes": 81638851,
        "sha256": "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9",
    },
    "VisDrone2019-DET-test-dev.zip": {
        "bytes": 311045829,
        "sha256": "78b0c5078a14ee43d0b803a354e76016d7260d1704cfd1c2dc821858d839e261",
    },
}
VISDRONE_STEM_RE = re.compile(
    r"^(?P<source>\d{7})_(?P<position>\d{5})_(?P<tag>[A-Za-z])_(?P<serial>\d{7,8})$"
)
JPEG_SUFFIXES = {".jpg", ".jpeg"}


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


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _write_checksum(path: Path) -> str:
    digest = _file_sha256(path)
    checksum = path.with_name(path.name + ".sha256")
    checksum.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _verify_checksum(path: Path) -> str:
    checksum_path = path.with_name(path.name + ".sha256")
    if not checksum_path.is_file():
        raise FileNotFoundError(checksum_path)
    fields = checksum_path.read_text(encoding="utf-8").strip().split()
    if len(fields) != 2 or fields[1] != path.name:
        raise ValueError(f"Malformed checksum sidecar: {checksum_path}")
    actual = _file_sha256(path)
    if actual != fields[0]:
        raise ValueError(f"Checksum mismatch for {path}: {actual} != {fields[0]}")
    return actual


def source_key(stem: str) -> str | None:
    """Return a conservative filename-derived source key, never a claimed ID."""
    match = VISDRONE_STEM_RE.fullmatch(str(stem))
    return match.group("source") if match else None


def parse_annotation_file(
    path: str | Path,
    width: int,
    height: int,
) -> tuple[list[dict], dict]:
    """Strictly parse one raw annotation file and return derived trainable rows.

    Exact duplicate trainable rows are explicitly reduced to one row so model
    behavior does not depend on a framework loader's implicit de-duplication.
    The raw file remains untouched and all removals are counted.
    """
    path = Path(path)
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: annotation is not ASCII") from error

    audit: Counter = Counter()
    raw_category_counts: Counter = Counter()
    derived_category_counts: Counter = Counter()
    derived: list[dict] = []
    seen_raw: set[tuple[int, ...]] = set()
    seen_trainable: set[tuple[int, ...]] = set()

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            audit["blank_lines"] += 1
            continue
        fields = [value.strip() for value in line.split(",")]
        if len(fields) == 9 and fields[-1] == "":
            fields = fields[:-1]
            audit["trailing_delimiter_rows"] += 1
        if len(fields) != 8:
            raise ValueError(
                f"{path}:{line_number}: expected 8 integer fields, got {len(fields)}"
            )
        try:
            row = tuple(int(value, 10) for value in fields)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: non-integer annotation") from error

        audit["raw_rows"] += 1
        if row in seen_raw:
            audit["duplicate_rows_seen"] += 1
        seen_raw.add(row)
        x, y, box_width, box_height, score, category, truncation, occlusion = row
        raw_category_counts[category] += 1
        if category not in range(12):
            raise ValueError(f"{path}:{line_number}: invalid category {category}")
        expected_score = 0 if category in (0, 11) else 1
        if score != expected_score:
            raise ValueError(
                f"{path}:{line_number}: score/category mismatch {score}/{category}"
            )
        if truncation not in (0, 1):
            raise ValueError(f"{path}:{line_number}: invalid truncation {truncation}")
        if occlusion not in (0, 1, 2):
            raise ValueError(f"{path}:{line_number}: invalid occlusion {occlusion}")
        if x < 0 or y < 0 or box_width < 0 or box_height < 0:
            raise ValueError(f"{path}:{line_number}: negative bbox component {row[:4]}")
        if x + box_width > int(width) or y + box_height > int(height):
            raise ValueError(
                f"{path}:{line_number}: bbox {row[:4]} exceeds {width}x{height}"
            )
        if box_width == 0 or box_height == 0:
            audit["zero_area_rows_total"] += 1
        if category == 0:
            audit["ignored_region_rows"] += 1
            continue
        if category == 11:
            audit["others_rows"] += 1
            continue
        if box_width == 0 or box_height == 0:
            audit["zero_area_rows_dropped"] += 1
            continue
        if row in seen_trainable:
            audit["duplicate_trainable_rows_dropped"] += 1
            continue
        seen_trainable.add(row)
        derived.append({
            "category_id": int(category),
            "bbox": [int(x), int(y), int(box_width), int(box_height)],
            "truncation": int(truncation),
            "occlusion": int(occlusion),
        })
        derived_category_counts[category] += 1

    audit["trainable_rows"] = len(derived)
    return derived, {
        **{key: int(audit[key]) for key in (
            "raw_rows",
            "blank_lines",
            "trailing_delimiter_rows",
            "duplicate_rows_seen",
            "ignored_region_rows",
            "others_rows",
            "zero_area_rows_total",
            "zero_area_rows_dropped",
            "duplicate_trainable_rows_dropped",
            "trainable_rows",
        )},
        "raw_category_counts": {
            str(key): int(value) for key, value in sorted(raw_category_counts.items())
        },
        "derived_category_counts": {
            str(key): int(value)
            for key, value in sorted(derived_category_counts.items())
        },
    }


class _DisjointSet:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def build_source_components(records: list[dict]) -> dict:
    """Attach deterministic connected-component IDs to all records."""
    keys = [str(record["image_key"]) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate image_key values in source records")
    dsu = _DisjointSet(keys)
    by_prefix: defaultdict[str, list[str]] = defaultdict(list)
    by_sha: defaultdict[str, list[str]] = defaultdict(list)
    record_by_key = {str(record["image_key"]): record for record in records}
    for record in records:
        key = str(record["image_key"])
        prefix = record.get("filename_source_key")
        if prefix:
            by_prefix[str(prefix)].append(key)
        by_sha[str(record["image_sha256"])].append(key)
    for groups in (by_prefix, by_sha):
        for member_keys in groups.values():
            first = member_keys[0]
            for member in member_keys[1:]:
                dsu.union(first, member)

    members_by_root: defaultdict[str, list[str]] = defaultdict(list)
    for key in keys:
        members_by_root[dsu.find(key)].append(key)
    component_rows: dict[str, list[str]] = {}
    for member_keys in members_by_root.values():
        identity = [
            [
                str(record_by_key[key]["raw_split"]),
                str(record_by_key[key]["stem"]),
                str(record_by_key[key]["image_sha256"]),
            ]
            for key in sorted(member_keys)
        ]
        component_id = _json_sha256(identity)
        component_rows[component_id] = sorted(member_keys)
        for key in member_keys:
            record_by_key[key]["source_group_id"] = component_id

    cross_split_components = {
        component_id: sorted({
            str(record_by_key[key]["raw_split"]) for key in member_keys
        })
        for component_id, member_keys in component_rows.items()
        if len({str(record_by_key[key]["raw_split"]) for key in member_keys}) > 1
    }
    cross_split_prefixes = {
        prefix: sorted({str(record_by_key[key]["raw_split"]) for key in member_keys})
        for prefix, member_keys in by_prefix.items()
        if len({str(record_by_key[key]["raw_split"]) for key in member_keys}) > 1
    }
    cross_split_hashes = {
        digest: sorted({str(record_by_key[key]["raw_split"]) for key in member_keys})
        for digest, member_keys in by_sha.items()
        if len({str(record_by_key[key]["raw_split"]) for key in member_keys}) > 1
    }
    return {
        "algorithm": "strict_filename_prefix_or_exact_sha256_connected_components_v1",
        "component_count": len(component_rows),
        "largest_component_images": max(map(len, component_rows.values()), default=0),
        "filename_source_key_count": len(by_prefix),
        "unmatched_filename_records": sum(
            record.get("filename_source_key") is None for record in records
        ),
        "exact_sha256_duplicate_groups": sum(len(values) > 1 for values in by_sha.values()),
        "cross_split_component_count": len(cross_split_components),
        "cross_split_filename_source_key_count": len(cross_split_prefixes),
        "cross_split_exact_sha256_count": len(cross_split_hashes),
        "cross_split_component_examples": [
            {"source_group_id": key, "splits": value}
            for key, value in sorted(cross_split_components.items())[:20]
        ],
    }


def apply_exclusive_holdout(records: list[dict]) -> tuple[dict[str, list[dict]], dict]:
    """Retain only records in the highest-priority raw split per component."""
    grouped: defaultdict[str, list[dict]] = defaultdict(list)
    for record in records:
        group_id = record.get("source_group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("build_source_components must run before holdout")
        grouped[group_id].append(record)

    priority_index = {split: index for index, split in enumerate(HOLDOUT_PRIORITY)}
    retained = {split: [] for split in RAW_SPLITS}
    excluded_by_pair: Counter = Counter()
    cross_before = 0
    for group_id, members in sorted(grouped.items()):
        present = {str(member["raw_split"]) for member in members}
        unknown = present - set(RAW_SPLITS)
        if unknown:
            raise ValueError(f"Unknown raw splits in {group_id}: {sorted(unknown)}")
        if len(present) > 1:
            cross_before += 1
        owner = min(present, key=lambda value: priority_index[value])
        for member in members:
            member["owner_split"] = owner
            if member["raw_split"] == owner:
                member["retained"] = True
                member["exclusion_reason"] = None
                retained[owner].append(member)
            else:
                member["retained"] = False
                member["exclusion_reason"] = f"source_group_owned_by_{owner}"
                excluded_by_pair[(str(member["raw_split"]), owner)] += 1

    retained_groups = {
        split: {str(record["source_group_id"]) for record in split_records}
        for split, split_records in retained.items()
    }
    collisions = []
    for index, left in enumerate(RAW_SPLITS):
        for right in RAW_SPLITS[index + 1:]:
            overlap = retained_groups[left] & retained_groups[right]
            if overlap:
                collisions.extend(sorted(overlap))
    if collisions:
        raise RuntimeError(f"Exclusive holdout left cross-split groups: {collisions[:10]}")
    for split in RAW_SPLITS:
        retained[split].sort(key=lambda record: str(record["image_key"]))
    return retained, {
        "policy": "exclusive_highest_evaluation_priority_v1",
        "priority": list(HOLDOUT_PRIORITY),
        "moves_between_official_splits": 0,
        "cross_split_components_before": cross_before,
        "cross_split_components_after": 0,
        "raw_images": {
            split: sum(record["raw_split"] == split for record in records)
            for split in RAW_SPLITS
        },
        "retained_images": {split: len(retained[split]) for split in RAW_SPLITS},
        "excluded_images": {
            split: sum(
                record["raw_split"] == split and not record["retained"]
                for record in records
            )
            for split in RAW_SPLITS
        },
        "excluded_by_source_owner": {
            f"{source}->{owner}": int(count)
            for (source, owner), count in sorted(excluded_by_pair.items())
        },
    }


def _archive_member_split(file_name: str) -> str:
    lower = file_name.casefold()
    if "train" in lower:
        return "train"
    if "test-dev" in lower or "test_dev" in lower:
        return "test-dev"
    if "val" in lower:
        return "val"
    raise ValueError(f"Cannot identify VisDrone split from archive name: {file_name}")


def _payload_member_key(name: str) -> tuple[str, str] | None:
    normalized = name.replace("\\", "/").strip("/")
    parts = tuple(part for part in normalized.split("/") if part)
    for kind in ("images", "annotations"):
        if kind not in parts:
            continue
        index = parts.index(kind)
        remainder = parts[index + 1:]
        if len(remainder) != 1:
            raise ValueError(f"Nested or malformed {kind} archive member: {name}")
        return kind, remainder[0]
    return None


def _archive_audit(
    raw_root: Path,
    archive_specs: Mapping | None,
    expected_counts: Mapping[str, int],
) -> tuple[list[dict], dict[str, dict[tuple[str, str], str]] | None]:
    if archive_specs is None:
        return [], None
    archive_dir = raw_root.parent / "archives"
    rows = []
    inventory: dict[str, dict[tuple[str, str], str]] = {}
    for name, expected in sorted(archive_specs.items()):
        path = archive_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_bytes = path.stat().st_size
        actual_sha = _file_sha256(path)
        if actual_bytes != int(expected["bytes"]) or actual_sha != str(expected["sha256"]):
            raise ValueError(
                f"Archive identity mismatch for {name}: bytes/sha256="
                f"{actual_bytes}/{actual_sha}"
            )
        split = _archive_member_split(name)
        if split in inventory:
            raise ValueError(f"Multiple archives resolve to split {split}")
        payload: dict[tuple[str, str], str] = {}
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                key = _payload_member_key(item.filename)
                if key is None:
                    continue
                if key in payload:
                    raise ValueError(f"Duplicate archive payload key in {name}: {key}")
                digest = hashlib.sha256()
                with archive.open(item, "r") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                payload[key] = digest.hexdigest()
        expected_count = expected_counts.get(split)
        if expected_count is not None:
            for kind in ("images", "annotations"):
                count = sum(key[0] == kind for key in payload)
                if count != expected_count:
                    raise ValueError(
                        f"{name}: {kind} members={count}, expected={expected_count}"
                    )
        inventory[split] = payload
        rows.append({
            "file_name": name,
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "payload_files": len(payload),
            "payload_inventory_sha256": _json_sha256([
                [kind, member_name, digest]
                for (kind, member_name), digest in sorted(payload.items())
            ]),
        })
    if set(inventory) != set(RAW_SPLITS):
        raise ValueError(f"Archive inventory must cover {RAW_SPLITS}: {sorted(inventory)}")
    return rows, inventory


def _direct_files(directory: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix.casefold() in suffixes
    )


def _discover_split_roots(
    raw_root: Path,
    expected_counts: Mapping[str, int],
) -> dict[str, Path]:
    named = {
        "train": ("VisDrone2019-DET-train", "train"),
        "val": ("VisDrone2019-DET-val", "val", "validation"),
        "test-dev": ("VisDrone2019-DET-test-dev", "test-dev", "test"),
    }
    result: dict[str, Path] = {}
    candidates = [raw_root]
    candidates.extend(path.parent for path in raw_root.rglob("images") if path.is_dir())
    for split in RAW_SPLITS:
        preferred = [raw_root / value for value in named[split]]
        matching = []
        for candidate in [*preferred, *candidates]:
            images = candidate / "images"
            annotations = candidate / "annotations"
            if not images.is_dir() or not annotations.is_dir():
                continue
            for directory in (candidate, images, annotations):
                if directory.is_symlink():
                    raise ValueError(
                        f"{split}: raw split directories must not be symlinks: "
                        f"{directory}"
                    )
                try:
                    directory.resolve(strict=True).relative_to(raw_root)
                except ValueError as error:
                    raise ValueError(
                        f"{split}: raw split directory escapes raw root: {directory}"
                    ) from error
            image_count = len(_direct_files(images, JPEG_SUFFIXES))
            annotation_count = len(_direct_files(annotations, {".txt"}))
            if image_count == int(expected_counts[split]) and annotation_count == image_count:
                matching.append(candidate.resolve())
        unique = sorted(set(matching))
        if len(unique) != 1:
            raise ValueError(f"{split}: expected one matching raw directory, got {unique}")
        result[split] = unique[0]
    if len(set(result.values())) != len(result):
        raise ValueError(f"Split discovery reused a directory: {result}")
    return result


def _label_text(annotations: Sequence[dict], width: int, height: int) -> str:
    lines = []
    for annotation in annotations:
        x, y, box_width, box_height = map(float, annotation["bbox"])
        cx = (x + box_width / 2.0) / width
        cy = (y + box_height / 2.0) / height
        norm_width = box_width / width
        norm_height = box_height / height
        values = (cx, cy, norm_width, norm_height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Non-finite normalized bounding box")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < norm_width <= 1 and 0 < norm_height <= 1):
            raise ValueError(f"Invalid normalized bounding box {values}")
        label = int(annotation["category_id"]) - 1
        if label not in range(len(CLASS_NAMES)):
            raise ValueError(f"Invalid derived label {label}")
        lines.append(
            f"{label} {cx:.8f} {cy:.8f} {norm_width:.8f} {norm_height:.8f}\n"
        )
    return "".join(lines)


def _load_records(
    raw_root: Path,
    expected_counts: Mapping[str, int],
    archive_inventory: Mapping[str, Mapping[tuple[str, str], str]] | None = None,
) -> tuple[list[dict], dict]:
    split_roots = _discover_split_roots(raw_root, expected_counts)
    records: list[dict] = []
    aggregate: defaultdict[str, Counter] = defaultdict(Counter)
    aggregate_raw_categories: defaultdict[str, Counter] = defaultdict(Counter)
    aggregate_derived_categories: defaultdict[str, Counter] = defaultdict(Counter)
    for split in RAW_SPLITS:
        split_root = split_roots[split]
        images = _direct_files(split_root / "images", JPEG_SUFFIXES)
        annotations = _direct_files(split_root / "annotations", {".txt"})
        image_by_stem = {path.stem: path for path in images}
        annotation_by_stem = {path.stem: path for path in annotations}
        if len(image_by_stem) != len(images) or len(annotation_by_stem) != len(annotations):
            raise ValueError(f"{split}: duplicate filename stem")
        if set(image_by_stem) != set(annotation_by_stem):
            raise ValueError(f"{split}: image/annotation stems do not match")

        for index, stem in enumerate(sorted(image_by_stem), start=1):
            image_path = image_by_stem[stem]
            annotation_path = annotation_by_stem[stem]
            try:
                with Image.open(image_path) as image:
                    width, height = map(int, image.size)
                    image.verify()
                with Image.open(image_path) as image:
                    image.load()
            except Exception as error:
                raise ValueError(f"{split}/{image_path.name}: invalid image: {error}") from error
            derived, conversion = parse_annotation_file(annotation_path, width, height)
            for key, value in conversion.items():
                if isinstance(value, int):
                    aggregate[split][key] += value
            aggregate_raw_categories[split].update({
                str(key): int(value)
                for key, value in conversion["raw_category_counts"].items()
            })
            aggregate_derived_categories[split].update({
                str(key): int(value)
                for key, value in conversion["derived_category_counts"].items()
            })
            label = _label_text(derived, width, height)
            image_sha256 = _file_sha256(image_path)
            annotation_sha256 = _file_sha256(annotation_path)
            if archive_inventory is not None:
                split_inventory = archive_inventory[split]
                expected_image_sha = split_inventory.get(("images", image_path.name))
                expected_annotation_sha = split_inventory.get(
                    ("annotations", annotation_path.name)
                )
                if expected_image_sha != image_sha256:
                    raise ValueError(
                        f"{split}/{image_path.name}: extracted image differs from archive"
                    )
                if expected_annotation_sha != annotation_sha256:
                    raise ValueError(
                        f"{split}/{annotation_path.name}: extracted annotation differs "
                        "from archive"
                    )
            relative_image = image_path.relative_to(raw_root).as_posix()
            relative_annotation = annotation_path.relative_to(raw_root).as_posix()
            records.append({
                "image_key": f"{split}/{stem}",
                "raw_split": split,
                "stem": stem,
                "image_relative_path": relative_image,
                "annotation_relative_path": relative_annotation,
                "image_sha256": image_sha256,
                "annotation_sha256": annotation_sha256,
                "width": width,
                "height": height,
                "filename_source_key": source_key(stem),
                "derived_label_sha256": hashlib.sha256(label.encode("utf-8")).hexdigest(),
                "derived_class_counts": dict(Counter(
                    str(annotation["category_id"]) for annotation in derived
                )),
                "conversion_audit": conversion,
                "_annotations": derived,
                "_label_text": label,
                "_image_path": str(image_path),
            })
            if index % 1000 == 0 or index == len(images):
                print(f"[Index] {split} {index}/{len(images)}", file=sys.stderr)
    return records, {
        split: {
            **{key: int(value) for key, value in sorted(aggregate[split].items())},
            "raw_category_counts": {
                key: int(value)
                for key, value in sorted(aggregate_raw_categories[split].items())
            },
            "derived_category_counts": {
                key: int(value)
                for key, value in sorted(aggregate_derived_categories[split].items())
            },
        }
        for split in RAW_SPLITS
    }


def _public_record(record: dict) -> dict:
    return {
        key: value for key, value in record.items()
        if not str(key).startswith("_")
    }


def _selection_digest(records: Iterable[dict]) -> str:
    return _json_sha256([
        [record["image_key"], record["image_sha256"], record["source_group_id"]]
        for record in sorted(records, key=lambda row: str(row["image_key"]))
    ])


def _coco_from_records(records: Sequence[dict]) -> tuple[dict, dict[int, dict]]:
    images = []
    annotations = []
    record_by_id = {}
    annotation_id = 1
    for image_id, record in enumerate(sorted(records, key=lambda row: row["image_key"]), start=1):
        images.append({
            "id": image_id,
            "file_name": Path(record["image_relative_path"]).name,
            "width": int(record["width"]),
            "height": int(record["height"]),
            SOURCE_GROUP_FIELD: str(record["source_group_id"]),
            "_image_key": str(record["image_key"]),
        })
        record_by_id[image_id] = record
        for raw_annotation in record["_annotations"]:
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(raw_annotation["category_id"]),
                "bbox": list(raw_annotation["bbox"]),
                "iscrowd": 0,
            })
            annotation_id += 1
    return {"images": images, "annotations": annotations, "categories": CATEGORIES}, record_by_id


def _partition_tag(partition: str, seed: int, num_clients: int, alpha: float) -> str:
    if partition == "iid":
        return f"visdrone2019_det_source_clean_iid_c{num_clients}_s{seed}"
    return f"visdrone2019_det_source_clean_dirichlet_a{alpha:g}_c{num_clients}_s{seed}"


def _build_assignment_payload(
    retained_by_raw_split: Mapping[str, Sequence[dict]],
    partition: str,
    seed: int,
    num_clients: int,
    alpha: float,
) -> tuple[dict, dict[str, list[list[str]]]]:
    coco_by_model_split = {}
    record_maps = {}
    for raw_split in RAW_SPLITS:
        model_split = MODEL_SPLIT[raw_split]
        coco, record_map = _coco_from_records(retained_by_raw_split[raw_split])
        coco_by_model_split[model_split] = coco
        record_maps[model_split] = record_map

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
                coco_by_model_split[split], num_clients, split_seeds[split],
                group_atomic=True,
            )
        else:
            assignments = partition_images(
                coco_by_model_split[split], num_clients, proportions,
                split_seeds[split], group_atomic=True,
            )
        assignments_by_id[split] = assignments
        validation[split] = validate_source_group_assignments(
            coco_by_model_split[split], assignments
        )
        stats[split] = split_statistics(coco_by_model_split[split], assignments)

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
            image_keys = assignments_by_key[split][client_id]
            records = [
                record_maps[split][image_id]
                for image_id in assignments_by_id[split][client_id]
            ]
            row = dict(stats[split][client_id])
            row.pop("client_id", None)
            split_payload[split] = {
                **row,
                "num_source_groups": len({record["source_group_id"] for record in records}),
                "image_keys": image_keys,
            }
        clients.append({"client_id": client_id, "splits": split_payload})

    quantity = {}
    for split in MODEL_SPLITS:
        counts = validation[split]["client_image_counts"]
        quantity[split] = {
            "client_image_counts": counts,
            "client_source_group_counts": validation[split]["client_source_group_counts"],
            "max_min_image_gap": validation[split]["max_min_image_gap"],
            "largest_source_group_images": validation[split]["largest_source_group_images"],
            "balance_bound_satisfied": (
                validation[split]["max_min_image_gap"]
                <= validation[split]["largest_source_group_images"]
            ),
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "partition": partition,
        "dirichlet_alpha": float(alpha) if partition == "dirichlet" else None,
        "num_clients": int(num_clients),
        "partition_seed": int(seed),
        "split_seeds": split_seeds,
        "partition_algorithm": (
            "seeded_label_blind_source_group_lpt_v1"
            if partition == "iid"
            else "multi_object_source_group_target_deficit_balance_v1"
        ),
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
    }
    return payload, assignments_by_key


def _records_by_key(records: Iterable[dict]) -> dict[str, dict]:
    return {str(record["image_key"]): record for record in records}


def _write_dataset_yaml(path: Path) -> None:
    payload = {
        # Ultralytics falls back to the YAML file's parent when path is empty.
        # Keeping the key but not an absolute location makes the view movable.
        "path": "",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": list(CLASS_NAMES),
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _write_view(
    view_root: Path,
    selected: Mapping[str, Sequence[str]],
    record_by_key: Mapping[str, dict],
) -> None:
    for split in MODEL_SPLITS:
        image_dir = view_root / split / "images"
        label_dir = view_root / split / "labels"
        image_dir.mkdir(parents=True, exist_ok=False)
        label_dir.mkdir(parents=True, exist_ok=False)
        seen_names = set()
        for image_key in sorted(selected[split]):
            record = record_by_key[image_key]
            image_name = Path(record["image_relative_path"]).name
            if image_name in seen_names:
                raise ValueError(f"Filename collision in {view_root}/{split}: {image_name}")
            seen_names.add(image_name)
            relative_target = os.path.relpath(record["_image_path"], image_dir)
            os.symlink(relative_target, image_dir / image_name)
            (label_dir / f"{Path(image_name).stem}.txt").write_text(
                record["_label_text"], encoding="utf-8"
            )
    _write_dataset_yaml(view_root / "dataset.yaml")


def _build_yolo_tree(
    stage_root: Path,
    tag: str,
    assignments: Mapping[str, Sequence[Sequence[str]]],
    retained_by_raw_split: Mapping[str, Sequence[dict]],
    num_clients: int,
) -> Path:
    tree = stage_root / "yolo" / tag
    record_by_key = _records_by_key(
        record for records in retained_by_raw_split.values() for record in records
    )
    for client_id in range(num_clients):
        selected = {
            split: list(assignments[split][client_id]) for split in MODEL_SPLITS
        }
        _write_view(
            tree / f"client_{client_id}",
            selected,
            record_by_key,
        )
    full = {
        MODEL_SPLIT[raw_split]: [record["image_key"] for record in records]
        for raw_split, records in retained_by_raw_split.items()
    }
    _write_view(tree / "full", full, record_by_key)
    return tree


def _logical_yolo_tree_sha256(
    assignments: Mapping[str, Sequence[Sequence[str]]],
    retained_by_raw_split: Mapping[str, Sequence[dict]],
    num_clients: int,
) -> str:
    record_by_key = _records_by_key(
        record for records in retained_by_raw_split.values() for record in records
    )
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
                    Path(record["image_relative_path"]).name,
                    record["image_sha256"],
                    record["derived_label_sha256"],
                ])
    return _json_sha256({
        "yaml": {
            "path": "",
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "nc": len(CLASS_NAMES),
            "names": list(CLASS_NAMES),
        },
        "records": rows,
    })


def _dataset_manifest_payload(
    records: list[dict],
    archives: list[dict],
    conversion_audit: dict,
    source_audit: dict,
    holdout_audit: dict,
) -> dict:
    retained_records = [record for record in records if record["retained"]]
    test_records = [
        record for record in retained_records if record["raw_split"] == "test-dev"
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "VisDrone2019-DET",
        "protocol_id": PROTOCOL_ID,
        "metric_scope": (
            "derived_10_class_coco_style_ap_not_official_visdrone_ignore_region_metric"
        ),
        "archive_identity_scope": (
            "locally_pinned_download_identity_not_an_official_published_checksum"
        ),
        "archives": archives,
        "raw_layout": {
            "train": "VisDrone2019-DET-train/{images,annotations}",
            "val": "VisDrone2019-DET-val/{images,annotations}",
            "test-dev": "{images,annotations}",
        },
        "class_names": list(CLASS_NAMES),
        "category_to_label": {str(index): index - 1 for index in range(1, 11)},
        "annotation_parser_policy": {
            "fields": 8,
            "allow_single_empty_trailing_field": True,
            "strict_integer_fields": True,
            "strict_score_category_consistency": True,
            "strict_in_image_bbox": True,
        },
        "conversion_policy": {
            "trainable_categories": list(range(1, 11)),
            "ignored_categories": [0, 11],
            "drop_zero_area_rows": True,
            "drop_exact_duplicate_trainable_rows": True,
            "clip_boxes": False,
            "retain_background_images": True,
        },
        "source_identity_policy": {
            "algorithm": source_audit["algorithm"],
            "filename_pattern": VISDRONE_STEM_RE.pattern,
            "claim_scope": "filename-derived source groups, not official sequence IDs",
            "holdout_priority": list(HOLDOUT_PRIORITY),
        },
        "conversion_audit": conversion_audit,
        "source_component_audit": source_audit,
        "holdout_audit": holdout_audit,
        "retained_selection_sha256": _selection_digest(retained_records),
        "common_test_selection_sha256": _selection_digest(test_records),
        "records": [_public_record(record) for record in sorted(
            records, key=lambda row: str(row["image_key"])
        )],
        "invariants": {
            "raw_files_modified": False,
            "records_moved_between_official_splits": False,
            "official_split_complete_after_cleaning": False,
            "retained_records_keep_original_split_role": True,
            "retained_cross_split_source_groups": 0,
            "common_test_fixed_across_partitions": True,
        },
    }


def _construct(
    raw_root: Path,
    expected_counts: Mapping[str, int],
    archive_specs: Mapping | None,
) -> tuple[list[dict], dict[str, list[dict]], dict]:
    archives, archive_inventory = _archive_audit(
        raw_root, archive_specs, expected_counts
    )
    records, conversion_audit = _load_records(
        raw_root, expected_counts, archive_inventory
    )
    source_audit = build_source_components(records)
    retained, holdout_audit = apply_exclusive_holdout(records)
    dataset = _dataset_manifest_payload(
        records, archives, conversion_audit, source_audit, holdout_audit
    )
    return records, retained, dataset


def build_protocol(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    seeds: Sequence[int] = (42, 43, 44),
    num_clients: int = 3,
    alpha: float = 0.1,
    expected_counts: Mapping[str, int] | None = None,
    archive_specs: Mapping | None = EXPECTED_ARCHIVES,
) -> dict:
    """Build six immutable manifests and local YOLO trees atomically."""
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    expected_counts = dict(EXPECTED_COUNTS if expected_counts is None else expected_counts)
    if set(expected_counts) != set(RAW_SPLITS):
        raise ValueError(f"expected_counts must cover {RAW_SPLITS}")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    if num_clients <= 0 or len(set(map(int, seeds))) != len(seeds):
        raise ValueError("num_clients must be positive and seeds must be unique")
    if not math.isfinite(float(alpha)) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    records, retained, dataset_payload = _construct(
        raw_root, expected_counts, archive_specs
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.build.", dir=output_root.parent))
    try:
        dataset_path = stage / "dataset_manifest.json"
        _write_json(dataset_path, dataset_payload)
        dataset_sha = _write_checksum(dataset_path)
        common_test_sha = dataset_payload["common_test_selection_sha256"]
        manifest_rows = []
        for partition in ("iid", "dirichlet"):
            for seed_value in map(int, seeds):
                tag = _partition_tag(partition, seed_value, num_clients, alpha)
                payload, assignments = _build_assignment_payload(
                    retained, partition, seed_value, num_clients, alpha
                )
                payload["dataset_manifest_sha256"] = dataset_sha
                payload["common_test_selection_sha256"] = common_test_sha
                tree = _build_yolo_tree(
                    stage, tag, assignments, retained, num_clients
                )
                payload["logical_yolo_tree_sha256"] = _logical_yolo_tree_sha256(
                    assignments, retained, num_clients
                )
                local_tree_digest = generated_yolo_tree_sha256(str(tree))
                manifest_path = stage / "manifests" / f"split_{tag}.json"
                _write_json(manifest_path, payload)
                manifest_sha = _write_checksum(manifest_path)
                manifest_rows.append({
                    "partition": partition,
                    "seed": seed_value,
                    "manifest": manifest_path.relative_to(stage).as_posix(),
                    "manifest_sha256": manifest_sha,
                    "yolo_tree": tree.relative_to(stage).as_posix(),
                    "logical_yolo_tree_sha256": payload[
                        "logical_yolo_tree_sha256"
                    ],
                    "local_yolo_tree_sha256": local_tree_digest,
                })
                print(f"[Build] {tag}", file=sys.stderr)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "status": "pass",
            "protocol_id": PROTOCOL_ID,
            "dataset_manifest_sha256": dataset_sha,
            "common_test_selection_sha256": common_test_sha,
            "manifest_count": len(manifest_rows),
            "manifests": manifest_rows,
            "raw_image_count": len(records),
            "retained_image_count": sum(map(len, retained.values())),
        }
        _write_json(stage / "evidence" / "build_summary.json", summary)
        _write_checksum(stage / "evidence" / "build_summary.json")
        os.replace(stage, output_root)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(f"[PASS] Built VisDrone FL protocol: {output_root}", file=sys.stderr)
    return summary


def _manifest_configs(seeds: Sequence[int], num_clients: int, alpha: float):
    for partition in ("iid", "dirichlet"):
        for seed in map(int, seeds):
            tag = _partition_tag(partition, seed, num_clients, alpha)
            yield partition, seed, tag


def _verify_view(
    view_root: Path,
    expected: Mapping[str, Sequence[str]],
    record_by_key: Mapping[str, dict],
) -> None:
    expected_yaml = {
        "path": "",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": list(CLASS_NAMES),
    }
    with (view_root / "dataset.yaml").open("r", encoding="utf-8") as handle:
        if yaml.safe_load(handle) != expected_yaml:
            raise ValueError(f"YAML mismatch: {view_root / 'dataset.yaml'}")
    for split in MODEL_SPLITS:
        image_dir = view_root / split / "images"
        label_dir = view_root / split / "labels"
        expected_names = {
            Path(record_by_key[key]["image_relative_path"]).name
            for key in expected[split]
        }
        actual_names = {path.name for path in image_dir.iterdir()}
        actual_labels = {path.name for path in label_dir.iterdir()}
        if actual_names != expected_names:
            raise ValueError(f"Image membership mismatch: {image_dir}")
        if actual_labels != {f"{Path(name).stem}.txt" for name in expected_names}:
            raise ValueError(f"Label membership mismatch: {label_dir}")
        for key in expected[split]:
            record = record_by_key[key]
            image_name = Path(record["image_relative_path"]).name
            link = image_dir / image_name
            expected_link_target = os.path.relpath(record["_image_path"], image_dir)
            if (
                not link.is_symlink()
                or os.path.isabs(os.readlink(link))
                or os.readlink(link) != expected_link_target
                or Path(os.path.realpath(link)) != Path(record["_image_path"])
            ):
                raise ValueError(f"Image link mismatch: {link}")
            label = label_dir / f"{Path(image_name).stem}.txt"
            if label.read_text(encoding="utf-8") != record["_label_text"]:
                raise ValueError(f"Derived label mismatch: {label}")


def verify_protocol(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    seeds: Sequence[int] = (42, 43, 44),
    num_clients: int = 3,
    alpha: float = 0.1,
    expected_counts: Mapping[str, int] | None = None,
    archive_specs: Mapping | None = EXPECTED_ARCHIVES,
) -> dict:
    """Reconstruct every decision from raw input and verify generated artifacts."""
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    expected_counts = dict(EXPECTED_COUNTS if expected_counts is None else expected_counts)
    if not output_root.is_dir():
        raise FileNotFoundError(output_root)
    records, retained, expected_dataset = _construct(
        raw_root, expected_counts, archive_specs
    )
    dataset_path = output_root / "dataset_manifest.json"
    dataset_sha = _verify_checksum(dataset_path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        actual_dataset = json.load(handle)
    if actual_dataset != expected_dataset:
        raise ValueError("dataset_manifest.json differs from raw reconstruction")

    record_by_key = _records_by_key(records)
    checked = []
    for partition, seed, tag in _manifest_configs(seeds, num_clients, alpha):
        path = output_root / "manifests" / f"split_{tag}.json"
        manifest_sha = _verify_checksum(path)
        with path.open("r", encoding="utf-8") as handle:
            actual = json.load(handle)
        expected, assignments = _build_assignment_payload(
            retained, partition, seed, num_clients, alpha
        )
        expected["dataset_manifest_sha256"] = dataset_sha
        expected["common_test_selection_sha256"] = expected_dataset[
            "common_test_selection_sha256"
        ]
        tree = output_root / "yolo" / tag
        actual_tree_digest = generated_yolo_tree_sha256(str(tree))
        expected["logical_yolo_tree_sha256"] = _logical_yolo_tree_sha256(
            assignments, retained, num_clients
        )
        if actual != expected:
            raise ValueError(f"Partition manifest differs from reconstruction: {path}")
        for client_id in range(num_clients):
            selected = {
                split: assignments[split][client_id] for split in MODEL_SPLITS
            }
            _verify_view(
                tree / f"client_{client_id}", selected, record_by_key,
            )
        full = {
            MODEL_SPLIT[raw_split]: [record["image_key"] for record in split_records]
            for raw_split, split_records in retained.items()
        }
        _verify_view(
            tree / "full", full, record_by_key
        )
        checked.append({
            "partition": partition,
            "seed": seed,
            "manifest_sha256": manifest_sha,
            "logical_yolo_tree_sha256": actual["logical_yolo_tree_sha256"],
            "local_yolo_tree_sha256": actual_tree_digest,
        })
        print(f"[Verify] {tag}", file=sys.stderr)

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "protocol_id": PROTOCOL_ID,
        "dataset_manifest_sha256": dataset_sha,
        "common_test_selection_sha256": expected_dataset[
            "common_test_selection_sha256"
        ],
        "manifest_count": len(checked),
        "manifests": checked,
        "raw_images": len(records),
        "retained_images": sum(map(len, retained.values())),
    }
    print(
        "[PASS] VisDrone source-clean manifests, assignments, symlinks, labels, "
        "YAML files and checksums match the raw data",
        file=sys.stderr,
    )
    return report


def _parse_seeds(values: Sequence[str]) -> tuple[int, ...]:
    result = tuple(int(value) for value in values)
    if not result or any(value < 0 for value in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("seeds must be unique non-negative integers")
    return result


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", default=("42", "43", "44"))
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument(
        "--skip-archive-identity-check",
        action="store_true",
        help="Only for synthetic tests; official builds must retain the default archive gate.",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Create all six manifests and YOLO trees")
    verify = subparsers.add_parser("verify", help="Read-only reconstruction and verification")
    _add_common_arguments(build)
    _add_common_arguments(verify)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = _parse_seeds(args.seeds)
    archive_specs = None if args.skip_archive_identity_check else EXPECTED_ARCHIVES
    kwargs = {
        "seeds": seeds,
        "num_clients": args.num_clients,
        "alpha": args.dirichlet_alpha,
        "archive_specs": archive_specs,
    }
    if args.command == "build":
        report = build_protocol(args.raw_root, args.output_root, **kwargs)
    else:
        report = verify_protocol(args.raw_root, args.output_root, **kwargs)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
