#!/usr/bin/env python3
"""Candidate Python translation of the pinned VisDrone DET MATLAB evaluator.

Do not label results official-equivalent until validate_official_oracle.py passes
against the pinned original MATLAB files on an available MATLAB/Octave runtime.
This follows the source literally, including repeated evalClass indices, the
ground-truth-count denominator, pre-class global maxDets, and pixel-mask ignore
filtering. It does not silently replace those rules with COCO evaluation.

Original research toolkit: https://github.com/VisDrone/VisDrone2018-DET-toolkit
Original README: "This code library is for research purpose only". See
OFFICIAL_EVALUATOR_PROVENANCE.json for exact source identities and attribution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import numpy as np

OFFICIAL_COMMIT = "005445782213e20cb91bc50a597db3dd949e749a"
PROFILE = "visdrone_det_toolkit_0054457_literal_candidate_v1"
THRESHOLDS = tuple(0.50 + 0.05 * index for index in range(10))
MAX_DETS = (1, 10, 100, 500)
CLASS_NAMES = (
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
)


def _rows(value, columns):
    result = np.asarray(value, dtype=np.float64)
    if result.size == 0:
        return np.empty((0, columns), dtype=np.float64)
    if result.ndim == 1:
        result = result[None, :]
    if result.ndim != 2 or result.shape[1] < columns:
        raise ValueError("Expected a 2-D array with at least %d columns" % columns)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite annotation or detection row")
    return result.copy()


def matlab_round(value):
    """MATLAB rounds halves away from zero; NumPy round is not equivalent."""
    array = np.asarray(value, dtype=np.float64)
    return np.copysign(np.floor(np.abs(array) + 0.5), array)


def drop_objects_in_ignored_regions(gt, det, height, width):
    """Literal 1-based mask/integral-image behavior of dropObjectsInIgr.m."""
    gt = _rows(gt, 8)
    det = _rows(det, 8)
    height, width = int(height), int(width)
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive")
    foreground = gt[gt[:, 5] != 0].copy()
    ignored = np.maximum(1.0, gt[gt[:, 5] == 0, :4])
    if not len(ignored):
        return foreground, det
    # The original uses annotations as MATLAB indices, not rounded floats.
    if not np.array_equal(ignored, np.floor(ignored)):
        raise ValueError("Ignored-region coordinates must be integral for the official toolkit")
    mask = np.zeros((height, width), dtype=np.int64)
    for left, top, box_width, box_height in ignored.astype(np.int64):
        right = min(width, left + box_width)
        bottom = min(height, top + box_height)
        if top <= bottom and left <= right:
            mask[top - 1:bottom, left - 1:right] = 1
    integral = mask.cumsum(axis=0).cumsum(axis=1)

    def retain(rows):
        if not len(rows):
            return rows
        pos = np.maximum(1.0, matlab_round(rows[:, :4])).astype(np.int64)
        x = np.clip(pos[:, 0], 1, width) - 1
        y = np.clip(pos[:, 1], 1, height) - 1
        w, h = pos[:, 2], pos[:, 3]
        x2 = np.minimum(width - 1, x + w)
        y2 = np.minimum(height - 1, y + h)
        area = integral[y, x] + integral[y2, x2] - integral[y, x2] - integral[y2, x]
        return rows[area / (h.astype(np.float64) * w) < 0.5]

    return retain(foreground), retain(det)


def prepare_records(gt, det, height, width):
    gt, det = drop_objects_in_ignored_regions(gt, det, height, width)
    # saveAnnoRes uses two masks from newgt, not a sequential complement.
    original_score = gt[:, 4].copy()
    gt[original_score == 0, 4] = 1
    gt[original_score == 1, 4] = 0
    return gt, det


def overlap_areas(det, gt, ignored):
    det, gt = np.asarray(det), np.asarray(gt)
    if not len(det) or not len(gt):
        return np.zeros((len(det), len(gt)), dtype=np.float64)
    ends_det = det[:, :2] + det[:, 2:4]
    ends_gt = gt[:, :2] + gt[:, 2:4]
    extent = np.minimum(ends_det[:, None], ends_gt) - np.maximum(det[:, None, :2], gt[:, :2])
    intersection = np.maximum(0.0, extent).prod(axis=2)
    da = det[:, 2] * det[:, 3]
    ga = gt[:, 2] * gt[:, 3]
    denominator = np.where(np.asarray(ignored)[None, :], da[:, None], da[:, None] + ga - intersection)
    result = np.zeros_like(intersection)
    np.divide(intersection, denominator, out=result, where=(intersection > 0))
    return result


def eval_res(gt0, det0, threshold=0.7):
    """evalRes.m default mul=0, with stable MATLAB ordering and tie handling."""
    gt0, det0 = _rows(gt0, 5)[:, :5], _rows(det0, 5)[:, :5]
    gt = gt0[np.argsort(gt0[:, 4], kind="stable")].copy()
    det = det0[np.argsort(-det0[:, 4], kind="stable")].copy()
    det = np.column_stack((det, np.zeros(len(det))))
    gt[:, 4] = -gt[:, 4]
    overlaps = overlap_areas(det[:, :4], gt[:, :4], gt[:, 4] == -1)
    for index in range(len(det)):
        available = (gt[:, 4] != 1) & (overlaps[index] >= threshold)
        # Standard GT is preferred over ignored GT even at lower overlap.
        normal = np.flatnonzero(available & (gt[:, 4] == 0))
        candidates = normal if len(normal) else np.flatnonzero(available & (gt[:, 4] == -1))
        if len(candidates):
            values = overlaps[index, candidates]
            best = candidates[np.flatnonzero(values == values.max())[-1]]
            if gt[best, 4] == 0:
                gt[best, 4] = 1
                det[index, 5] = 1
            else:
                det[index, 5] = -1
    return gt, det


def voc_ap(recall, precision):
    recall, precision = np.asarray(recall), np.asarray(precision)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    change = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[change] - mrec[change - 1]) * mpre[change]))


def calc_accuracy(all_gt, all_det):
    """Official calcAccuracy.m profile; inputs are already ignore-processed."""
    if len(all_gt) != len(all_det):
        raise ValueError("GT/detection image counts differ")
    ap = np.zeros((10, 10), dtype=np.float64)
    ar = np.zeros((10, 10, 4), dtype=np.float64)
    eval_class = []
    for class_index in range(10):
        category = class_index + 1
        # Deliberately repeated once per image, as in the pinned source.
        eval_class.extend(class_index for gt in all_gt if np.any(gt[:, 5] == category))
        for threshold_index, threshold in enumerate(THRESHOLDS):
            for cap_index, cap in enumerate(MAX_DETS):
                gt_matches, det_matches = [], []
                for gt, det in zip(all_gt, all_det):
                    gt0 = gt[gt[:, 5] == category, :5]
                    limited = det[:cap]
                    det0 = limited[limited[:, 5] == category, :5]
                    gt1, det1 = eval_res(gt0, det0, threshold)
                    gt_matches.append(gt1[:, 4])
                    det_matches.append(det1[:, 4:6])
                gm = np.concatenate(gt_matches) if gt_matches else np.empty(0)
                dm = np.concatenate(det_matches) if det_matches else np.empty((0, 2))
                ordered = dm[np.argsort(-dm[:, 0], kind="stable")]
                tp = np.cumsum(ordered[:, 1] == 1)
                recall = tp / max(1, len(gm))
                if len(recall):
                    ar[class_index, threshold_index, cap_index] = recall.max()
            # AP uses the loop's last cap=500 only.
            fp = np.cumsum(ordered[:, 1] == 0)
            precision = tp / np.maximum(1, fp + tp)
            ap[class_index, threshold_index] = voc_ap(recall, precision)
    if not eval_class:
        raise ValueError("No evaluated foreground categories in the selected image set")
    metrics = {
        "AP": float(ap[eval_class].mean()),
        "AP50": float(ap[eval_class, 0].mean()),
        "AP75": float(ap[eval_class, 5].mean()),
    }
    metrics.update({"AR%d" % cap: float(ar[eval_class, :, i].mean()) for i, cap in enumerate(MAX_DETS)})
    return {
        "metrics": metrics,
        "metrics_percent": {key: value * 100.0 for key, value in metrics.items()},
        "metric_scale": {"metrics": "0_to_1", "metrics_percent": "0_to_100"},
        "per_class": [
            {"category_id": i + 1, "name": CLASS_NAMES[i], "images_with_gt": eval_class.count(i),
             "AP": float(ap[i].mean()), "AP50": float(ap[i, 0]), "AP75": float(ap[i, 5])}
            for i in range(10)
        ],
        "AP_class_iou": ap.tolist(),
        "AR_class_iou_maxDets": ar.tolist(),
        "eval_class_indices_one_based_including_repetitions": [i + 1 for i in eval_class],
        "image_count": len(all_gt),
        "evaluation_profile": PROFILE,
        "official_source_commit": OFFICIAL_COMMIT,
        "oracle_validation_required": True,
        "semantic_notes": [
            "Literal pinned toolkit behavior; not COCO API evaluation.",
            "Final class means follow repeated evalClass indices in the official code.",
            "Input row order is preserved before the global per-image maxDets cap.",
        ],
    }


def evaluate(gt_by_stem: Mapping, det_by_stem: Mapping, image_sizes: Mapping):
    """Evaluate raw Nx8 rows; image_sizes maps each stem to (height,width)."""
    if not gt_by_stem:
        raise ValueError("Empty ground-truth image set")
    all_gt, all_det = [], []
    for stem in sorted(gt_by_stem):
        if stem not in image_sizes:
            raise ValueError("Missing image size: " + stem)
        height, width = image_sizes[stem]
        gt, det = prepare_records(gt_by_stem[stem], det_by_stem.get(stem, []), height, width)
        all_gt.append(gt)
        all_det.append(det)
    result = calc_accuracy(all_gt, all_det)
    result["image_ids"] = sorted(gt_by_stem)
    return result


def evaluate_records(records):
    records = list(records)
    stems = [str(record["image_id"]) for record in records]
    if len(stems) != len(set(stems)):
        raise ValueError("Duplicate image ID")
    return evaluate(
        {stem: record["gt"] for stem, record in zip(stems, records)},
        {stem: record["detections"] for stem, record in zip(stems, records)},
        {stem: (record["height"], record["width"]) for stem, record in zip(stems, records)},
    )


def load_rows(path):
    """Accept official 8-column integer/float text plus one trailing comma."""
    rows = []
    for line_index, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = [part.strip() for part in line.strip().split(",")]
        if len(fields) == 9 and fields[-1] == "":
            fields.pop()
        if len(fields) != 8:
            raise ValueError("%s:%d expected 8 fields" % (path, line_index))
        rows.append([float(part) for part in fields])
    return _rows(rows, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth-dir", "--gt-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", "--det-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--image-sizes-json", type=Path, help="stem -> [height,width]")
    parser.add_argument("--image-list", type=Path, help="JSON array of stems, or one image stem per line")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = sorted(p.stem for p in args.ground_truth_dir.glob("*.txt"))
    if args.image_list:
        content = args.image_list.read_text().strip()
        names = json.loads(content) if content.startswith("[") else [line.strip() for line in content.splitlines() if line.strip()]
        if not isinstance(names, list) or not all(isinstance(name, str) and name and Path(name).name == name for name in names):
            raise ValueError("Image IDs must be a list of plain filename stems")
        if len(names) != len(set(names)):
            raise ValueError("Duplicate image IDs in --image-list")
    if args.image_sizes_json:
        sizes = json.loads(args.image_sizes_json.read_text())
    else:
        if not args.image_dir:
            parser.error("Supply --image-dir or --image-sizes-json")
        from PIL import Image
        sizes = {}
        for stem in names:
            with Image.open(args.image_dir / (stem + ".jpg")) as image:
                sizes[stem] = (image.height, image.width)
    gt, det = {}, {}
    for stem in names:
        gt[stem] = load_rows(args.ground_truth_dir / (stem + ".txt"))
        pred_path = args.prediction_dir / (stem + ".txt")
        if not pred_path.is_file():
            raise FileNotFoundError("Missing prediction file; use an empty file for no detections: " + str(pred_path))
        det[stem] = load_rows(pred_path)
    result = evaluate(gt, det, sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"profile": PROFILE, "metrics_percent": result["metrics_percent"], "oracle_validation_required": True}, indent=2))


if __name__ == "__main__":
    main()
