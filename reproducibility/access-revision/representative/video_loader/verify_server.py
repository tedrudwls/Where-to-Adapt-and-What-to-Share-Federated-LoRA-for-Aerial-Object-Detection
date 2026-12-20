"""CPU-only acceptance: frozen UID population -> six data views -> actual RT-DETR loader."""
import argparse
import collections
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback
from types import SimpleNamespace

from loader import (CLASSES, CONDITIONS, COCO_SHA, POLICY, SEEDS, check_sums,
                    data_info_from_manifest, expected_views, label_text, load_inputs,
                    materialize, prepare_data, read, require, save, sha,
                    verify_images, verify_materialized)


def core_hashes(project):
    names = ["main.py", "data/dataset.py", "trainers/trainer.py", "trainers/fl_server.py",
             "configs/config.py", "models/rtdetr_lora.py", "utils/dataset_paths.py"]
    return {name: sha(project / name) for name in names if (project / name).is_file()}


def statistics(inputs, root):
    import numpy as np
    _, views = expected_views(inputs, root)
    result = {}
    all_train = np.array([sum(r["raw_class_boxes"].get(c, 0) for r in views["pooled/train"]) for c in CLASSES], dtype=float)
    p = all_train / all_train.sum()
    js_by_seed = {}
    for seed in SEEDS:
        js_by_seed[seed] = {}
        for condition in CONDITIONS:
            clients, values = [], []
            for client in range(3):
                rows = views["cells/%s_s%d/client_%d/train" % (condition, seed, client)]
                hist = np.array([sum(r["raw_class_boxes"].get(c, 0) for r in rows) for c in CLASSES], dtype=float)
                require(4248 <= len(rows) <= 5192, "Client size constraint failed")
                q = hist / hist.sum()
                mid = (p + q) / 2
                positive = q > 0
                value = 0.5 * (np.sum(p * np.log(p / mid)) + np.sum(q[positive] * np.log(q[positive] / mid[positive])))
                values.append(float(value))
                clients.append({"images": len(rows), "boxes": list(map(int, hist)), "js_nats": float(value)})
            mean_js = sum(values) / 3
            js_by_seed[seed][condition] = mean_js
            result[condition + "_s" + str(seed)] = {"clients": clients, "equal_client_mean_js_nats": mean_js}
    for seed, values in js_by_seed.items():
        require(values[CONDITIONS[1]] >= 0.1 and values[CONDITIONS[1]] - values[CONDITIONS[0]] >= 0.05,
                "Frozen heterogeneity separation failed: seed " + str(seed))
    for role in ("validation", "test"):
        for client in range(3):
            rows = views["evaluation/%s/client_%d" % (role, client)]
            require(all(sum(r["raw_class_boxes"].get(c, 0) for r in rows) >= 10 for c in CLASSES), "Evaluation class support constraint failed")
    return result


def cpu_runtime_checks(project, inputs, root, manifests):
    # Import existing code, never the old prepare_data() or get_args()/main().
    sys.path.insert(0, str(project))
    import numpy as np
    import torch
    import ultralytics
    from trainers.trainer import build_rtdetr_dataloader
    fl_module = importlib.import_module("trainers.fl_server")
    existing_validator = getattr(fl_module, "_validate_data_info", None)
    args = SimpleNamespace(num_clients=3, num_classes=4, img_size=320, batch_size=2,
                           num_workers=0, close_mosaic_epochs=0, seed=0, device="cpu")
    rows, views = expected_views(inputs, root)
    by_name = {r["view_file_name"]: r for r in rows}
    requests = {}
    for manifest in manifests:
        data = data_info_from_manifest(manifest)
        for name in ("client_yamls", "client_sizes", "client_eval_sizes", "client_splits"):
            require(len(data[name]) == 3, "Runtime data_info client count mismatch")
        require(all(size == len(ids) and size > 0 for size, ids in zip(data["client_sizes"], data["client_splits"])), "Runtime train count mismatch")
        require(all(all(size[role] > 0 for role in ("val", "test")) for size in data["client_eval_sizes"]), "Runtime evaluation count mismatch")
        if callable(existing_validator):
            existing_validator(args, data)
        require(data["class_names"] == CLASSES, "Runtime class contract failed")
        for y in data["client_yamls"] + [data["full_yaml"]]:
            definition = read(y)
            for split in ("train", "val", "test"):
                requests.setdefault(definition[split], (y, split))
    reports = []
    for position, (image_dir, (yaml_file, split)) in enumerate(sorted(requests.items()), 1):
        print("[CPU LOADER %d/%d] %s" % (position, len(requests), image_dir), flush=True)
        dataset, batches = build_rtdetr_dataloader(yaml_file, split, args, augment=False, batch_size=2)
        expected_names = {p.name for p in Path(image_dir).iterdir()}
        require({Path(p).name for p in dataset.im_files} == expected_names, "Runtime dropped or added image files")
        require(len(dataset.labels) == len(expected_names), "Runtime labels/image count mismatch")
        for label in dataset.labels:
            r = by_name[Path(label["im_file"]).name]
            text = label_text(inputs["originals"][r["original_uid"]], inputs["annotations"][r["original_uid"]])
            target = np.array([[float(v) for v in line.split()] for line in text.splitlines()], dtype=np.float32).reshape(-1, 5)
            require(label.get("normalized") is True and label.get("bbox_format") == "xywh", "Unexpected runtime box format")
            require(np.array_equal(label["cls"].reshape(-1), target[:, 0]), "Runtime class labels changed")
            require(label["bboxes"].shape == target[:, 1:].shape and np.allclose(label["bboxes"], target[:, 1:], rtol=0, atol=2e-7), "Runtime bbox labels changed")
        batch = next(iter(batches))
        require(batch["img"].ndim == 4 and batch["img"].shape[1] == 3, "Runtime image channel/layout mismatch")
        require(batch["img"].device.type == "cpu" and torch.isfinite(batch["img"]).all().item(), "Invalid/non-CPU image batch")
        for batch_index, file_name in enumerate(batch["im_file"]):
            r = by_name[Path(file_name).name]
            expected_count = len(inputs["annotations"][r["original_uid"]])
            require(int((batch["batch_idx"] == batch_index).sum()) == expected_count, "Collated batch lost labels")
        reports.append({"image_dir": image_dir, "images": len(dataset), "batch_images": len(batch["im_file"]),
                        "batch_shape": list(batch["img"].shape), "device": "cpu", "augment": False})
    require(len(reports) == 27, "Expected 18 train + six fixed evaluation + three pooled views")
    return {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "dataloader_views_checked": len(reports), "views": reports,
            "existing_fl_data_info_validator_available": callable(existing_validator),
            "model_forward_backward_performed": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--historical-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out, project = args.output.resolve(), args.project.resolve()
    out.mkdir(exist_ok=True)
    require(not (out / "dataset").exists() and not (out / "READY").exists(), "Output must be a new check directory")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Set CUDA_VISIBLE_DEVICES='' for CPU verification")
    package = Path(__file__).resolve().parent
    before_core = core_hashes(project)
    before_package = {str(p.relative_to(package)): sha(p) for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    receipt = {"status": "running", "policy": POLICY, "gpu_used": False, "training_performed": False,
               "model_forward_backward_performed": False, "existing_core_unchanged_verified": False,
               "raw_dataset_unchanged_verified": False, "training_split_activated": False}
    save(out / "acceptance_receipt.json", receipt)
    try:
        check_sums(package)
        print("[1/6] Frozen metadata, UID coverage, all included image hashes and dimensions", flush=True)
        inputs = load_inputs(package / "frozen", args.data_root, args.historical_manifest, verify_pixels=True)
        print("[2/6] Six frozen manifests; no allocation optimization or group inference", flush=True)
        stats = statistics(inputs, out / "dataset")
        save(out / "partition_statistics.json", stats)
        print("[3/6] New derived image/label directories and UID bijection", flush=True)
        structural = materialize(inputs, out / "dataset")
        save(out / "structural_verification.json", structural)
        print("[4/6] Existing server RT-DETR datasets and CPU collated batches", flush=True)
        runtime = cpu_runtime_checks(project, inputs, out / "dataset", structural["manifests"])
        save(out / "runtime_verification.json", runtime)
        print("[5/6] Recheck views, raw hashes, metadata and existing code immutability", flush=True)
        require(verify_materialized(inputs, out / "dataset") == structural, "Derived views changed during loader checks")
        verify_images(inputs, decode=False)
        require(core_hashes(project) == before_core, "Existing server code changed")
        require({str(p.relative_to(package)): sha(p) for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts} == before_package, "Package changed")
        for split, expected in COCO_SHA.items():
            require(sha(args.data_root / split / "_annotations.coco.json") == expected, "Raw metadata changed")
        require(sha(args.historical_manifest) == read(out / "dataset/source_binding.json")["historical_manifest_sha256"], "Historical manifest changed")
        receipt.update(status="pass", included_images=20229, held_images=2287, video_blocks=285,
                       frozen_manifest_count=6, cpu_dataloader_views=27, image_hash_passes=2,
                       existing_core_sha256=before_core, assignments_sha256=read(out / "dataset/source_binding.json")["assignments_sha256"],
                       dataset_metadata_sha256=sha(out / "dataset/metadata_sha256.json"),
                       package_loader_sha256=sha(package / "loader.py"),
                       existing_core_unchanged_verified=True, raw_dataset_unchanged_verified=True,
                       acceptance_scope="data input and CPU loader only; not model training or convergence",
                       dataset_root=str(out / "dataset"))
        save(out / "acceptance_receipt.json", receipt)
        (out / "READY").write_text(receipt["dataset_metadata_sha256"] + "\n", encoding="utf-8")
        print("[6/6] Exercise accepted prepare_data() interface for all six cells", flush=True)
        for path in structural["manifests"]:
            m = read(path)
            a = SimpleNamespace(split_file=path, num_clients=3, num_classes=4,
                partition_seed=m["partition_seed"], partition="iid" if m["condition"] == CONDITIONS[0] else "dirichlet",
                dirichlet_alpha=0.1, min_bbox_area=0, min_bbox_side=0, drop_empty_images=False)
            require(prepare_data(a) == data_info_from_manifest(path), "Accepted loader interface mismatch")
        (out / "acceptance_receipt.json.sha256").write_text(sha(out / "acceptance_receipt.json") + "  acceptance_receipt.json\n", encoding="utf-8")
        print("[PASS] 20,229 UIDs; 285 video blocks; six manifests; 27 CPU loader views", flush=True)
        print("[STOP] No training launched. Training seeds and experiment matrix remain to be fixed.", flush=True)
    except Exception as error:
        (out / "READY").unlink(missing_ok=True)
        receipt.update(status="fail", error=str(error))
        save(out / "acceptance_receipt.json", receipt)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
