"""Restore one validation-selected study cell and score every official test-dev image."""
import json
import random
import statistics
import tempfile
from pathlib import Path

from replay_helpers import checkpoint_metadata, make_model_args, official_lines, require
from run import HERE, digest, pinned, read

METRICS = ("AP", "AP50", "AP75")


def validate_oracle(report):
    provenance = read(HERE / "OFFICIAL_EVALUATOR_PROVENANCE.json")
    require(report["status"] == "pass" and report["official_commit"] == provenance["commit"],
            "The official-source comparison did not pass for this revision")
    require(report["python_evaluator_sha256"] == digest(HERE / "visdrone_official_eval.py"),
            "Oracle receipt belongs to a different evaluator")
    require(report.get("source_checksums_validated") is True and report["source_checksums"] == provenance["sha256"],
            "Oracle source identities differ")
    require(report["cases_count"] == 11 and len(report["checks"]) == 11 and
            0 <= report["maximum_absolute_error"] <= report["tolerance"] <= 1e-10,
            "The 11-case ignored-region/evaluator comparison is incomplete")


def test_inputs(args, run):
    dataset = read(args.protocol_root / "dataset_manifest.json")
    records = sorted((r for r in dataset["records"] if r["raw_split"] == "test-dev" and r["retained"]),
                     key=lambda r: r["stem"])
    split = read(args.protocol_root / run["split_relative_path"])
    clients = sorted(split["clients"], key=lambda c: c["client_id"])
    require([c["client_id"] for c in clients] == [0, 1, 2], "Unexpected client IDs")
    client_keys = [c["splits"]["test"]["image_keys"] for c in clients]
    keys = [key for group in client_keys for key in group]
    require(len(keys) == len(set(keys)) == len(records) == 1610 and set(keys) == {r["image_key"] for r in records},
            "Client-local test subsets do not partition common test-dev")
    return records, [[key.split("/")[-1] for key in group] for group in client_keys]


def predict(model, device, images, image_list, destination, raw_root):
    from trainers.trainer import _preserve_eval_state
    from visdrone_official_eval import load_rows
    destination.mkdir()
    model.ultralytics_model.predictor = None
    detections = {}
    with _preserve_eval_state(model, eval_device=device):
        model.model.eval()
        stream = model.ultralytics_model.predict(source=str(image_list), stream=True, conf=0.001,
                    iou=0.7, imgsz=640, batch=8, max_det=500, half=False, device=device,
                    save=False, save_txt=False, save_conf=False, save_crop=False, show=False,
                    verbose=False, augment=False, rect=False)
        for r in images:
            p = next(stream, None)
            require(p is not None and Path(p.path).resolve() == (raw_root / r["image_relative_path"]).resolve(),
                    "Unexpected prediction image or early end of prediction stream")
            require(list(p.orig_shape) == [r["height"], r["width"]], "Image dimensions differ")
            boxes = []
            if p.boxes is not None:
                xyxy = p.boxes.xyxy.detach().cpu().tolist()
                scores = p.boxes.conf.detach().cpu().tolist()
                classes = p.boxes.cls.detach().cpu().tolist()
                boxes = [[*coords, score, cls] for coords, score, cls in zip(xyxy, scores, classes)]
            require(len(boxes) <= 300, "RT-DETR native query limit differs")
            file = destination / (r["stem"] + ".txt")
            file.write_text(official_lines(boxes), encoding="ascii")
            detections[r["stem"]] = load_rows(file)
        require(next(stream, None) is None, "Extra predictions")
    model.ultralytics_model.predictor = None
    return detections


def evaluate_run(args, proto, run, mode):
    import numpy as np
    import torch
    from trainers import fl_server
    from visdrone_official_eval import evaluate, load_rows

    oracle = read(args.oracle_report)
    validate_oracle(oracle)
    images, client_groups = test_inputs(args, run)
    gt, sizes = {}, {}
    for r in images:
        path = args.raw_root / r["image_relative_path"]
        require(not any(c in str(path) for c in "\r\n"), "Newline in image path")
        pinned(path, r["image_sha256"])
        ann = args.raw_root / r["annotation_relative_path"]
        pinned(ann, r["annotation_sha256"])
        gt[r["stem"]] = load_rows(ann)
        sizes[r["stem"]] = (r["height"], r["width"])

    checkpoint_sha = digest(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_metadata(payload, run, proto)
    random.seed(run["seed"])
    np.random.seed(run["seed"])
    torch.manual_seed(run["seed"])
    model_args = make_model_args(payload, run, args)
    info = dict(class_names=proto["class_names"], split_manifest_sha256=run["split_sha256"],
                client_sizes=run["train_image_counts"])
    models = fl_server._new_client_models(model_args, info)
    fl_server._apply_checkpoint(payload, models, model_args, info)
    shared = run["method"] in ("full_ft", "lora")
    if shared:
        require(all(m.local_personalized_factor_role() is None for m in models),
                "Shared endpoint has client-local factors")

    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory(prefix="visdrone-images-") as tmp:
        image_list = Path(tmp) / "images.txt"
        image_list.write_text("".join(str(args.raw_root / r["image_relative_path"]) + "\n" for r in images))
        for client_id, group in enumerate(client_groups):
            if client_id == 0 or not shared:
                det = predict(models[client_id], args.device, images, image_list,
                              args.output / ("client_%d" % client_id), args.raw_root)
                common = evaluate(gt, det, sizes)["metrics"]
            local = evaluate({k: gt[k] for k in group}, {k: det[k] for k in group},
                             {k: sizes[k] for k in group})["metrics"]
            rows.append({"client_id":client_id, "shared_predictions_from":0 if shared else client_id,
                         "common":{k:common[k] for k in METRICS}, "local":{k:local[k] for k in METRICS}})
    result = {"run_id":run["run_id"], "status":"complete", "checkpoint_mode":mode,
              "checkpoint_sha256":checkpoint_sha, "selected_round":run["selected_round"],
              "official_commit":oracle["official_commit"], "oracle_report_sha256":digest(args.oracle_report),
              "split_sha256":run["split_sha256"], "metric_scale":"0_to_1", "clients":rows,
              "common_test_images":1610, "worst_client_AP":min(r["local"]["AP"] for r in rows)}
    for population in ("local", "common"):
        result[population + "_macro"] = {k:statistics.mean(r[population][k] for r in rows) for k in METRICS}
    (args.output / "official_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
