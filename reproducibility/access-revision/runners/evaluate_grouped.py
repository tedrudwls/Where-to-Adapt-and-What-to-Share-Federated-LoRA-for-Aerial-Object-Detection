"""Restore one validation-selected video-grouped AOD-4 run and score its frozen test views."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "representative"
sys.path.insert(0, str(REP / "representative"))
import representative_eval as reference
import restore_one
import evaluate_one
import finite_warmup

require = reference.check
read = restore_one.read_json
sha = restore_one.sha
FAIR = "lora_fair_rtdetr_v1"
SETTINGS = {"iterations": 1000, "learning_rate": 0.01, "lambda_reg": 1.0, "epsilon": 1e-8}


def recipes():
    rows = json.loads((REP / "provenance/new84_recipes.json").read_text())
    by_name = {r["exp_name"]: r for r in rows}
    require(len(rows) == len(by_name) == 84, "Expected 84 distinct video recipes")
    return by_name


def best_round(result):
    require(result["status"] == "complete" and result["result_kind"] == "federated_validation_only"
            and result["test_evaluation_performed"] is False and result["rounds_executed"] == 20,
            "Expected a completed validation-only training result")
    history = result["round_metrics"]
    require([r["round"] for r in history] == list(range(1, 21)), "Incomplete or unordered validation history")
    values = [r["client_summary"]["AP"]["macro_mean"] for r in history]
    require(all(math.isfinite(x) for x in values), "Nonfinite validation AP")
    selected = 1 + values.index(max(values))
    require(result["selection"]["criterion"] == "best_macro_client_local_val_AP"
            and result["selection"]["round"] == selected, "Recorded selection differs from earliest maximum")
    return selected


def make_record(run, recipe, published):
    manifest = read(run / "run_manifest.json")
    args = manifest["arguments"]
    require(run.name == recipe["exp_name"] and manifest["status"] == "complete"
            and Path(args["exp_dir"]).resolve() == run, "Training run identity differs")
    expected_args = dict(recipe["arguments_excluding_host_paths"])
    if expected_args["partition"] == "iid":
        expected_args["dirichlet_alpha"] = None  # Serialized manifest omits the skew parameter for IID.
    for key, expected in expected_args.items():
        require(args.get(key) == expected, "Frozen argument differs: " + key)
    result_path = run / "fl_validation_results.json"
    result = read(result_path)
    selected = best_round(result)
    selection = result["selection"]
    model = run / "weights/best_federated.pt"
    require((run / selection["checkpoint"]).resolve() == model and not model.is_symlink(),
            "Expected selected, regular best_federated checkpoint")
    digest = sha(model)
    require(selection["checkpoint_sha256"] == digest, "Selected checkpoint bytes differ")
    split = Path(args["split_file"]).resolve()
    split_digest = sha(split)
    require(split_digest == result["split_manifest_sha256"] == manifest["split_file_sha256"],
            "Run, result and split disagree")
    values = result["round_metrics"][selected-1]["client_summary"]
    gate = {"status": "pass", "selected_round": selected, "rounds_executed": 20, "test_evaluation_performed": False,
            "validation_metrics": {k: values[k]["macro_mean"] for k in ("AP", "AP50", "AP75")},
            "checkpoint_sha256": {"best_federated.pt": digest}, "split_manifest_sha256": split_digest,
            "result_sha256": sha(result_path)}
    science = {"arguments": args}
    if recipe["study"] == "fair":
        contract = run / "fair_runtime_contract.json"
        gate.update(algorithm=FAIR, fair_runtime_contract_sha256=sha(contract))
        science["science"] = {"aggregation_id": FAIR, "refinement_settings": SETTINGS}
    if published:
        pins = read(Path(__file__).with_name("grouped_selected_digests.json"))[run.name]
        require(sha(run / "run_manifest.json") == pins["run_manifest_sha256"] and
                gate["result_sha256"] == pins["result_sha256"] and
                (selected, digest, split_digest) == (recipe["selected_round"], recipe["checkpoint_sha256"],
                                                      recipe["training_split_manifest_sha256"]),
                "Original training result, selected checkpoint or split differs")
        if recipe["study"] == "fair":
            require(gate["fair_runtime_contract_sha256"] == pins["fair_runtime_contract_sha256"],
                    "Published FAIR contract differs")
    return {"study": recipe["study"], "arguments": args, "row": {"method": recipe["method"], "manifest": str(split),
            "manifest_sha256": split_digest}, "selected_checkpoint": str(model), "selected_checkpoint_sha256": digest,
            "selected_round": selected, "evaluation_manifest": str(split), "evaluation_manifest_sha256": split_digest,
            "scientific_contract": science, "completion_gate": gate}


def distributed_record(path, recipe, data_check, weights):
    """Bind an independently distributed weight to the accepted selection and rebuilt split."""
    require(data_check and weights, "Weight-only replay requires --data-check and --weights")
    base, ckpt = weights.resolve(), path.resolve()
    require(sha(base) == recipe["base_sha256"], "Pretrained source bytes differ")
    with (ROOT / "artifacts/checkpoints.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["checkpoint_cohort"] == "AOD4_video_new84"
                and r["checkpoint_run"] == recipe["exp_name"]]
    digest = sha(ckpt)
    require(len(rows) == 1 and rows[0]["original_sha256"] == recipe["checkpoint_sha256"] and
            digest in {rows[0][k] for k in ("original_sha256", "candidate_sha256", "public_sha256")},
            "The supplied file is not a verified weight for this setting")
    dataset = data_check.resolve() / "dataset"
    key = "%s_s%d" % (recipe["condition"], recipe["partition_seed"])
    split = dataset / "cells" / key / "manifest.json"
    v = dict(recipe["arguments_excluding_host_paths"], model_weights=str(base), split_file=str(split),
             data_root=read(dataset / "source_binding.json")["raw_root"])
    frozen = read(Path(__file__).with_name("grouped_selected_digests.json"))[recipe["exp_name"]]
    # The restorer checks the training split recorded in the checkpoint. The normalized local split
    # and its original byte digest are independently verified before this identity is used below.
    gate = {"validation_metrics": frozen["validation_metrics"]}
    science = {"arguments": v}
    if recipe["study"] == "fair":
        gate.update(algorithm=FAIR, fair_runtime_contract_sha256=frozen["fair_runtime_contract_sha256"])
        science["science"] = {"aggregation_id": FAIR, "refinement_settings": SETTINGS}
    return {"study": recipe["study"], "arguments": v, "selected_checkpoint": str(ckpt),
            "selected_checkpoint_sha256": digest, "selected_round": recipe["selected_round"],
            "evaluation_manifest": str(split), "evaluation_manifest_sha256": recipe["training_split_manifest_sha256"],
            "scientific_contract": science, "completion_gate": gate}


def smoke(models, info, torch):
    from PIL import Image
    import numpy as np
    dataset = Path(info["split_metadata"]["dataset_root"])
    with (REP / "video_loader/frozen/included_images.jsonl").open() as stream:
        member = next(r for r in map(json.loads, stream) if r["draft_role"] == "validation")
    name = "aod4_%s_%08d%s" % (member["original_split"], member["original_image_id"],
                                Path(member["file_name"]).suffix.lower())
    picture = dataset / "pooled/validation/images" / name
    require(sha(picture) == member["content_sha256"], "Held validation image bytes differ")
    with Image.open(picture) as image:
        pixels = np.array(image.convert("RGB").resize((640, 640)))
    batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to("cuda:0", dtype=torch.float32) / 255
    with torch.inference_mode(), evaluate_one.finite_prediction_hooks(models, torch, 4) as checks:
        for wrapper in models:
            wrapper.model.to("cuda:0").eval()(batch)
    torch.cuda.synchronize()
    require(all(x["actual_image_count"] == 1 for x in checks), "Missing client forward")
    return {"validation_image_sha256": sha(picture), "per_client_forwards": [x["actual_image_count"] for x in checks],
            "test_metrics_computed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "test"))
    parser.add_argument("--run", help="Experiment name from grouped/run.py list")
    provenance = parser.add_mutually_exclusive_group()
    provenance.add_argument("--work", type=Path, help="Workspace of a newly completed grouped/run.py train")
    provenance.add_argument("--published-run-dir", type=Path, help="Original accepted training directory and inputs in place")
    provenance.add_argument("--checkpoint", type=Path, help="One cataloged original or distributed weight")
    parser.add_argument("--weights", type=Path, help="RT-DETR-L pretrained weights for weight-only replay")
    parser.add_argument("--data-check", type=Path, help="Materialization used for a fresh run")
    parser.add_argument("--output", type=Path, help="New evaluation directory, separate from the training run and inputs")
    options = parser.parse_args()
    matrix = recipes()
    if options.action == "check":
        pins = read(Path(__file__).with_name("grouped_selected_digests.json"))
        require(set(pins) == set(matrix), "Frozen selection catalog differs")
        with (ROOT / "artifacts/checkpoints.csv").open() as stream:
            indexes = {r["checkpoint_run"]: r for r in csv.DictReader(stream) if r["checkpoint_cohort"] == "AOD4_video_new84"}
        require(set(indexes) == set(matrix) and all(r["checkpoint_sha256"] == indexes[name]["original_sha256"]
                and r["selected_round"] == int(indexes[name]["selected_at"]) for name, r in matrix.items()),
                "Published index differs from evaluation matrix")
        print("84 selected checkpoint identities and rounds match the release index")
        return
    if not options.run or options.run not in matrix or not options.output:
        parser.error("supply --run and --output")
    row = matrix[options.run]
    if options.checkpoint:
        record = distributed_record(options.checkpoint, row, options.data_check, options.weights)
        source_dirs = [ROOT, options.checkpoint.resolve().parent]
    elif options.work or options.published_run_dir:
        run = (options.published_run_dir or options.work / "results" / options.run).resolve()
        record = make_record(run, row, options.published_run_dir is not None)
        source_dirs = [ROOT, run]
    else:
        parser.error("supply one of --work, --published-run-dir or --checkpoint")
    args = record["arguments"]
    split = Path(record["evaluation_manifest"])
    out = options.output.resolve()
    source_dirs.extend([split.parents[2], Path(args["data_root"]).resolve()])
    require(not out.exists() and all(out != p and p not in out.parents and out not in p.parents for p in source_dirs),
            "Use a new output directory separate from training, package and dataset")
    require(sha(args["model_weights"]) == row["base_sha256"], "Pretrained weights differ")
    if options.work:
        verify = [sys.executable, str(ROOT / "runners/grouped/run.py"), "verify", "--run", options.run,
                  "--work", str(options.work.resolve()), "--raw-root", args["data_root"], "--weights", args["model_weights"]]
        if options.data_check:
            verify.extend(["--data-check", str(options.data_check.resolve())])
        subprocess.run(verify, check=True)
    out.mkdir(parents=True)
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics")
    import torch
    import ultralytics
    require(torch.__version__ == restore_one.EXPECTED_TORCH and torch.version.cuda == restore_one.EXPECTED_CUDA
            and ultralytics.__version__ == restore_one.EXPECTED_ULTRALYTICS and torch.cuda.device_count() == 1,
            "Use the pinned Torch/Ultralytics environment with one visible GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sys.path[:0] = [str(REP / "scripts"), str(REP / "core")]
    import prepare_aod4
    import trainers.fl_server as core
    require(Path(core.__file__).resolve() == REP / "core/trainers/fl_server.py", "Unexpected training core")
    loader = prepare_aod4.checked_loader()
    info = loader.prepare_data(SimpleNamespace(**args))
    key = "%s_s%d" % (row["condition"], row["partition_seed"])
    accepted = prepare_aod4.binding()["accepted_manifests"][key]
    require(prepare_aod4.canonical_digest(prepare_aod4.normalized_manifest(info["split_metadata"])) ==
            accepted["normalized_sha256"] and accepted["original_sha256"] == row["training_split_manifest_sha256"],
            "Split content differs from the original and portable split binding")
    local_digest = info["split_manifest_sha256"]
    if options.checkpoint:
        info = dict(info, split_manifest_sha256=accepted["original_sha256"])
        payload = torch.load(record["selected_checkpoint"], map_location="cpu", weights_only=True)
        arch = payload["architecture"]
        require(arch["model_weight_sha256"] == sha(args["model_weights"]) == row["base_sha256"],
                "Architecture references different pretrained weights")
        # A released package may replace this absolute pathname. All architecture and tensor
        # comparisons still run after binding the local base by its independently pinned digest.
        payload = dict(payload, architecture=dict(arch, model_weight_path=args["model_weights"]))
    else:
        require(local_digest == record["evaluation_manifest_sha256"], "Training and evaluation split bytes differ")
        payload = restore_one.load_selected_payload(record, torch)
    models, runtime, restored = evaluate_one.capture_cpu_restoration(payload, record, info, core, torch)
    if options.action == "smoke":
        metrics = smoke(models, info, torch)
    else:
        private = reference.bind_views(info, out / "test_views")
        evaluate_one.prepare_runtime(models, runtime, out / "runtime")
        with finite_warmup.finite_warmup_inputs(models, torch) as warmups:
            with evaluate_one.finite_prediction_hooks(models, torch, 4, warmup_registry=warmups) as checks:
                metrics, before, after = evaluate_one.evaluate_with_state_guard(models, runtime, private, core,
                    "test", torch, synchronize=torch.cuda.synchronize)
        metrics["forward_counts"] = evaluate_one.validate_forward_counts(checks, runtime, private, "test")
        metrics["model_state_before"] = before
        metrics["model_state_after"] = after
        if not options.checkpoint:
            metrics["communication"] = evaluate_one.validation_communication(record)
    require(sha(record["selected_checkpoint"]) == record["selected_checkpoint_sha256"], "Checkpoint changed during evaluation")
    restore_one.save_new(out / "evaluation.json", {"status": "pass", "action": options.action,
        "run": options.run, "selected_round": record["selected_round"], "checkpoint_sha256": record["selected_checkpoint_sha256"],
        "checkpoint_from_catalog": not options.work, "local_manifest_sha256": local_digest,
        "original_split_sha256": accepted["original_sha256"], "restoration": restored, **metrics})
    print("Result", out / "evaluation.json")


if __name__ == "__main__":
    main()
