"""Evaluate the validation-selected checkpoint of the new representative 20-round run."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import evaluate_one
import finite_warmup
import restore_one

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
CORE = PACKAGE / "core"
BASE_SHA = "6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f"
TEST_CATALOG_SHA = "b442575a12c6cba11582a2a5806edfa37e3026d9a8e54eb8040df2c90cbd5e33"
CLASSES = ["airplane", "bird", "drone", "helicopter"]
CONFIG = {"fl_method":"lora","partition":"iid","partition_seed":42,"seed":1042,
          "lora_rank":8,"lora_alpha":16.0,"num_clients":3,"num_classes":4,
          "fl_rounds":20,"local_epochs":5,"batch_size":8,"img_size":640,
          "fl_validation_only":True,"cross_client_eval":True,"amp":False,
          "apply_lora_backbone":True,"apply_lora_decoder":True,"lr":3e-4,
          "head_lr":1e-4,"grad_clip_norm":0.1,"fedprox_mu":0.0,"reset_optimizer_each_round":True}
CELLSPEC = "group_random_reference__p42__t1042__lora"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def selection_record(run):
    run = Path(run).resolve()
    manifest = restore_one.read_json(run / "run_manifest.json")
    args = manifest["arguments"]
    result_path = run / "fl_validation_results.json"
    result = restore_one.read_json(result_path)
    check(manifest.get("status") == "complete" and result.get("status") == "complete" and
          result.get("test_evaluation_performed") is False and result["rounds_executed"] == 20 and
          result["result_kind"] == "federated_validation_only", "Incomplete validation-only run")
    check(args["exp_name"] == CELLSPEC and Path(args["exp_dir"]).resolve() == run, "Wrong representative run")
    for key, expected in CONFIG.items():
        check(args.get(key) == expected, "Representative argument differs: " + key)
    history = result["round_metrics"]
    check([r["round"] for r in history] == list(range(1, 21)), "Expected twenty consecutive rounds")
    values = [row["client_summary"]["AP"]["macro_mean"] for row in history]
    check(all(math.isfinite(v) for v in values), "Nonfinite validation AP")
    selected = 1 + values.index(max(values))
    selection = result["selection"]
    ckpt = run / "weights/best_federated.pt"
    check(selected == selection["round"] and selection["criterion"] == "best_macro_client_local_val_AP"
          and (run / selection["checkpoint"]).resolve() == ckpt and not ckpt.is_symlink(),
          "Best validation selection does not match the recorded round or checkpoint")
    ckpt_sha = restore_one.sha(ckpt)
    check(ckpt_sha == selection["checkpoint_sha256"], "Selected checkpoint SHA differs")
    split = Path(args["split_file"]).resolve()
    split_sha = restore_one.sha(split)
    check(split_sha == manifest["split_file_sha256"] == result["split_manifest_sha256"],
          "Run result and manifest refer to a different split")
    metrics = {k: history[selected-1]["client_summary"][k]["macro_mean"] for k in ("AP","AP50","AP75")}
    return {"study":"primary", "arguments":args, "row":{"method":"lora","manifest":str(split),"manifest_sha256":split_sha},
            "selected_checkpoint":str(ckpt),"selected_checkpoint_sha256":ckpt_sha,"selected_round":selected,
            "evaluation_manifest":str(split),"evaluation_manifest_sha256":split_sha,
            "scientific_contract":{"arguments":args},
            "completion_gate":{"status":"pass","rounds_executed":20,"test_evaluation_performed":False,
                               "checkpoint_sha256":{"best_federated.pt":ckpt_sha},"validation_metrics":metrics,
                               "selected_round":selected,"result_sha256":restore_one.sha(result_path),
                               "split_manifest_sha256":split_sha}}


def bind_fresh_attempt(run_directory, record):
    import run as training
    check(Path(training.__file__).resolve() == HERE / "run.py", "Unexpected training recipe driver")
    check(training.sha(training.RECIPE) == training.RECIPE_SHA256, "Representative training recipe differs")
    recipe = training.read(training.RECIPE)
    args = record["arguments"]
    work = run_directory.parents[1]
    paths = training.layout(SimpleNamespace(work=work, raw_root=Path(args["data_root"]),
                                           weights=Path(args["model_weights"])), recipe)
    check(Path(paths["experiment"]) == run_directory, "Run is outside the representative workspace")
    pins = training.check_inputs(work, recipe, paths)
    independently_checked = training.verify_result(recipe, paths)
    training_receipt = work / "training_attempt/training_receipt.json"
    actual = training.read(training_receipt)
    check(all(actual.get(k) == v for k, v in independently_checked.items()), "Fresh training receipt differs")
    request_path = work / "training_attempt/request.json"
    request = training.read(request_path)
    check(request["inputs"] == pins and request["package_ledger_sha256"] == training.sha(PACKAGE/"SHA256SUMS"),
          "Training attempt refers to another package, model or split")
    return {"package_ledger_sha256": request["package_ledger_sha256"],
            "training_request_sha256": training.sha(request_path),
            "training_receipt_sha256": training.sha(training_receipt),
            "training_recipe_sha256": training.sha(training.RECIPE)}


def load_catalog():
    path = HERE / "test_view_identities.json"
    check(restore_one.sha(path) == TEST_CATALOG_SHA, "Reference test image, fold or label catalog changed")
    rows = json.loads(path.read_text())
    check(len(rows) == len({r["original_uid"] for r in rows}) == len({r["view_file_name"] for r in rows}) == 2023,
          "Unexpected test UID count")
    check(collections.Counter(r["client_id"] for r in rows) == {0:679,1:669,2:675}, "Reference fold counts differ")
    return rows


def bind_views(info, private):
    """Use new, independent evaluation files after matching rebuilt pooled/fold bytes to the accepted UIDs."""
    root = Path(info["split_metadata"]["dataset_root"])
    rows = load_catalog()
    uid_map = {}
    with (root / "uid_map.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["draft_role"] == "test":
                uid_map[r["original_uid"]] = (r["group_block_id"],r["view_file_name"])
    check(uid_map == {r["original_uid"]:(r["group_block_id"],r["view_file_name"]) for r in rows},
          "Rebuilt test UID/group/names differ")
    check(info["class_names"] == CLASSES and [r["test"] for r in info["client_eval_sizes"]] == [679,669,675],
          "Rebuilt class order or fold counts differ")
    dirs = [root / "pooled/test"] + [root / ("evaluation/test/client_%d" % c) for c in range(3)]
    dst = [private / "pooled"] + [private / ("client_%d" % c) for c in range(3)]
    for i, view in enumerate(dirs):
        names = {r["view_file_name"] for r in rows if i == 0 or r["client_id"] == i-1}
        check({x.name for x in (view / "images").iterdir()} == names and
              {x.name for x in (view / "labels").iterdir()} == {Path(n).stem+".txt" for n in names},
              "Rebuilt test view does not match frozen fold membership")
        for child in ("images","labels"):
            (dst[i] / child).mkdir(parents=True)
    for r in rows:
        name = r["view_file_name"]
        c = 1 + r["client_id"]
        for child, filename, digest in (("images",name,r["content_sha256"]),
                                        ("labels",Path(name).stem+".txt",r["label_sha256"])):
            pooled, fold = dirs[0]/child/filename, dirs[c]/child/filename
            value = pooled.read_bytes()
            check(hashlib.sha256(value).hexdigest() == digest and
                  (pooled.samefile(fold) or restore_one.sha(fold) == digest),
                  "Rebuilt image/label bytes differ: " + name)
            private_pooled = dst[0]/child/filename
            private_pooled.write_bytes(value)
            if child == "images":
                private_fold = dst[c]/child/filename
                private_fold.symlink_to(os.path.relpath(private_pooled, private_fold.parent))
            else:
                (dst[c]/child/filename).write_bytes(value)
    paths = []
    for directory in dst:
        images = str(directory / "images")
        yaml = directory / "test.yaml"
        yaml.write_text(json.dumps({"path":str(directory),"train":images,"val":images,"test":images,
                                    "nc":4,"names":CLASSES,"channels":3})+"\n")
        paths.append(str(yaml))
    return dict(info, client_yamls=paths[1:], full_yaml=paths[0])


def evaluate(run, output):
    record = selection_record(run)
    args = record["arguments"]
    split = Path(record["evaluation_manifest"])
    attempt = bind_fresh_attempt(run,record)
    check(not output.exists(), "Use a new evaluation output directory")
    for immutable in (run, PACKAGE, split.parents[2], Path(args["data_root"]).resolve()):
        check(immutable != output and immutable not in output.parents and output not in immutable.parents,
              "Evaluation output overlaps its inputs")
    check(restore_one.sha(args["model_weights"]) == BASE_SHA, "Pretrained source identity differs")
    output.mkdir(parents=True)
    import torch
    import ultralytics
    check(torch.__version__ == restore_one.EXPECTED_TORCH and torch.version.cuda == restore_one.EXPECTED_CUDA
          and ultralytics.__version__ == restore_one.EXPECTED_ULTRALYTICS,
          "Runtime differs from accepted GPU evaluation")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose one evaluation GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(args["seed"])
    sys.path.insert(0, str(CORE))
    sys.path.insert(0, str(PACKAGE / "scripts"))
    import prepare_aod4
    loader = prepare_aod4.checked_loader()
    split_bindings = prepare_aod4.verify_relocated(split.parents[2])
    check(split_bindings["group_random_reference_s42"]["local_sha256"] == record["evaluation_manifest_sha256"],
          "Regenerated training split differs from the accepted portable data manifest")
    import trainers.fl_server as core
    check(Path(core.__file__).resolve() == CORE/"trainers/fl_server.py" and
          Path(loader.__file__).resolve() == PACKAGE/"video_loader/loader.py","Unexpected package imports")
    info = loader.prepare_data(SimpleNamespace(**args))
    check(info["split_metadata"]["condition"] == "group_random_reference", "Wrong representative training partition")
    info = bind_views(info, output / "test_views")
    payload = restore_one.load_selected_payload(record,torch)
    models, runtime_args, restored = evaluate_one.capture_cpu_restoration(payload,record,info,core,torch)
    evaluate_one.prepare_runtime(models,runtime_args,output/"runtime")
    with finite_warmup.finite_warmup_inputs(models,torch) as warmups:
        with evaluate_one.finite_prediction_hooks(models,torch,4,warmup_registry=warmups) as checks:
            values,before,after = evaluate_one.evaluate_with_state_guard(models,runtime_args,info,core,"test",torch,
                                                                         synchronize=torch.cuda.synchronize)
    counts = evaluate_one.validate_forward_counts(checks,runtime_args,info,"test")
    check(restore_one.sha(record["selected_checkpoint"]) == record["selected_checkpoint_sha256"], "Checkpoint changed")
    communication = evaluate_one.validation_communication(record)
    receipt = {"status":"pass","evaluation":"fresh_representative_selected_test","seed":args["seed"],
               "partition_seed":args["partition_seed"],"selected_round":record["selected_round"],
               "fresh_training_attempt":attempt,
               "trained_validation_result_sha256":record["completion_gate"]["result_sha256"],
               "selected_checkpoint_sha256":record["selected_checkpoint_sha256"],"base_weight_sha256":BASE_SHA,
               "rebuilt_manifest_sha256":record["evaluation_manifest_sha256"],"test_catalog_sha256":TEST_CATALOG_SHA,
               "portable_split_binding":split_bindings["group_random_reference_s42"],"test_fold_images":[679,669,675],"common_test_images":2023,"restoration":restored,
               "model_state_sha256":[x["state_sha256"] for x in before],"model_state_after_sha256":[x["state_sha256"] for x in after],
               "forward_counts":counts,"native_zero_warmups":len(warmups.report["calls"]),
               "communication":communication,"upstream_evaluator_sha256":finite_warmup.UPSTREAM_SOURCE_SHA256,
               "torch":str(torch.__version__),"ultralytics":ultralytics.__version__,**values}
    result = output / "representative_final_test.json"
    restore_one.save_new(result, receipt)
    print("Test result",result)
    print("Receipt SHA256",restore_one.sha(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    opts = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    evaluate(opts.run_dir.resolve(),opts.output.resolve())


if __name__ == "__main__":
    main()
