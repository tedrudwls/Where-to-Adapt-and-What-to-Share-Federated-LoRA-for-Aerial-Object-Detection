"""List, validate, train or verify one of the 84 frozen grouped AOD-4 cells."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from arguments import training_argv


HERE = Path(__file__).resolve().parent
DEFAULT_RC = HERE.parents[1] / "representative"
LEDGER_SHA = "b4ce5e31e3e06e6e20f1acf68c5229d358487130e6884937219cb666cc126c4a"
COUNTS = {"primary": 48, "decoder": 12, "backbone": 12, "fair": 12}


def module_at(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(rc):
    rep = module_at("grouped_representative_tools", rc / "representative/run.py")
    prep = module_at("grouped_data_tools", rc / "scripts/prepare_aod4.py")
    config = module_at("grouped_training_config", rc / "core/configs/config.py")
    rep.ensure(rep.sha(rep.RECIPE) == rep.RECIPE_SHA256, "Representative recipe checksum differs")
    recipe = rep.read(rep.RECIPE)
    rep.core_pins(recipe)
    for name, binding in rep.read(HERE / "source_bindings.json").items():
        rep.ensure(rep.sha(HERE / name) == binding["packaged_sha256"], "Adapted source differs: " + name)
    source = rc / "provenance/new84_recipes.json"
    rep.ensure(rep.sha(source) == LEDGER_SHA, "Grouped training recipe ledger differs")
    rows = rep.read(source)
    rep.ensure(dict(Counter(row["study"] for row in rows)) == COUNTS and
               len(set(row["exp_name"] for row in rows)) == 84, "Incomplete grouped matrix")
    manifests = prep.binding()["accepted_manifests"]
    for row in rows:
        rep.ensure(row["training_split_manifest_sha256"] == manifests[cell(row)]["original_sha256"],
                   "Frozen partition mismatch for " + row["exp_name"])
        rep.ensure(row["base_sha256"] == recipe["base_sha256"], "Base weight binding differs")
    return rep, prep, config, rows, recipe


def cell(row):
    return "%s_s%d" % (row["condition"], row["partition_seed"])


def options(row, work, raw, weights, data_check):
    name = row["exp_name"]
    results, logs = work / "results", work / "logs"
    return dict(row["arguments_excluding_host_paths"], data_root=str(raw), model_weights=str(weights),
                split_file=str(data_check / "dataset/cells" / cell(row) / "manifest.json"),
                output_dir=str(results), log_dir=str(logs), exp_dir=str(results / name),
                log_file_dir=str(logs), log_file=str(logs / (name + ".log")))


def check_matrix(rep, config, rows, recipe):
    # get_args creates two runtime directories and checks that its weight path exists.
    # A temporary placeholder isolates parser verification from dataset/runtime validation.
    with TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        weight_placeholder = work / "placeholder-for-parser"
        weight_placeholder.touch()
        for row in rows:
            expected = options(row, work, work / "raw", weight_placeholder, work / "data_check")
            argv = training_argv(expected)
            parsed = vars(config.get_args(argv))
            rep.ensure(parsed == expected, "Effective CLI differs: " + row["exp_name"])
            if row["exp_name"] == recipe["id"]:
                paths = {"weights": str(weight_placeholder), "raw": expected["data_root"],
                         "split": expected["split_file"], "logs": expected["log_dir"],
                         "results": expected["output_dir"]}
                rep.ensure(argv == [flag.format_map(paths) for flag in recipe["flags"]],
                           "Independent representative command differs")
    return {"checked_real_argparser": len(rows), "studies": dict(COUNTS),
            "recipe_ledger_sha256": LEDGER_SHA, "training_performed": False}


def bindings(rep, prep, row, opts, data_check):
    ds = data_check / "dataset"
    prepared = prep.verify_relocated(ds)
    key = cell(row)
    rep.ensure(prepared[key]["accepted_original_sha256"] == row["training_split_manifest_sha256"],
               "Accepted scientific split differs")
    weights_sha = rep.sha(opts["model_weights"])
    rep.ensure(weights_sha == row["base_sha256"], "Base weights differ")
    data = rep.read(ds / "source_binding.json")
    rep.ensure(Path(data["raw_root"]).resolve() == Path(opts["data_root"]), "Bound raw root differs")
    receipt = rep.read(data_check / "acceptance_receipt.json")
    rep.ensure(receipt["status"] == "pass" and receipt["training_performed"] is False and
               (data_check / "READY").read_text().strip() == rep.sha(ds / "metadata_sha256.json") ==
               receipt["dataset_metadata_sha256"], "Incomplete portable data preparation")
    return {"experiment": row["exp_name"], "study": row["study"], "portable_manifest": prepared[key],
            "pretrained_sha256": weights_sha, "recipe_ledger_sha256": LEDGER_SHA}


def gate_row(row, opts, rep):
    routed = dict(row, manifest=opts["split_file"], manifest_sha256=rep.sha(opts["split_file"]))
    if row["study"] in ("backbone", "decoder"):
        routed["placement"] = row["model_spec_id"]
    if row["study"] == "fair":
        routed.update(aggregator="lora_fair_rtdetr_v1",
                      joint_primary_exp_name="%s__p%d__t%d__lora" % (
                          row["condition"], row["partition_seed"], row["training_seed"]))
    return routed


def verify(rep, row, opts, recipe):
    from gates import primary_gate, placement_gate, fair_gate

    output = Path(opts["exp_dir"])
    routed = gate_row(row, opts, rep)
    base = {"pretrained_weights_sha256": row["base_sha256"]}
    if row["study"] == "fair":
        accepted = fair_gate.validate_complete(output, opts, routed, base, HERE / "fair/protocol.json")
    elif row["study"] in ("backbone", "decoder"):
        accepted = placement_gate.validate_complete(output, opts, routed, base)
    else:
        accepted = primary_gate.validate_complete(output, opts, routed, base)
    manifest = rep.read(output / "run_manifest.json")
    return dict(accepted, study=row["study"], split_file=opts["split_file"],
                experiment_directory=str(output), selected_checkpoint_sha256=accepted["checkpoint_sha256"]["best_federated.pt"],
                observed_runtime={k: manifest[k] for k in recipe["accepted_env"]})


def main(args):
    rc = args.representative.resolve()
    rep, prep, config, rows, recipe = load(rc)
    if args.action == "list":
        print("\n".join(row["exp_name"] for row in rows))
        return
    if args.action == "check" and not args.run:
        result = check_matrix(rep, config, rows, recipe)
        if any((args.work, args.raw_root, args.data_check, args.weights)):
            rep.ensure(all((args.work, args.raw_root, args.weights)),
                       "Full input validation requires --work, --raw-root and --weights")
            work = args.work.resolve()
            check = args.data_check.resolve() if args.data_check else work / "data_check"
            opts = options(rows[0], work, args.raw_root.resolve(), args.weights.resolve(), check)
            pins = bindings(rep, prep, rows[0], opts, check)
            result["pretrained_sha256"] = pins["pretrained_sha256"]
            result["portable_manifests"] = prep.verify_relocated(check / "dataset")
        print(json.dumps(result, indent=2))
        return
    available = {row["exp_name"]: row for row in rows}
    rep.ensure(args.run in available, "Select an exact experiment name from 'list'")
    rep.ensure(all((args.work, args.raw_root, args.weights)), "Supply --work, --raw-root and --weights")
    work, raw, weights = args.work.resolve(), args.raw_root.resolve(), args.weights.resolve()
    check = args.data_check.resolve() if args.data_check else work / "data_check"
    for source in (raw, rc, HERE):
        rep.ensure(work != source and work not in source.parents and source not in work.parents,
                   "Choose workspace outside the raw and package directories")
    for writable in (work / "results", work / "logs", work / "attempts", work / "fair-data"):
        rep.ensure(writable != check and writable not in check.parents and check not in writable.parents,
                   "Choose work outputs distinct from the prepared data")
    row = available[args.run]
    opts = options(row, work, raw, weights, check)
    flags = training_argv(opts)
    if row["study"] == "fair":
        cmd = [sys.executable, "-u", str(HERE / "fair_worker.py"), "--representative", str(rc),
               "--data-check", str(check), "--work", str(work), "--run", args.run, "--"] + flags
    else:
        cmd = [sys.executable, "-u", str(rc / "scripts/run_video_portable.py"),
               "--project", str(rc / "core"), "--launch-training", "--"] + flags
    if args.action == "plan":
        print(json.dumps({"study": row["study"], "run": args.run, "argv": cmd,
                          "arguments": opts, "training_performed": False}, indent=2))
        return
    pins = bindings(rep, prep, row, opts, check)
    if args.action == "check":
        print(json.dumps(pins, indent=2))
        return
    if args.action == "verify":
        print(json.dumps(verify(rep, row, opts, recipe), indent=2))
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    rep.ensure(gpu and gpu != "-1" and "," not in gpu, "Select one physical GPU or UUID in CUDA_VISIBLE_DEVICES")
    rep.ensure(not Path(opts["exp_dir"]).exists() and not Path(opts["log_file"]).exists(),
               "This run already has outputs; choose a fresh workspace to reproduce it")
    attempt = work / "attempts" / args.run
    attempt.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=str(row["training_seed"]),
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               YOLO_CONFIG_DIR=str(attempt / "ultralytics"), MPLCONFIGDIR=str(attempt / "matplotlib"),
               YOLO_AUTOINSTALL="False")
    env.pop("PYTHONPATH", None)
    rep.write(attempt / "request.json", {"argv": cmd, "inputs": pins, "started_utc": rep.utc(), "gpu_mask": gpu})
    code = subprocess.run(cmd, cwd=work, env=env).returncode
    rep.write(attempt / "process_exit.json", {"exit": code, "finished_utc": rep.utc()})
    if code:
        raise SystemExit(code)
    result = verify(rep, row, opts, recipe)
    rep.write(attempt / "training_receipt.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "plan", "check", "train", "verify"])
    parser.add_argument("--run", help="Exact experiment ID from list")
    parser.add_argument("--representative", type=Path, default=DEFAULT_RC)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--data-check", type=Path, help="Output directory from prepare_aod4.py build")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--weights", type=Path)
    main(parser.parse_args())
