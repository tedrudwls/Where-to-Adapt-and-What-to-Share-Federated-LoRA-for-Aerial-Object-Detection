#!/usr/bin/env python3
"""Run a frozen VisDrone experiment from the access-revision release."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError("SHA-256 differs for " + str(path))


def manifest_check(protocol, root):
    pinned(root / "dataset_manifest.json", protocol["dataset_manifest_sha256"])
    paths = {r["split_relative_path"]: r["split_sha256"] for r in protocol["runs"]}
    if len(paths) != 6:
        raise ValueError("Expected six frozen splits")
    for name, expected in paths.items():
        pinned(root / name, expected)


@contextmanager
def runtime(out):
    # The archived project imports scripts.prepare_visdrone_fl_data at runtime.
    # Make the complete import tree in private working space.
    with tempfile.TemporaryDirectory(prefix="visdrone-core-") as scratch:
        core = Path(scratch) / "core"
        shutil.copytree(REVISION / "representative/core", core)
        shutil.copytree(HERE / "scripts", core / "scripts", dirs_exist_ok=True)
        (core / "scripts/__init__.py").touch()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(core),
                   YOLO_CONFIG_DIR=str(out / "ultralytics"), MPLCONFIGDIR=str(out / "matplotlib"),
                   TORCH_HOME=str(out / "torch"))
        yield core, env


def private_protocol(source, run, destination):
    """Relocate the selected YOLO tree so training caches stay in scratch."""
    split = Path(run["split_relative_path"])
    tag = split.stem[len("split_"):]
    for relative in (Path("dataset_manifest.json"), split):
        for suffix in ("", ".sha256"):
            rel = Path(str(relative) + suffix)
            (destination / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, destination / rel)
    view = source / "yolo" / tag
    target = destination / "yolo" / tag
    if not view.is_dir() or view.is_symlink():
        raise ValueError("Missing or linked source view: " + str(view))
    for root, dirs, files in os.walk(view):
        root = Path(root)
        out = target / root.relative_to(view)
        out.mkdir(parents=True, exist_ok=True)
        if any((root / name).is_symlink() for name in dirs):
            raise ValueError("Unexpected linked directory in source view")
        for name in files:
            if name.endswith(".cache"):
                continue
            src = root / name
            if src.is_symlink():
                original = os.path.abspath(os.path.join(root, os.readlink(src)))
                (out / name).symlink_to(os.path.relpath(original, out))
            else:
                shutil.copyfile(src, out / name)
    return destination


def launch(run, args, core, env, check_only=False):
    results_root = args.work / "results"
    protocol = args.protocol_root
    if not check_only:
        protocol = private_protocol(protocol, run, core.parent / "views")
    env = dict(env, PROJECT_DIR=str(core), PYTHON_BIN=sys.executable,
               MODEL_WEIGHTS=str(args.model_weights), VISDRONE_ROOT=str(args.raw_root.parent),
               DATA_ROOT=str(args.raw_root), PROTOCOL_ROOT=str(protocol),
               RESULTS_ROOT=str(results_root), LOG_ROOT=str(args.work / "logs"),
               DEVICE=args.device, CHECK_ONLY="1" if check_only else "0")
    subprocess.run(["bash", str(core / "scripts/run_visdrone_cell.sh"),
                    run["condition"], run["method"], str(run["seed"])], cwd=core, env=env, check=True)


def check_views(protocol, args, core, env):
    script = """
import json, sys
from types import SimpleNamespace
from data.visdrone import prepare_visdrone_data
for spec in json.loads(sys.argv[1]):
    data = prepare_visdrone_data(SimpleNamespace(**spec))
    print(spec['partition'], spec['partition_seed'], data['split_manifest_sha256'],
          'train_images_per_client=', data['client_sizes'], flush=True)
"""
    specs = {}
    for row in protocol["runs"]:
        split = row["split_relative_path"]
        specs[split] = dict(dataset="visdrone2019-det", num_clients=3, partition=row["experiment"]["partition"],
                            partition_seed=row["seed"], dirichlet_alpha=0.1, num_classes=10,
                            data_root=str(args.raw_root), split_file=str(args.protocol_root / split),
                            min_bbox_area=0, min_bbox_side=0)
    subprocess.run([sys.executable, "-c", script, json.dumps(list(specs.values()))],
                   cwd=core, env=env, check=True)


def as_path(text):
    return Path(text).expanduser().resolve()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    sub.add_parser("plan").add_argument("run_id")
    prepare = sub.add_parser("prepare")
    check = sub.add_parser("check")
    train = sub.add_parser("train")
    existing = sub.add_parser("check-trained")
    evaluate = sub.add_parser("evaluate")
    for p in (prepare, check, train, existing, evaluate):
        p.add_argument("--raw-root", type=as_path, required=True)
        p.add_argument("--protocol-root", type=as_path, required=True)
    for p in (train, existing, evaluate):
        p.add_argument("run_id")
        p.add_argument("--model-weights", type=as_path, required=True)
        p.add_argument("--device", default="cuda:0")
    for p in (train, existing):
        p.add_argument("--work", type=as_path, required=True)
    src = evaluate.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=as_path, help="archived original or packaged checkpoint")
    src.add_argument("--trained-work", type=as_path, help="working directory of a new successful train run")
    evaluate.add_argument("--oracle-report", required=True, type=as_path)
    evaluate.add_argument("--output", required=True, type=as_path, help="fresh result directory")
    oracle = sub.add_parser("oracle")
    oracle.add_argument("--toolkit", required=True, type=as_path)
    oracle.add_argument("--output", required=True, type=as_path)
    oracle.add_argument("--runtime", type=as_path)
    return cli


def main():
    args = parser().parse_args()
    proto = read(HERE / "protocol.json")
    runs = {r["run_id"]: r for r in proto["runs"]}
    if args.action == "list":
        print("\n".join(runs))
        return
    run = None
    if hasattr(args, "run_id"):
        if args.run_id not in runs:
            raise ValueError("Unknown VisDrone run " + args.run_id)
        run = runs[args.run_id]
    if args.action == "plan":
        print(json.dumps(run, indent=2))
        return
    if args.action == "oracle":
        command = [sys.executable, str(HERE / "validate_official_oracle.py"), "--toolkit",
                   str(args.toolkit), "--output", str(args.output)]
        if args.runtime:
            command.extend(["--runtime", str(args.runtime)])
        subprocess.run(command, check=True)
        return
    manifest_check(proto, REVISION / "splits/visdrone")
    if args.action != "prepare":
        manifest_check(proto, args.protocol_root)
    if hasattr(args, "model_weights"):
        pinned(args.model_weights, run["pretrained_sha256"])
    with tempfile.TemporaryDirectory(prefix="visdrone-config-") as tmp, runtime(Path(tmp)) as (core, env):
        if args.action == "prepare":
            subprocess.run([sys.executable, str(core / "scripts/prepare_visdrone_fl_data.py"), "build",
                            "--raw-root", str(args.raw_root), "--output-root", str(args.protocol_root)],
                           env=env, cwd=core, check=True)
            manifest_check(proto, args.protocol_root)
        elif args.action == "check":
            check_views(proto, args, core, env)
        elif args.action in ("train", "check-trained"):
            launch(run, args, core, env, check_only=(args.action == "check-trained"))
        elif args.action == "evaluate":
            from replay_helpers import selected_round
            mode = "packaged_or_original_selected"
            if args.trained_work:
                args.work = args.trained_work
                launch(run, args, core, env, check_only=True)
                method = run["method"] + ("" if run["method"] == "full_ft" else "_r8")
                condition = "iid" if run["condition"] == "iid" else "a0.1"
                cell = args.work / "results" / ("seed_%d" % run["seed"]) / ("fl_%s_%s" % (method, condition))
                result = read(cell / "fl_results.json")
                best = selected_round(result)
                if best != result["selection"]["round"]:
                    raise ValueError("Checkpoint selection disagrees with validation history")
                run = dict(run, selected_round=best)
                args.checkpoint = cell / "weights/best_federated.pt"
                mode = "fresh_training_selected"
            else:
                with (REVISION / "artifacts/checkpoints.csv").open(newline="") as stream:
                    rows = [r for r in csv.DictReader(stream) if r["checkpoint_cohort"] == "visdrone24"
                            and r["checkpoint_run"] == run["run_id"]]
                if len(rows) != 1 or digest(args.checkpoint) not in {
                    rows[0][k] for k in ("candidate_sha256", "original_sha256", "public_sha256")
                }:
                    raise ValueError("Checkpoint identity differs from the run's catalog entry")
            os.environ.update(env)
            sys.path.insert(0, str(core))
            from score_selected import evaluate_run
            evaluate_run(args, proto, run, mode)


if __name__ == "__main__":
    main()
