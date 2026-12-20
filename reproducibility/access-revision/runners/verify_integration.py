"""Verify the integrated runner tree and optionally exercise it against the authors' study inputs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent.parent
RUNNERS = ROOT / "runners"
PYTHON = sys.executable
BASE_SHA = "6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def files(root):
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def verify_tree():
    actual = {k: v for k, v in files(ROOT).items()
              if not ("__pycache__" in Path(k).parts and v.suffix == ".pyc")}
    ledger = actual.pop("SHA256SUMS").read_text().splitlines()
    pairs = [line.split("  ", 1) for line in ledger]
    expected = {name: value for value, name in pairs}
    require(len(expected) == len(pairs) and expected.keys() == actual.keys(), "Package membership differs")
    for name, p in actual.items():
        require(not p.is_symlink() and digest(p) == expected[name], "Package file differs: " + name)
    return {"verified_files": len(expected), "ledger_sha256": digest(ROOT / "SHA256SUMS")}


def joins():
    with (ROOT / "artifacts/results.csv").open() as stream:
        results = list(csv.DictReader(stream))
    with (ROOT / "artifacts/checkpoints.csv").open() as stream:
        weights = list(csv.DictReader(stream))
    cat = read(RUNNERS / "legacy/catalog.json")["runs"]
    families = {"historical": "historical96", "source-filtered": "source_filtered12", "fedprox-selected": "fedprox12"}
    tasks = [(families[r["family"]], r["id"].split("/", 1)[1]) for r in cat if r["family"] in families]
    pilots = [r["id"] for r in cat if r["family"] == "fedprox-pilot"]
    grouped = read(ROOT / "representative/provenance/new84_recipes.json")
    tasks.extend(("video84", r["exp_name"]) for r in grouped)
    video = read(RUNNERS / "visdrone/protocol.json")["runs"]
    tasks.extend(("visdrone_official24", r["run_id"]) for r in video)
    tasks.append(("representative_replay", read(ROOT / "representative/representative/recipe.json")["id"]))
    require(len(set(tasks)) == len(tasks) == len(results) == 229 and
            set(tasks) == {(r["cohort"], r["run"]) for r in results}, "Evaluation catalog is not exactly covered")
    by_key = {(r["checkpoint_cohort"], r["checkpoint_run"]): r for r in weights}
    require(len(by_key) == len(weights) == 217 and len(set(pilots)) == len(pilots) == 12, "Checkpoint/pilot count differs")
    for result in results:
        c = by_key[result["checkpoint_cohort"], result["checkpoint_run"]]
        require((c["original_sha256"], c["selected_at"]) == (result["original_checkpoint_sha256"], result["selected_at"]),
                "Result's selected checkpoint disagrees: " + result["run"])
    return {"covered_results": len(results), "indexed_checkpoints": len(weights),
            "by_result_cohort": dict(Counter(k for k, _ in tasks)), "additional_validation_only_pilots": len(pilots)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "server"))
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the candidate")
    for flag in ("aod4-raw", "visdrone-raw", "visdrone-protocol", "weights", "aod4-results", "fair-results",
                 "visdrone-results", "fedprox-results", "fedprox-receipt"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--asset-dir", type=Path, help="Directory of candidate checkpoint TARs for distribution replay")
    parser.add_argument("--grouped-data-check", type=Path, help="Accepted grouped dataset parent for weight-only replay")
    args = parser.parse_args()
    out = args.output.resolve()
    require(out != ROOT and ROOT not in out.parents and out not in ROOT.parents, "Output overlaps candidate")
    inputs = []
    if args.action == "server":
        for key in ("aod4_raw", "visdrone_raw", "visdrone_protocol", "weights", "aod4_results", "fair_results",
                    "visdrone_results", "fedprox_results", "fedprox_receipt"):
            v = getattr(args, key)
            require(v is not None, "Supply --" + key.replace("_", "-"))
            v = v.resolve()
            setattr(args, key, v)
            require(out != v and out not in v.parents and v not in out.parents, "Output overlaps " + key)
            inputs.append((key, v))
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "running", "mode": args.action, "full_training_runs_launched": 0,
               "test_scoring_performed": False, "checks": {}}
    current = "package"
    def step(name, command, gpu=False):
        nonlocal current
        current = name
        print("[RUN]", name, flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", YOLO_CONFIG_DIR=str(out / "config"),
                   MPLCONFIGDIR=str(out / "matplotlib"), YOLO_AUTOINSTALL="False",
                   PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        log = out / (name + ".log")
        with log.open("w") as stream:
            code = subprocess.run([str(v) for v in command], cwd=ROOT, env=env,
                                  stdout=stream, stderr=subprocess.STDOUT).returncode
        receipt["checks"][name] = {"exit": code, "log_sha256": digest(log)}
        if code:
            print(log.read_text(errors="replace")[-4500:], flush=True)
            raise RuntimeError("%s exit=%d (see %s)" % (name, code, log.name))
        print("[PASS]", name, flush=True)
    try:
        receipt["package"] = verify_tree()
        current = "catalog_join"
        receipt["coverage"] = joins()
        for n, p, tail in [
            ("split_identity", ROOT / "splits/check_splits.py", []),
            ("table_generation", ROOT / "tables/rebuild.py", ["--output", out / "tables"]),
            ("legacy_recipes", RUNNERS / "legacy/run.py", ["check", "--candidate", ROOT]),
            ("grouped_recipes", RUNNERS / "grouped/run.py", ["check"]),
            ("grouped_selection", RUNNERS / "evaluate_grouped.py", ["check"]),
            ("visdrone_plan", RUNNERS / "visdrone/run.py", ["plan", "s42_alpha0.1_fedsa_lora"]),
        ]:
            step(n, [PYTHON, p, *tail])
        for family, directory, count in (("legacy", RUNNERS / "legacy", 132),
                                         ("grouped", RUNNERS / "grouped", 84),
                                         ("visdrone", RUNNERS / "visdrone", 24)):
            name = family + "_list"
            step(name, [PYTHON, directory / "run.py", "list"])
            lines = (out / (name + ".log")).read_text().splitlines()
            require(len(lines) == len(set(lines)) == count, name + " has missing/duplicate cells")
        for name, directory, pattern in (("legacy_tests", RUNNERS / "legacy", "test_runner.py"),
                                         ("grouped_eval_tests", RUNNERS, "test_grouped_evaluation.py")):
            step(name, [PYTHON, "-m", "unittest", "discover", "-s", directory, "-p", pattern, "-q"])
        current = "table_bytes"
        rebuilt, accepted = files(out / "tables"), files(ROOT / "tables/generated")
        require(rebuilt.keys() == accepted.keys() and all(digest(p) == digest(accepted[k]) for k, p in rebuilt.items()),
                "Regenerated table differs")
        receipt["tables_byte_identical"] = len(rebuilt)
        if args.action == "server":
            current = "input_availability"
            for key, v in inputs:
                require(v.is_file() if key in ("weights", "fedprox_receipt") else v.is_dir(), "Missing input: " + str(v))
            require(digest(args.weights) == BASE_SHA, "RT-DETR base weight digest differs")
            step("aod4_annotations", [PYTHON, ROOT / "representative/scripts/prepare_aod4.py",
                                      "check", "--raw-root", args.aod4_raw])
            step("visdrone_views", [PYTHON, RUNNERS / "visdrone/run.py", "check", "--raw-root", args.visdrone_raw,
                                    "--protocol-root", args.visdrone_protocol])
            step("fedprox_validation_selection", [PYTHON, RUNNERS / "legacy/core/scripts/select_fedprox_mu.py",
                 "--results-root", args.fedprox_results, "--verify-receipt", args.fedprox_receipt])
            with tempfile.TemporaryDirectory(dir=out, prefix="visdrone-result-gate-") as work:
                # The original check-only branch reads results without acquiring training locks or writing results.
                (Path(work) / "results").symlink_to(args.visdrone_results, target_is_directory=True)
                cells = read(RUNNERS / "visdrone/protocol.json")["runs"]
                for cell in cells:
                    step("visdrone_result_" + cell["run_id"], [PYTHON, RUNNERS / "visdrone/run.py", "check-trained",
                         cell["run_id"], "--raw-root", args.visdrone_raw, "--protocol-root", args.visdrone_protocol,
                         "--model-weights", args.weights, "--work", work])
                receipt["accepted_existing_visdrone_results"] = len(cells)
            step("visdrone_tests", [PYTHON, "-m", "unittest", "discover", "-s", RUNNERS / "visdrone", "-q"])
            step("grouped_gate_tests", [PYTHON, "-m", "unittest", "discover", "-s", RUNNERS / "grouped/gates/tests", "-q"])
            step("fair_cpu_refinement", [PYTHON, "-m", "unittest", "discover", "-s", RUNNERS / "grouped/fair/tests", "-q"])
            with tempfile.TemporaryDirectory(prefix="historical-view-", dir=out) as scratch:
                step("historical_labeled_batch", [PYTHON, RUNNERS / "legacy/run.py", "smoke",
                     "historical/seed_42/fl_lora_r8_a0.4", "--candidate", ROOT, "--data-root", args.aod4_raw,
                     "--weights", args.weights, "--work", scratch, "--device", "cuda:0"], gpu=True)
            grouped = read(ROOT / "representative/provenance/new84_recipes.json")
            by_spec = {r["model_spec_id"]: r for r in grouped if r["partition_seed"] == 42 and
                       r["training_seed"] == 1042 and r["condition"] == "group_random_reference"}
            require(len(by_spec) == 7, "Expected seven unique model and aggregation settings")
            prefixes = {"primary": "aod4_video_crossed_primary_v1", "decoder": "aod4_video_matched_decoder_r35_v1",
                        "backbone": "aod4_video_matched_backbone_r10_v1"}
            receipt["gpu_validation_smokes"] = []
            for key, r in sorted(by_spec.items()):
                path = (args.fair_results if r["study"] == "fair" else args.aod4_results / prefixes[r["study"]]) / r["exp_name"]
                output = out / ("smoke_" + key)
                step("restore_forward_" + key, [PYTHON, RUNNERS / "evaluate_grouped.py", "smoke",
                     "--run", r["exp_name"], "--published-run-dir", path, "--output", output], gpu=True)
                result = read(output / "evaluation.json")
                require(result["status"] == "pass" and result["per_client_forwards"] == [1, 1, 1]
                        and result["checkpoint_sha256"] == r["checkpoint_sha256"] and not result["test_metrics_computed"],
                        "Incomplete or incorrect smoke receipt: " + key)
                receipt["gpu_validation_smokes"].append({k:result[k] for k in
                    ("run", "selected_round", "checkpoint_sha256", "per_client_forwards")})
            if args.asset_dir:
                current = "candidate_weight_member"
                require(args.grouped_data_check and args.grouped_data_check.is_dir(), "Missing accepted grouped view")
                row = next(r for r in by_spec.values() if r["study"] == "backbone")
                with (ROOT / "artifacts/checkpoints.csv").open() as stream:
                    asset = next(r for r in csv.DictReader(stream) if r["checkpoint_cohort"] == "AOD4_video_new84"
                                 and r["checkpoint_run"] == row["exp_name"])
                with (ROOT / "artifacts/candidate_assets.csv").open() as stream:
                    archive = next(r for r in csv.DictReader(stream) if r["candidate_asset"] == asset["candidate_asset"])
                path = args.asset_dir / archive["candidate_asset"]
                require(path.stat().st_size == int(archive["candidate_bytes"]) and
                        digest(path) == archive["candidate_sha256"], "Candidate TAR differs")
                with tempfile.TemporaryDirectory(dir=out) as temporary:
                    weight = Path(temporary) / "catalogued-selected.pt"
                    with tarfile.open(path, "r:") as tar:
                        found = [m for m in tar if m.name == asset["candidate_member"]]
                        require(len(found) == 1 and found[0].isfile() and found[0].size == int(asset["candidate_bytes"]),
                                "Expected one regular candidate member")
                        with tar.extractfile(found[0]) as src, weight.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                    require(digest(weight) == asset["candidate_sha256"], "Distributed bytes differ")
                    output = out / "weight_only_smoke"
                    step("distributed_backbone", [PYTHON, RUNNERS / "evaluate_grouped.py", "smoke", "--run",
                         row["exp_name"], "--checkpoint", weight, "--data-check", args.grouped_data_check,
                         "--weights", args.weights, "--output", output], gpu=True)
                r = read(output / "evaluation.json")
                original = read(out / ("smoke_" + row["model_spec_id"]) / "evaluation.json")
                require(r["per_client_forwards"] == [1, 1, 1] and r["selected_round"] == original["selected_round"]
                        and r["restoration"] == original["restoration"] and r["validation_image_sha256"] ==
                        original["validation_image_sha256"], "Distributed restore or image binding differs")
                receipt["distributed_backbone"] = {"run": row["exp_name"], "tar_sha256": archive["candidate_sha256"],
                    "member_sha256": asset["candidate_sha256"], "per_client_forwards": r["per_client_forwards"]}
        current = "final_package_integrity"
        require(verify_tree() == receipt["package"], "Package changed during verification")
        receipt["status"] = "pass"
    except Exception as error:
        receipt.update(status="fail", failed_check=current, error=str(error))
        traceback.print_exc()
    finally:
        target = out / "runner_verification.json"
        target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        target.with_suffix(".json.sha256").write_text(digest(target) + "  " + target.name + "\n")
        print("[%s] %s" % (receipt["status"].upper(), target), flush=True)
    return int(receipt["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
