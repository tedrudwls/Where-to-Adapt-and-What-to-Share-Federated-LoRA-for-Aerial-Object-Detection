"""Fresh-process execution for the 12 RT-DETR LoRA-FAIR cells."""
import argparse
import fcntl
from functools import partial
from pathlib import Path
import sys

from run import HERE, cell, gate_row, load, options
from arguments import training_argv


def main(args, flags):
    rc, work, check = (path.resolve() for path in (args.representative, args.work, args.data_check))
    rep, prep, config, rows, _ = load(rc)
    by_name = {r["exp_name"]: r for r in rows if r["study"] == "fair"}
    rep.ensure(args.run in by_name, "Expected one of the 12 frozen FAIR rows")
    row = by_name[args.run]
    parsed = vars(config.get_args(flags))
    expected = options(row, work, Path(parsed["data_root"]), Path(parsed["model_weights"]), check)
    rep.ensure(parsed == expected and flags == training_argv(expected), "FAIR argument routing differs")
    output = Path(parsed["exp_dir"])
    rep.ensure(not any(output.iterdir()), "FAIR output must be fresh")
    core = rc / "core"
    sys.path[:0] = [str(core), str(HERE / "fair")]
    from dataset_overlay import create, prepare_data, verify
    from run_fair_cell import ALGORITHM, SETTINGS, FairTrainingHooks, _check_imports, save
    import torch
    import cv2

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    rep.ensure(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one visible CUDA GPU")
    prep.checked_loader()
    prep.verify_relocated(check / "dataset")
    source = rep.read(check / "dataset/source_binding.json")
    # Apply the RC1 relocation contract and check materialized assets before copying.
    import loader
    inputs = loader.load_inputs(source["frozen_directory"], source["raw_root"], source["historical_manifest"])
    loader.verify_materialized(inputs, check / "dataset")

    private = work / "fair-data"
    private.mkdir(exist_ok=True)
    with (private / ".data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = private / "evidence/private_data_views.json"
        if index.exists():
            rep.ensure(rep.read(index)["accepted_dataset_root"] == str(check / "dataset"),
                       "FAIR work is bound to another prepared dataset")
            verify(index)
        else:
            portable_rows = [{"manifest": str(check / "dataset/cells" / key / "manifest.json")}
                             for key in sorted({cell(r) for r in by_name.values()})]
            index = create(private, {"accepted_dataset_directory": str(check / "dataset")},
                           portable_rows, rc / "video_loader")

        import main as detector
        import trainers.fl_server as server
        _check_imports(core)
        detector.prepare_aod4_data = partial(prepare_data, index_path=index, accepted_loader=rc / "video_loader")
        contract = {"row": gate_row(row, parsed, rep), "arguments": parsed,
                    "fair_protocol": rep.read(HERE / "fair/protocol.json"), "aggregation_algorithm": ALGORITHM, "settings": SETTINGS,
                    "refinement_seed_policy": "training_seed_plus_round_number", "data_view_index": str(index),
                    "data_view_index_sha256": rep.sha(index), "test_evaluation_performed": False}
        document = output / "fair_runtime_contract.json"
        save(document, contract)
        runtime = {"algorithm": ALGORITHM, "settings": dict(SETTINGS), "contract_sha256": rep.sha(document)}
        # Record the scientific CLI in the core's runtime manifest, independently of this wrapper.
        sys.argv = [str(core / "main.py")] + flags
        with FairTrainingHooks(server, detector, core, output, runtime, row["training_seed"]) as hook:
            result = detector.main(flags)
            rep.ensure((len(hook.records), result["rounds_executed"], result["test_evaluation_performed"])
                       == (20, 20, False), "Incomplete FAIR validation-only training")
            save(output / "fair_rounds.json", hook._rounds("complete"))
        _check_imports(core)
        verify(index)
    files = ("fl_validation_results.json", "run_manifest.json", "fair_runtime_contract.json",
             "fair_rounds.json", "weights/best_federated.pt", "weights/last_federated.pt")
    save(output / "fair_completion_receipt.json",
         {"status": "complete", "algorithm": ALGORITHM, "settings": dict(SETTINGS),
          "rounds_executed": 20, "training_runs": 1, "test_evaluation_performed": False,
          "sha256_by_file": {name: rep.sha(output / name) for name in files}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representative", type=Path, required=True)
    parser.add_argument("--data-check", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run", required=True)
    wrapper, forwarded = parser.parse_known_args()
    if not forwarded or forwarded[0] != "--":
        parser.error("Expected one forwarded training command following --")
    main(wrapper, forwarded[1:])
