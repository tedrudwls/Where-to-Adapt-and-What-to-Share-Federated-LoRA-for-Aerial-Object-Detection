"""Explicit opt-in training adapter for a later, separately frozen run matrix.

Current server validation never invokes this training entry point.
"""
import argparse
from pathlib import Path
import sys
from loader import load_inputs, prepare_data, read, require, verify_materialized


def guard(manifest):
    manifest = Path(manifest).resolve()
    root = Path(read(manifest)["dataset_root"]).resolve()
    require((root.parent / "READY").is_file(), "Run CPU server acceptance first")
    binding = read(root / "source_binding.json")
    inputs = load_inputs(binding["frozen_directory"], binding["raw_root"], binding["historical_manifest"])
    verify_materialized(inputs, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--launch-training", action="store_true")
    bootstrap, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    require(bootstrap.launch_training, "No training started. Freeze the run matrix and explicitly opt in later.")
    for name in ("--seed", "--partition_seed", "--split_file", "--output_dir", "--log_dir", "--exp_name"):
        require(forwarded.count(name) == 1, "Provide exactly one explicit " + name)
    manifest = forwarded[forwarded.index("--split_file") + 1]
    guard(manifest)
    sys.path.insert(0, str(bootstrap.project.resolve()))
    import main as existing_main
    existing_main.prepare_aod4_data = prepare_data
    existing_main.main(forwarded)


if __name__ == "__main__":
    main()
