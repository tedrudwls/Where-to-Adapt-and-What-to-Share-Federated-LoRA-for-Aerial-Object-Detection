"""CPU JSON/hash acceptance for one separately implemented LoRA-FAIR run.

The unchanged primary gate checks budget, metrics, earliest validation argmax,
and checkpoint hashes. This layer requires explicit FAIR runtime evidence.
It does not independently deserialize tensor checkpoints or prove AP quality.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import re

from .primary_gate import validate_complete as validate_primary
from .primary_gate import read, sha, require, finite, close


ALGORITHM = "lora_fair_rtdetr_v1"
AGGREGATION_METHOD = "lora_fair_rtdetr_sample_weighted"
SETTINGS = {"iterations": 1000, "learning_rate": .01, "lambda_reg": 1., "epsilon": 1e-8}
COMPLETION_FILES = (
    "fl_validation_results.json", "run_manifest.json", "fair_runtime_contract.json",
    "fair_rounds.json", "weights/best_federated.pt", "weights/last_federated.pt",
)
PROTOCOL_FIELDS = {
    "schema_version": 1, "protocol_id": "aod4_video_fair_ab_r8_v1",
    "aggregator": ALGORITHM, "refinement_settings": SETTINGS,
    "refinement_seed_policy": "training_seed_plus_round_number",
    "client_weights": "local_train_image_count", "training_launch_enabled": True,
    "planned_runs": 12, "validation_only": True,
}


def hash_string(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid SHA256: " + label)
    return value


def finite_tree(value, label):
    """Check numeric diagnostic leaves without requiring monotonic error/loss."""
    if isinstance(value, dict):
        for key, child in value.items():
            finite_tree(child, label + "/" + str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            finite_tree(child, label + "/" + str(index))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        finite(value, label)


def protocol_object(value):
    return read(value) if isinstance(value, (str, Path)) else copy.deepcopy(value)


def validate_protocol(protocol):
    require(isinstance(protocol, dict), "Missing FAIR training protocol")
    for key, value in PROTOCOL_FIELDS.items():
        require(protocol.get(key, object()) == value, "FAIR training protocol differs: " + key)


def normalize_arguments(arguments):
    result = copy.deepcopy(arguments)
    if result.get("partition") != "dirichlet":
        result["dirichlet_alpha"] = None
    return result


def validate_rounds(rounds, manifest, training_seed):
    require(rounds.get("schema_version") == 1 and rounds.get("status") == "complete",
            "FAIR round journal is incomplete")
    require(rounds.get("algorithm") == ALGORITHM and rounds.get("aggregation_method") == AGGREGATION_METHOD,
            "Wrong FAIR round aggregation algorithm")
    require(rounds.get("settings") == SETTINGS and rounds.get("refinement_seed_base") == training_seed,
            "FAIR settings or seed base differs")
    records = rounds.get("round_records")
    require(isinstance(records, list) and len(records) == 20
            and [r.get("round") for r in records] == list(range(1, 21)), "FAIR round coverage is not20")
    counts = manifest["client_sizes"]
    require(len(counts) == 3 and all(type(n) is int and n > 0 for n in counts), "Invalid client sample counts")
    expected_weights = [n / sum(counts) for n in counts]
    cost = 0.
    for number, record in enumerate(records, 1):
        label = "FAIR round%d" % number
        require(record.get("status") == "pass" and record.get("aggregation_method") == AGGREGATION_METHOD,
                label + " did not pass")
        require(record.get("refinement_device") == "cpu" and record.get("one_client_one_way_bytes") == 1773168,
                label + " device or payload differs")
        for field in ("original_non_B_FedAvg_exact", "client_uploads_unchanged", "CPU_Python_NumPy_RNG_preserved"):
            require(record.get(field) is True, label + " invariant missing/false: " + field)
        weights = record.get("normalized_client_weights")
        require(isinstance(weights, list) and len(weights) == 3, label + " client weights missing")
        for actual, expected in zip(weights, expected_weights):
            close(actual, expected, label + " sample weighting")
        elapsed = finite(record.get("refinement_elapsed_seconds"), label + " wall time")
        cpu = finite(record.get("process_CPU_seconds"), label + " process CPU time")
        rss = finite(record.get("process_peak_RSS_bytes"), label + " process peak RSS")
        require(elapsed >= 0 and cpu >= 0 and rss > 0, label + " cost invalid")
        cost += elapsed
        for key in ("corrected_state_sha256", "input_state_sha256"):
            hash_string(record.get(key), label + "/" + key)
        diagnostic = record.get("diagnostics", {})
        require(diagnostic.get("method") == "sample_weighted_lora_fair_rtdetr_adaptation_v1"
                and diagnostic.get("device") == "cpu" and diagnostic.get("settings") == SETTINGS
                and diagnostic.get("seed") == training_seed + number,
                label + " diagnostic method/settings/seed differs")
        require(diagnostic.get("adapter_count") == 54 and diagnostic.get("factor_block_count") == 66
                and diagnostic.get("global_rng_modified") is False and diagnostic.get("fallback_performed") is False,
                label + " diagnostic coverage/RNG/fallback differs")
        require(diagnostic.get("normalized_weights") == weights, label + " diagnostic weighting differs")
        factors = diagnostic.get("factor_diagnostics")
        require(isinstance(factors, list) and len(factors) == 66, label + " factor block history incomplete")
        kinds = {kind: sum(f.get("kind") == kind for f in factors) for kind in ("linear", "conv2d", "mha_qkv")}
        require(kinds == {"linear": 6, "conv2d": 42, "mha_qkv": 18}, label + " factor geometry coverage differs")
        require(len({(f.get("a_key"), f.get("b_key")) for f in factors}) == 54,
                label + " adapter key coverage differs")
        require(len({(f.get("a_key"), f.get("b_key"), f.get("block")) for f in factors}) == 66,
                label + " duplicate factor blocks")
        for factor in factors:
            require(factor.get("iterations") == 1000 and factor.get("scaling") == 2.,
                    label + " factor budget or scaling differs")
            for field in ("initial_objective", "final_objective", "unrefined_objective",
                          "frobenius_error_before", "frobenius_error_after", "delta_norm",
                          "effective_frobenius_error_before", "effective_frobenius_error_after"):
                finite(factor.get(field), label + "/" + field)
        finite_tree(record, label)
    return {"rounds": 20, "matrix_blocks_per_round": 66, "iterations_per_block": 1000,
            "total_refinement_wall_seconds": cost, "monotonic_error_or_AP_improvement_required": False}


def validate_complete(expdir, expected_args, row, base_protocol, train_protocol, require_completion=True):
    expdir = Path(expdir).resolve()
    expected = dict(expected_args) if isinstance(expected_args, dict) else dict(vars(expected_args))
    require(row.get("aggregator") == ALGORITHM and row.get("method") == "lora",
            "FAIR row aggregation identity differs")
    require(row.get("exp_name") == "fair_ab_r8__" + row.get("joint_primary_exp_name", ""),
            "FAIR row must name its paired primary Joint AB run")
    expected_joint = "%s__p%d__t%d__lora" % (row["condition"], row["partition_seed"], row["training_seed"])
    require(row["joint_primary_exp_name"] == expected_joint, "FAIR pairing key differs")
    require(row["condition"] in ("group_random_reference", "dirichlet_weighted_group_skew_alpha0.1")
            and row["partition_seed"] in (42, 43, 44) and row["training_seed"] in (1042, 1043),
            "FAIR crossed design differs")
    primary = validate_primary(expdir, expected, row, base_protocol)
    require(primary["rounds_executed"] == 20 and expected["fl_validation_only"] is True,
            "FAIR must retain20-round validation-only training")
    protocol = protocol_object(train_protocol)
    validate_protocol(protocol)
    contract_path = expdir / "fair_runtime_contract.json"
    rounds_path = expdir / "fair_rounds.json"
    contract, rounds = read(contract_path), read(rounds_path)
    require(contract.get("row") == row, "FAIR contract row differs")
    require(normalize_arguments(contract.get("arguments", {})) == normalize_arguments(expected),
            "FAIR contract arguments differ")
    require(protocol_object(contract.get("fair_protocol")) == protocol, "FAIR contract protocol differs")
    metadata = {"algorithm": ALGORITHM, "settings": SETTINGS, "contract_sha256": sha(contract_path)}
    result, runtime = read(expdir / "fl_validation_results.json"), read(expdir / "run_manifest.json")
    for label, record in (("result", result), ("run manifest", runtime)):
        require(record.get("aggregation_algorithm") == ALGORITHM and record.get("fair_runtime") == metadata,
                "Missing/wrong explicit FAIR runtime in " + label)
    require(result.get("method") == "LoRA-FAIR adapted to RT-DETR", "FAIR result label differs")
    require(result["parameter_counts"]["communication_params"] == 443292
            and result["parameter_counts"]["communication_bytes"] == 1773168, "FAIR payload count differs")
    for record in result["round_metrics"]:
        payload = record["communication"]["one_client_one_way"]
        require(payload.get("tensor_count") == 123 and payload.get("nonfloating_tensor_count", 0) == 0,
                "FAIR tensor payload coverage differs")
        require(payload.get("dtype_breakdown") == {"torch.float32": {"params": 443292, "bytes": 1773168}},
                "FAIR FP32 dtype payload differs")
    manifest = read(row["manifest"])
    refinement = validate_rounds(rounds, manifest, row["training_seed"])
    evidence_hashes = {name: sha(expdir / name) for name in COMPLETION_FILES}
    if require_completion:
        completion = read(expdir / "fair_completion_receipt.json")
        require(completion.get("status") == "complete" and completion.get("algorithm") == ALGORITHM,
                "FAIR completion receipt is missing/incomplete")
        require(completion.get("training_runs") == 1 and completion.get("test_evaluation_performed") is False
                and completion.get("rounds_executed") == 20, "FAIR completion scope differs")
        require(completion.get("sha256_by_file") == evidence_hashes, "FAIR completion file SHA binding differs")
    return dict(primary, algorithm=ALGORITHM, fair_runtime_contract_sha256=sha(contract_path),
                fair_rounds_sha256=sha(rounds_path), refinement=refinement,
                fair_completion_checked=bool(require_completion), evidence_sha256=evidence_hashes,
                FAIR_tensor_checkpoint_scope="runtime_metadata_and_original_pinned_core_restore;hash_gate_not_independent_deserialization")
