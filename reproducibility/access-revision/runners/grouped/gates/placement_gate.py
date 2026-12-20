"""Isolated CPU/JSON/hash completion gate for one resource-matched placement run."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


EXPERIMENT_KEYS = (
    "dataset", "fl_method", "model_name", "model_weights", "num_clients", "fl_rounds",
    "local_epochs", "partition", "dirichlet_alpha", "lora_rank", "lora_alpha",
    "lora_dropout", "batch_size", "img_size", "lr", "head_lr", "weight_decay",
    "backbone_lr_ratio", "warmup_epochs", "min_lr_ratio", "grad_clip_norm",
    "close_mosaic_epochs", "fedprox_mu", "reset_optimizer_each_round", "amp", "patience",
    "val_interval", "seed", "partition_seed", "num_workers", "cross_client_eval",
    "visualize_interval", "vis_samples", "mia_max_samples", "mia_calibration_fraction",
    "apply_lora_backbone", "apply_lora_decoder", "backbone_min_channels",
)
FORBIDDEN_TEST_FIELDS = {
    "client_summary", "client_local_test", "common_test", "cross_client_matrix",
    "final_client_test", "avg_test_AP", "avg_test_AP50", "avg_test_AP75", "mia",
}
ROLES = {"full_ft": (None, None, "global_full_model_state"),
         "lora": ("A+B", None, "global_A_B_plus_global_task_head"),
         "fedsa_lora": ("A", "B", "global_A_plus_global_task_head__local_B"),
         "fixed_share_b_lora": ("B", "A", "global_B_plus_global_task_head__local_A")}
PLACEMENTS = {
    "decoder_ab_r35": {"rank": 35, "alpha": 70.0, "backbone": False, "decoder": True,
                       "trainable": 438300, "bytes": 1753200,
                       "adapters": {"LoRAMultiheadAttention": 6, "LoRALinear": 6}},
    "backbone_ab_r10": {"rank": 10, "alpha": 20.0, "backbone": True, "decoder": False,
                        "trainable": 429180, "bytes": 1716720,
                        "adapters": {"LoRAConv2d": 42}},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def finite(value, label):
    require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value), "Non-finite/invalid " + label)
    return float(value)


def close(left, right, label):
    require(abs(finite(left, label) - finite(right, label)) <= 1e-10, "Metric mismatch: " + label)


def validation_summary(entries, summary, manifest, label):
    require(isinstance(entries, list) and len(entries) == 3, "Wrong validation clients: " + label)
    require([x["client_id"] for x in entries] == [0, 1, 2], "Wrong client IDs: " + label)
    require(all(x["num_images"] == manifest["client_eval_sizes"][i]["val"] for i, x in enumerate(entries)), "Validation population differs: " + label)
    result = {}
    for metric in ("AP", "AP50", "AP75"):
        values = [finite(x["metrics"][metric], label + "/" + metric) for x in entries]
        require(all(0 <= x <= 1 for x in values), "AP is not on the 0--1 result scale")
        result[metric] = sum(values) / 3
        close(summary[metric]["macro_mean"], result[metric], label + "/" + metric)
    return result


def validate_complete(expdir, expected_args, row, protocol):
    """Validate result/manifest/budget/selection/checkpoint SHA, without torch.load."""
    expdir = Path(expdir).resolve()
    expected = dict(expected_args) if isinstance(expected_args, dict) else dict(vars(expected_args))
    require(row.get("placement") in PLACEMENTS, "Unknown placement")
    spec = PLACEMENTS[row["placement"]]
    require(row["method"] == expected["fl_method"] == "lora", "Placement requires AB sharing")
    for name, value in {"lora_rank": spec["rank"], "lora_alpha": spec["alpha"],
                        "apply_lora_backbone": spec["backbone"], "apply_lora_decoder": spec["decoder"],
                        "lora_dropout": 0.0, "backbone_min_channels": 64}.items():
        require(expected[name] == value, "Placement argument differs: " + name)
    if expected["partition"] != "dirichlet":
        expected["dirichlet_alpha"] = None
    require(expected["fl_method"] == row["method"] and expected["seed"] == row["training_seed"]
            and expected["partition_seed"] == row["partition_seed"], "Queue/expected cell identity differs")
    manifest_path = Path(row["manifest"]).resolve()
    require(sha(manifest_path) == row["manifest_sha256"], "Input split manifest changed")
    manifest = read(manifest_path)
    require(manifest["condition"] == row["condition"] and manifest["partition_seed"] == row["partition_seed"], "Input split identity differs")
    result_path, runtime_path = expdir / "fl_validation_results.json", expdir / "run_manifest.json"
    result, runtime = read(result_path), read(runtime_path)
    require(result["status"] == "complete" and result["result_kind"] == "federated_validation_only", "Validation-only result incomplete")
    require(result["result_schema_version"] == 1 and result["validation_result_schema_version"] == 1, "Unsupported validation schema")
    require(result["test_evaluation_performed"] is False and not (FORBIDDEN_TEST_FIELDS & set(result)), "Test fields in validation-only result")
    require(not (expdir / "fl_results.json").exists(), "Unexpected final-test result in training directory")
    require(runtime["status"] == "complete", "Runtime manifest is incomplete")
    for key, value in expected.items():
        require(runtime["arguments"].get(key, object()) == value, "Runtime argument differs: " + key)
    require(runtime["split_file_sha256"] == row["manifest_sha256"] == result["split_manifest_sha256"], "Split SHA differs")
    require(runtime["model_weight_sha256"] == protocol["pretrained_weights_sha256"], "Pretrained weight differs")
    for name in ("experiment", "training_experiment"):
        record = result[name]
        for key in EXPERIMENT_KEYS:
            require(record.get(key, object()) == expected[key], name + " argument differs: " + key)
        require(record["optimizer"] == "AdamW" and record["lr_schedule"] == "global_step_linear_warmup_then_cosine_decay", "Optimizer/scheduler differs")
        require(record["client_participation"] == "all_clients_every_round" and record["aggregation_weighting"] == "local_train_image_count", "Participation/aggregation differs")
        require(record["validation_frequency_rounds"] == 1 and record["local_epoch_budget_per_client"] == 100, "Validation/epoch policy differs")
    identities = {"dataset": "aod4", "mode": "fl", "fl_method": row["method"], "seed": row["training_seed"],
                  "partition_seed": row["partition_seed"], "partition": expected["partition"],
                  "dirichlet_alpha": expected["dirichlet_alpha"], "num_clients": 3,
                  "rounds_planned": 20, "rounds_executed": 20, "local_epochs": 5}
    for key, value in identities.items():
        require(result.get(key, object()) == value, "Result identity/budget differs: " + key)
    shared_role, local_role, policy = ROLES[row["method"]]
    require((result["shared_lora_factor_role"], result["client_local_lora_factor_role"], result["federated_payload_policy"]) == (shared_role, local_role, policy), "Factor-sharing policy differs")
    require(result["nonfloating_state_policy"] == "retain_previous_server_value", "Non-floating policy differs")
    for key in ("lora_rank", "lora_alpha", "apply_lora_backbone", "apply_lora_decoder", "backbone_min_channels"):
        require(result.get(key, object()) == expected[key], "Top-level LoRA policy differs: " + key)
    frozen_digest = str(result["frozen_base_sha256"])
    require(len(frozen_digest) == 64 and all(c in "0123456789abcdef" for c in frozen_digest), "Invalid frozen-base digest")
    counts = result["parameter_counts"]
    require(counts["trainable_params"] == spec["trainable"], "Placement trainable capacity differs")
    require(counts["communication_params"] == spec["trainable"] and counts["communication_bytes"] == spec["bytes"], "Placement payload differs")
    architecture = result["architecture"]
    require(architecture["parameter_counts"] == result["parameter_counts"], "Architecture/parameter counts differ")
    require(architecture["model_weight_sha256"] == protocol["pretrained_weights_sha256"], "Architecture weight SHA differs")
    require(architecture["class_names"] == ["airplane", "bird", "drone", "helicopter"], "Model class order differs")
    require(architecture["fine_tuning_mode"] == "lora" and architecture["shared_lora_factor_role"] == "A+B"
            and architecture["client_local_lora_factor_role"] is None, "Architecture sharing differs")
    adapters = architecture["adapters"]
    require(Counter(a["type"] for a in adapters) == Counter(spec["adapters"]), "Placement adapter targets differ")
    require(len({a["name"] for a in adapters}) == len(adapters), "Duplicate placement adapter names")
    require(all(a["rank"] == spec["rank"] and a["scaling"] == 2.0 for a in adapters), "Placement adapter rank/scaling differs")
    rounds = result["round_metrics"]
    require(len(rounds) == 20 and [x["round"] for x in rounds] == list(range(1, 21)), "Round history is incomplete")
    steps = [math.ceil(n / 8) for n in manifest["client_sizes"]]
    scores = []
    for number, record in enumerate(rounds, 1):
        metrics = validation_summary(record["client_local_val"], record["client_summary"], manifest, "round" + str(number))
        for key in ("AP", "AP50", "AP75"):
            close(record["avg_" + key], metrics[key], "round" + str(number) + "/avg_" + key)
        # Selection in the pinned training core uses the recorded avg_AP, so
        # preserve its exact floating-point tie behavior after checking means.
        scores.append(finite(record["avg_AP"], "round avg_AP"))
        trainers = record["client_train"]
        require(len(trainers) == 3, "Wrong training client count")
        for client, trained in enumerate(trainers):
            require(trained["global_epoch"] == number * 5 and trained["global_step"] == number * 5 * steps[client], "Effective training budget differs")
            require(len(trained["epoch_losses"]) == 5, "Local epoch history is incomplete")
            finite(trained["avg_loss"], "training avg_loss")
            for loss in trained["epoch_losses"]:
                finite(loss, "training epoch_loss")
        communication = record["communication"]
        one_way = communication["one_client_one_way"]
        require(one_way["params"] == result["parameter_counts"]["communication_params"]
                and one_way["bytes"] == result["parameter_counts"]["communication_bytes"], "Parameter/payload ledger differs")
        require(sum(v["bytes"] for v in one_way["dtype_breakdown"].values()) == one_way["bytes"], "Dtype byte ledger differs")
        require(communication["rounds_executed"] == number and communication["num_clients"] == 3, "Communication budget differs")
        require(communication["cumulative_total"]["bytes"] == one_way["bytes"] * 6 * number, "Communication total differs")
    selection = result["selection"]
    earliest = max(range(20), key=lambda i: scores[i]) + 1
    require(selection["criterion"] == "best_macro_client_local_val_AP" and selection["round"] == earliest, "Checkpoint is not earliest validation argmax")
    selected_metrics = validation_summary(result["client_local_val"], result["client_val_summary"], manifest, "selected")
    for metric in ("AP", "AP50", "AP75"):
        close(selected_metrics[metric], rounds[earliest - 1]["avg_" + metric], "selected " + metric)
        for client in range(3):
            close(result["client_local_val"][client]["metrics"][metric],
                  rounds[earliest - 1]["client_local_val"][client]["metrics"][metric],
                  "selected client%d/%s" % (client, metric))
    require(selection["checkpoint"] == "weights/best_federated.pt", "Unexpected selected checkpoint path")
    checkpoint_hashes = {}
    for name in ("best_federated.pt", "last_federated.pt"):
        path = expdir / "weights" / name
        require(path.is_file() and not path.is_symlink() and expdir in path.resolve().parents and path.stat().st_size > 0, "Missing/unsafe checkpoint: " + name)
        checkpoint_hashes[name] = sha(path)
    require(checkpoint_hashes["best_federated.pt"] == selection["checkpoint_sha256"], "Selected checkpoint SHA differs")
    return {"status": "pass", "exp_name": row["exp_name"], "placement": row["placement"], "condition": row["condition"], "method": row["method"],
            "partition_seed": row["partition_seed"], "training_seed": row["training_seed"],
            "selected_round": earliest, "validation_metrics": selected_metrics,
            "result_sha256": sha(result_path), "run_manifest_sha256": sha(runtime_path),
            "split_manifest_sha256": row["manifest_sha256"], "checkpoint_sha256": checkpoint_hashes,
            "rounds_executed": 20, "test_evaluation_performed": False,
            "checkpoint_validation_scope": "hashes_and_pinned_successful_training_core_restore_no_independent_tensor_load"}
