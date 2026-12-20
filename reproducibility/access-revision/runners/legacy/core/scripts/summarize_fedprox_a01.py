#!/usr/bin/env python3
"""Verify and summarize the selected three-seed AOD-4 FedProx sensitivity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.select_fedprox_mu import (
    METHODS,
    verify_receipt,
)


SEEDS = (42, 43, 44)
METRICS = (
    "macro_AP", "macro_AP50", "macro_AP75",
    "worst_AP", "worst_AP50", "worst_AP75",
    "common_AP", "common_AP50", "common_AP75",
    "one_client_one_way_mb", "cumulative_total_mb",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return payload


def _number(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} is not finite: {value!r}")
    return number


def _same(actual: object, expected: object, label: str) -> None:
    if isinstance(expected, float):
        if not math.isclose(_number(actual, label), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label}={actual!r}, expected {expected!r}")
    elif actual != expected:
        raise ValueError(f"{label}={actual!r}, expected {expected!r}")


def _mu_tag(mu: float) -> str:
    mapping = {0.001: "0p001", 0.01: "0p01", 0.1: "0p1"}
    for candidate, tag in mapping.items():
        if math.isclose(mu, candidate, rel_tol=0.0, abs_tol=1e-12):
            return tag
    raise ValueError(f"Selected mu is outside the frozen grid: {mu}")


def _experiment_name(method: str, mu: float | None = None) -> str:
    base = {
        "full_ft": "fl_full_ft_a0.1",
        "lora": "fl_lora_r8_a0.1",
        "fedsa_lora": "fl_fedsa_lora_r8_a0.1",
        "fixed_share_b_lora": "fl_fixed_share_b_lora_r8_a0.1",
    }[method]
    return base if mu is None else f"{base}_fedprox_mu{_mu_tag(mu)}"


def _fedavg_path(root: Path, method: str, seed: int) -> Path:
    return root / f"seed_{seed}" / _experiment_name(method) / "fl_results.json"


def _fedprox_path(root: Path, method: str, seed: int, mu: float) -> Path:
    return (
        root / f"mu_{_mu_tag(mu)}" / f"seed_{seed}"
        / _experiment_name(method, mu) / "fl_results.json"
    )


def _protocol_view(payload: Mapping[str, object]) -> dict:
    experiment = payload.get("training_experiment")
    if not isinstance(experiment, Mapping):
        raise ValueError("training_experiment is missing")
    keys = (
        "dataset", "fl_method", "model_name", "num_clients", "fl_rounds",
        "local_epochs", "partition", "dirichlet_alpha", "lora_rank",
        "lora_alpha", "lora_dropout", "batch_size", "img_size", "lr",
        "head_lr", "weight_decay", "backbone_lr_ratio", "warmup_epochs",
        "min_lr_ratio", "grad_clip_norm", "close_mosaic_epochs",
        "reset_optimizer_each_round", "amp", "patience", "val_interval",
        "apply_lora_backbone", "apply_lora_decoder", "backbone_min_channels",
        "optimizer", "lr_schedule", "augmentation_protocol",
    )
    view = {key: experiment.get(key) for key in keys}
    # Primary AOD-4 results predate the explicit multi-dataset CLI field.
    view["dataset"] = experiment.get("dataset", "aod4")
    return view


def _architecture_identity(payload: Mapping[str, object], label: str) -> dict:
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError(f"{label}.architecture is missing")
    required = (
        "ultralytics_version", "model_name", "model_weight_sha256",
        "pretrained_source_model_class", "pretrained_source_head_class",
        "pretrained_container_representation", "pretrained_tensor_state_sha256",
        "initial_target_tensor_state_sha256", "num_classes", "class_names",
        "fine_tuning_mode", "federated_payload_policy", "adapters",
        "parameter_counts",
    )
    missing = [key for key in required if key not in architecture]
    if missing:
        raise ValueError(f"{label}.architecture lacks identity fields: {missing}")
    # The absolute location of an identical model artifact is not a model
    # identity. The recorded content digest remains mandatory above.
    return {
        key: value for key, value in architecture.items()
        if key != "model_weight_path"
    }


def _parameter_identity(payload: Mapping[str, object], label: str) -> dict:
    counts = payload.get("parameter_counts")
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError(f"{label}.parameter_counts is missing")
    return dict(counts)


def _runtime_identity(result_path: Path, label: str) -> dict:
    manifest = _load_json(result_path.parent / "run_manifest.json")
    _same(manifest.get("status"), "complete", f"{label}.run_manifest.status")
    fields = (
        "python", "platform", "torch", "cuda_runtime", "cudnn", "ultralytics",
        "model_weight_sha256", "split_file_sha256",
    )
    missing = [field for field in fields if field not in manifest]
    if missing:
        raise ValueError(f"{label}.run_manifest lacks runtime fields: {missing}")
    identity = {field: manifest.get(field) for field in fields}
    for field in ("model_weight_sha256", "split_file_sha256"):
        digest = str(identity[field] or "").lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"{label}.run_manifest.{field} is not a SHA-256 digest")
        identity[field] = digest
    return identity


def _require_pair_identity(
    control: Mapping[str, object], prox: Mapping[str, object],
    control_path: Path, prox_path: Path, method: str, seed: int,
) -> None:
    prefix = f"method={method}, seed={seed}"
    comparisons = (
        (
            "architecture",
            _architecture_identity(control, "fedavg"),
            _architecture_identity(prox, "fedprox"),
        ),
        (
            "parameter_counts",
            _parameter_identity(control, "fedavg"),
            _parameter_identity(prox, "fedprox"),
        ),
        (
            "runtime",
            _runtime_identity(control_path, "fedavg"),
            _runtime_identity(prox_path, "fedprox"),
        ),
    )
    mismatches = [name for name, left, right in comparisons if left != right]
    if mismatches:
        raise ValueError(
            f"FedAvg/FedProx identity mismatch ({prefix}): {', '.join(mismatches)}"
        )


def _metric_summary(payload: Mapping[str, object], metric: str) -> Mapping[str, object]:
    client = payload.get("client_summary")
    if not isinstance(client, Mapping):
        raise ValueError("client_summary is missing")
    record = client.get(metric)
    if not isinstance(record, Mapping):
        raise ValueError(f"client_summary.{metric} is missing")
    return record


def result_row(
    payload: Mapping[str, object], *, optimizer: str, method: str, seed: int,
    expected_mu: float, relative_file: str,
) -> dict:
    """Extract the frozen validation-selected test metrics for one final run."""
    for key, expected in (
        ("status", "complete"), ("mode", "fl"),
        ("fl_method", method), ("seed", seed), ("partition_seed", seed),
        ("partition", "dirichlet"), ("dirichlet_alpha", 0.1),
        ("num_clients", 3), ("rounds_planned", 20), ("rounds_executed", 20),
        ("local_epochs", 5),
    ):
        _same(payload.get(key), expected, key)
    _same(payload.get("dataset", "aod4"), "aod4", "dataset")
    experiment = payload.get("training_experiment")
    if not isinstance(experiment, Mapping):
        raise ValueError("training_experiment is missing")
    _same(experiment.get("fedprox_mu"), expected_mu, "training_experiment.fedprox_mu")
    selection = payload.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError("selection is missing")
    _same(
        selection.get("criterion"), "best_macro_client_local_val_AP",
        "selection.criterion",
    )
    selected_round = int(selection.get("round"))
    if not 1 <= selected_round <= 20:
        raise ValueError("selection.round is outside 1..20")

    val = payload.get("client_val_summary")
    if not isinstance(val, Mapping) or not isinstance(val.get("AP"), Mapping):
        raise ValueError("client_val_summary.AP is missing")
    split_digest = str(payload.get("split_manifest_sha256", "")).lower()
    if len(split_digest) != 64 or any(char not in "0123456789abcdef" for char in split_digest):
        raise ValueError("split_manifest_sha256 is invalid")

    row = {
        "optimizer": optimizer,
        "fl_method": method,
        "seed": seed,
        "partition_seed": seed,
        "fedprox_mu": expected_mu,
        "selected_round": selected_round,
        "validation_macro_AP": _number(val["AP"].get("macro_mean"), "validation AP"),
        "split_manifest_sha256": split_digest,
        "result_file": relative_file,
    }
    for metric in ("AP", "AP50", "AP75"):
        client_metric = _metric_summary(payload, metric)
        row[f"macro_{metric}"] = _number(
            client_metric.get("macro_mean"), f"client_summary.{metric}.macro_mean"
        )
        row[f"worst_{metric}"] = _number(
            client_metric.get("worst_client"), f"client_summary.{metric}.worst_client"
        )
    common = payload.get("common_test")
    if not isinstance(common, Mapping):
        raise ValueError("common_test is missing")
    for metric in ("AP", "AP50", "AP75"):
        row[f"common_{metric}"] = _number(common.get(metric), f"common_test.{metric}")
    communication = payload.get("communication")
    if not isinstance(communication, Mapping):
        raise ValueError("communication is missing")
    one_way = communication.get("one_client_one_way")
    cumulative = communication.get("cumulative_total")
    if not isinstance(one_way, Mapping) or not isinstance(cumulative, Mapping):
        raise ValueError("structured communication accounting is missing")
    row["one_client_one_way_mb"] = _number(one_way.get("mb"), "one-way MB")
    row["cumulative_total_mb"] = _number(cumulative.get("mb"), "cumulative MB")
    return row


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if len(values) != 3:
        raise ValueError(f"Expected exactly three seeds, received {len(values)}")
    return statistics.mean(values), statistics.stdev(values)


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json(payload: object, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _selection_map(receipt: Mapping[str, object]) -> dict[str, float]:
    _same(receipt.get("status"), "pass", "selection.status")
    policy = receipt.get("policy")
    if not isinstance(policy, Mapping):
        raise ValueError("Selection receipt has no policy")
    _same(
        policy.get("test_metrics_used_for_selection"), False,
        "selection.policy.test_metrics_used_for_selection",
    )
    records = receipt.get("methods")
    if not isinstance(records, list):
        raise ValueError("Selection receipt has no methods list")
    selected = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Invalid method selection record")
        method = str(record.get("fl_method"))
        if method not in METHODS or method in selected:
            raise ValueError(f"Invalid or duplicate selected method: {method}")
        mu = _number(record.get("selected_mu"), f"selected_mu[{method}]")
        _mu_tag(mu)
        selected[method] = mu
    if set(selected) != set(METHODS):
        raise ValueError(f"Selection receipt methods mismatch: {sorted(selected)}")
    return selected


def _verify_selection_receipt(
    receipt_path: Path, fedprox_root: Path
) -> tuple[dict, dict[str, float]]:
    """Re-hash all 12 pilot files/checkpoints and independently redo argmax."""
    recomputed = verify_receipt(receipt_path, fedprox_root)
    return recomputed, _selection_map(recomputed)


def build_summary(
    *, fedavg_root: Path, fedprox_root: Path, selection_receipt: Path
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    receipt, selected_mu = _verify_selection_receipt(
        selection_receipt, fedprox_root
    )
    selection_records = {
        str(record["fl_method"]): record for record in receipt["methods"]
    }
    individual: list[dict] = []

    for method in METHODS:
        mu = selected_mu[method]
        for seed in SEEDS:
            control_path = _fedavg_path(fedavg_root, method, seed)
            prox_path = _fedprox_path(fedprox_root, method, seed, mu)
            control = _load_json(control_path)
            prox = _load_json(prox_path)
            control_row = result_row(
                control, optimizer="fedavg", method=method, seed=seed,
                expected_mu=0.0,
                relative_file=f"fedavg/{control_path.relative_to(fedavg_root).as_posix()}",
            )
            prox_row = result_row(
                prox, optimizer="fedprox", method=method, seed=seed,
                expected_mu=mu,
                relative_file=f"fedprox/{prox_path.relative_to(fedprox_root).as_posix()}",
            )
            if _protocol_view(control) != _protocol_view(prox):
                raise ValueError(
                    f"Protocol mismatch beyond fedprox_mu: method={method}, seed={seed}"
                )
            if control_row["split_manifest_sha256"] != prox_row["split_manifest_sha256"]:
                raise ValueError(f"Split digest mismatch: method={method}, seed={seed}")
            _require_pair_identity(
                control, prox, control_path, prox_path, method, seed
            )
            for metric in ("one_client_one_way_mb", "cumulative_total_mb"):
                if not math.isclose(
                    control_row[metric], prox_row[metric], rel_tol=0.0, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"FedProx changed communication payload {metric}: "
                        f"method={method}, seed={seed}"
                    )
            if seed == 42:
                selected_record = selection_records[method]
                final_selection = prox.get("selection")
                if not isinstance(final_selection, Mapping):
                    raise ValueError(f"Seed-42 final selection is missing: {method}")
                expected_checkpoint_sha = str(
                    selected_record.get("selected_checkpoint_sha256", "")
                )
                if final_selection.get("checkpoint_sha256") != expected_checkpoint_sha:
                    raise ValueError(f"Seed-42 selected checkpoint hash mismatch: {method}")
                if int(final_selection.get("round", -1)) != int(
                    selected_record.get("selected_round", -2)
                ):
                    raise ValueError(f"Seed-42 selected round mismatch: {method}")
                if not math.isclose(
                    prox_row["validation_macro_AP"],
                    _number(
                        selected_record.get("selected_validation_macro_ap"),
                        f"selected_validation_macro_ap[{method}]",
                    ),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"Seed-42 selected validation AP mismatch: {method}")
            individual.extend((control_row, prox_row))

    summaries = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in individual:
        grouped[(row["optimizer"], row["fl_method"])].append(row)
    for optimizer in ("fedavg", "fedprox"):
        for method in METHODS:
            rows = sorted(grouped[(optimizer, method)], key=lambda item: item["seed"])
            if [row["seed"] for row in rows] != list(SEEDS):
                raise ValueError(f"Missing final seeds for {optimizer}/{method}")
            summary = {
                "optimizer": optimizer,
                "fl_method": method,
                "fedprox_mu": rows[0]["fedprox_mu"],
                "seeds": "42;43;44",
                "n": 3,
            }
            for metric in METRICS:
                mean, sd = _mean_sd([float(row[metric]) for row in rows])
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_sample_sd"] = sd
            summaries.append(summary)

    paired = []
    lookup = {
        (row["optimizer"], row["fl_method"], row["seed"]): row
        for row in individual
    }
    for method in METHODS:
        for seed in SEEDS:
            control = lookup[("fedavg", method, seed)]
            prox = lookup[("fedprox", method, seed)]
            record = {
                "fl_method": method,
                "seed": seed,
                "fedprox_mu": selected_mu[method],
                "split_manifest_sha256": control["split_manifest_sha256"],
            }
            for metric in METRICS:
                record[f"delta_{metric}"] = float(prox[metric]) - float(control[metric])
            paired.append(record)

    paired_summary = []
    for method in METHODS:
        rows = [row for row in paired if row["fl_method"] == method]
        confirmation_rows = [row for row in rows if row["seed"] in (43, 44)]
        if [row["seed"] for row in confirmation_rows] != [43, 44]:
            raise ValueError(f"Missing independent confirmation seeds for {method}")
        summary = {
            "fl_method": method,
            "fedprox_mu": selected_mu[method],
            "seeds": "42;43;44",
            "n": 3,
            "delta_definition": "FedProx_minus_FedAvg",
            "confirmation_seeds": "43;44",
            "confirmation_n": 2,
        }
        for metric in METRICS:
            mean, sd = _mean_sd([float(row[f"delta_{metric}"]) for row in rows])
            summary[f"delta_{metric}_mean"] = mean
            summary[f"delta_{metric}_sample_sd"] = sd
            confirmation_values = [
                float(row[f"delta_{metric}"]) for row in confirmation_rows
            ]
            summary[f"confirmation_delta_{metric}_mean"] = statistics.mean(
                confirmation_values
            )
            summary[f"confirmation_delta_{metric}_sample_sd"] = statistics.stdev(
                confirmation_values
            )
        paired_summary.append(summary)

    report = {
        "schema_version": 1,
        "kind": "aod4_alpha0.1_shared_state_fedprox_three_seed_summary",
        "status": "pass",
        "metric_units": "raw_fraction_for_AP_metrics_decimal_MB_for_payload",
        "selection_receipt_sha256": _sha256(selection_receipt),
        "selected_mu": selected_mu,
        "test_metrics_used_for_mu_selection": False,
        "tuning_seed": 42,
        "selection_seed_included_in_three_seed_descriptive_summary": True,
        "independent_confirmation_seeds": [43, 44],
        "reporting_note": (
            "Treat the seed-42-inclusive three-seed aggregate as a descriptive "
            "sensitivity summary; use paired seeds 43 and 44 as the independent "
            "confirmation of the validation-selected coefficient."
        ),
        "seeds": list(SEEDS),
        "individual_results": individual,
        "summary_by_optimizer_method": summaries,
        "paired_fedprox_minus_fedavg": paired,
        "paired_summary": paired_summary,
    }
    return individual, summaries, paired, paired_summary, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fedavg-root", required=True, type=Path)
    parser.add_argument("--fedprox-root", required=True, type=Path)
    parser.add_argument("--selection-receipt", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    for path, label in (
        (args.fedavg_root, "--fedavg-root"),
        (args.fedprox_root, "--fedprox-root"),
    ):
        if not path.is_dir():
            parser.error(f"{label} is not a directory: {path}")
    if not args.selection_receipt.is_file():
        parser.error(f"--selection-receipt is not a file: {args.selection_receipt}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir already exists and is not empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    individual, summaries, paired, paired_summary, report = build_summary(
        fedavg_root=args.fedavg_root.resolve(),
        fedprox_root=args.fedprox_root.resolve(),
        selection_receipt=args.selection_receipt.resolve(),
    )
    outputs = {
        "fedprox_individual_results.csv": individual,
        "fedprox_summary_by_method.csv": summaries,
        "fedprox_paired_deltas.csv": paired,
        "fedprox_paired_summary.csv": paired_summary,
    }
    for filename, rows in outputs.items():
        _write_csv(rows, args.output_dir / filename)
    _write_json(report, args.output_dir / "fedprox_summary.json")

    checksum_lines = []
    for filename in sorted([*outputs, "fedprox_summary.json"]):
        checksum_lines.append(f"{_sha256(args.output_dir / filename)}  {filename}\n")
    checksum_path = args.output_dir / "SHA256SUMS"
    temporary = checksum_path.with_name(checksum_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.writelines(checksum_lines)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, checksum_path)
    print("[PASS] three-seed FedProx sensitivity verified and summarized")
    print(f"output_dir={args.output_dir}")
    for row in paired_summary:
        print(
            f"{row['fl_method']}: mu={row['fedprox_mu']:.3g} "
            f"delta_common_AP={row['delta_common_AP_mean']:.6f} "
            f"delta_macro_AP={row['delta_macro_AP_mean']:.6f}"
        )


if __name__ == "__main__":
    main()
