#!/usr/bin/env python3
"""Select one positive FedProx coefficient per method using validation AP only.

The selector is deliberately narrow: it accepts exactly the frozen AOD-4
Dirichlet alpha=0.1, seed-42 pilot grid and reads the selected checkpoint's
equal-client macro validation AP.  Test-result fields are neither accessed nor
copied into the receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional


METHODS = ("full_ft", "lora", "fedsa_lora", "fixed_share_b_lora")
MU_GRID = (0.001, 0.01, 0.1)
TUNING_SEED = 42
EXPECTED_ROUNDS = 20
EXPECTED_LOCAL_EPOCHS = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_json_object(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return payload


def _finite_number(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} is not finite: {value!r}")
    return number


def _require_equal(actual: object, expected: object, label: str) -> None:
    if isinstance(expected, float):
        observed = _finite_number(actual, label)
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label}={observed!r}, expected {expected!r}")
        return
    if actual != expected:
        raise ValueError(f"{label}={actual!r}, expected {expected!r}")


def _mu_from_grid(value: object) -> float:
    observed = _finite_number(value, "training_experiment.fedprox_mu")
    matches = [
        candidate for candidate in MU_GRID
        if math.isclose(observed, candidate, rel_tol=0.0, abs_tol=1e-12)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"FedProx mu {observed!r} is outside the frozen grid {list(MU_GRID)}"
        )
    return matches[0]


@dataclass(frozen=True)
class ValidationCandidate:
    fl_method: str
    mu: float
    validation_macro_ap: float
    selected_round: int
    split_manifest_sha256: str
    result_sha256: str
    result_file: str
    checkpoint_sha256: str
    checkpoint_file: str
    architecture_sha256: str
    parameter_counts_sha256: str
    frozen_base_sha256: Optional[str]


def validation_candidate_from_payload(
    payload: Mapping[str, object], *, source_path: Path, results_root: Path
) -> ValidationCandidate:
    """Extract only validation/protocol fields from one completed pilot result.

    Keeping this extraction as a small pure function makes it testable with a
    mapping that raises if any test-metric key is touched.
    """

    _require_equal(payload.get("status"), "complete", "status")
    _require_equal(
        payload.get("result_kind"), "federated_validation_only", "result_kind"
    )
    _require_equal(
        payload.get("test_evaluation_performed"), False,
        "test_evaluation_performed",
    )
    forbidden_test_fields = {
        "client_summary", "client_local_test", "common_test", "cross_client_matrix",
        "final_client_test", "avg_test_AP", "avg_test_AP50", "avg_test_AP75", "mia",
    }
    leaked = sorted(field for field in forbidden_test_fields if field in payload)
    if leaked:
        raise ValueError(f"Validation-only result contains test fields: {leaked}")
    _require_equal(payload.get("dataset"), "aod4", "dataset")
    _require_equal(payload.get("mode"), "fl", "mode")
    method = str(payload.get("fl_method"))
    if method not in METHODS:
        raise ValueError(f"Unsupported fl_method in pilot: {method!r}")
    _require_equal(payload.get("seed"), TUNING_SEED, "seed")
    _require_equal(payload.get("partition_seed"), TUNING_SEED, "partition_seed")
    _require_equal(payload.get("partition"), "dirichlet", "partition")
    _require_equal(payload.get("dirichlet_alpha"), 0.1, "dirichlet_alpha")
    _require_equal(payload.get("num_clients"), 3, "num_clients")
    _require_equal(payload.get("rounds_planned"), EXPECTED_ROUNDS, "rounds_planned")
    _require_equal(payload.get("rounds_executed"), EXPECTED_ROUNDS, "rounds_executed")
    _require_equal(payload.get("local_epochs"), EXPECTED_LOCAL_EPOCHS, "local_epochs")

    experiment = payload.get("training_experiment")
    if not isinstance(experiment, Mapping):
        raise ValueError("training_experiment is missing or invalid")
    expectations = {
        "fl_method": method,
        "num_clients": 3,
        "fl_rounds": EXPECTED_ROUNDS,
        "local_epochs": EXPECTED_LOCAL_EPOCHS,
        "partition": "dirichlet",
        "dirichlet_alpha": 0.1,
        "seed": TUNING_SEED,
        "partition_seed": TUNING_SEED,
        "batch_size": 8,
        "img_size": 640,
        "num_workers": 4,
        "weight_decay": 0.0001,
        "warmup_epochs": 5.0,
        "min_lr_ratio": 0.01,
        "grad_clip_norm": 0.1,
        "close_mosaic_epochs": 10,
        "reset_optimizer_each_round": True,
        "amp": False,
        "patience": 0,
        "optimizer": "AdamW",
        "lr_schedule": "global_step_linear_warmup_then_cosine_decay",
    }
    for key, expected in expectations.items():
        _require_equal(experiment.get(key), expected, f"training_experiment.{key}")
    expected_lr = 0.0001 if method == "full_ft" else 0.0003
    _require_equal(experiment.get("lr"), expected_lr, "training_experiment.lr")
    _require_equal(experiment.get("head_lr"), 0.0001, "training_experiment.head_lr")
    _require_equal(
        experiment.get("backbone_lr_ratio"), 0.1,
        "training_experiment.backbone_lr_ratio",
    )
    if method != "full_ft":
        for key, expected in (
            ("lora_rank", 8),
            ("lora_alpha", 16.0),
            ("lora_dropout", 0.0),
            ("apply_lora_backbone", True),
            ("apply_lora_decoder", True),
            ("backbone_min_channels", 64),
        ):
            _require_equal(experiment.get(key), expected, f"training_experiment.{key}")
    mu = _mu_from_grid(experiment.get("fedprox_mu"))

    selection = payload.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError("selection is missing or invalid")
    _require_equal(
        selection.get("criterion"), "best_macro_client_local_val_AP",
        "selection.criterion",
    )
    try:
        selected_round = int(selection.get("round"))
    except (TypeError, ValueError) as error:
        raise ValueError("selection.round is invalid") from error
    if not 1 <= selected_round <= EXPECTED_ROUNDS:
        raise ValueError(f"selection.round is outside 1..{EXPECTED_ROUNDS}")
    checkpoint_name = selection.get("checkpoint")
    if checkpoint_name != "weights/best_federated.pt":
        raise ValueError(
            "selection.checkpoint must be the relative validation-selected checkpoint"
        )
    recorded_checkpoint_sha = str(selection.get("checkpoint_sha256", "")).lower()
    if len(recorded_checkpoint_sha) != 64 or any(
        char not in "0123456789abcdef" for char in recorded_checkpoint_sha
    ):
        raise ValueError("selection.checkpoint_sha256 is invalid")

    validation = payload.get("client_val_summary")
    if not isinstance(validation, Mapping):
        raise ValueError("client_val_summary is missing or invalid")
    ap = validation.get("AP")
    if not isinstance(ap, Mapping):
        raise ValueError("client_val_summary.AP is missing or invalid")
    score = _finite_number(ap.get("macro_mean"), "client_val_summary.AP.macro_mean")

    split_digest = str(payload.get("split_manifest_sha256", "")).lower()
    if len(split_digest) != 64 or any(char not in "0123456789abcdef" for char in split_digest):
        raise ValueError("split_manifest_sha256 is not a lowercase SHA-256 digest")

    source_path = source_path.resolve()
    results_root = results_root.resolve()
    try:
        relative = source_path.relative_to(results_root).as_posix()
    except ValueError as error:
        raise ValueError(f"Result is outside --results-root: {source_path}") from error
    checkpoint_path = (source_path.parent / str(checkpoint_name)).resolve()
    try:
        checkpoint_relative = checkpoint_path.relative_to(results_root).as_posix()
    except ValueError as error:
        raise ValueError(f"Checkpoint is outside --results-root: {checkpoint_path}") from error
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    actual_checkpoint_sha = _sha256(checkpoint_path)
    if actual_checkpoint_sha != recorded_checkpoint_sha:
        raise ValueError(
            "Validation checkpoint hash mismatch: "
            f"recorded={recorded_checkpoint_sha}, actual={actual_checkpoint_sha}"
        )

    architecture = payload.get("architecture")
    parameter_counts = payload.get("parameter_counts")
    if not isinstance(architecture, Mapping) or not architecture:
        raise ValueError("architecture is missing or invalid")
    if not isinstance(parameter_counts, Mapping) or not parameter_counts:
        raise ValueError("parameter_counts is missing or invalid")
    frozen_base_sha = payload.get("frozen_base_sha256")
    if method == "full_ft":
        if frozen_base_sha is not None:
            raise ValueError("Full-FT validation result must not record a frozen base digest")
    else:
        frozen_base_sha = str(frozen_base_sha or "").lower()
        if len(frozen_base_sha) != 64 or any(
            char not in "0123456789abcdef" for char in frozen_base_sha
        ):
            raise ValueError("frozen_base_sha256 is invalid")

    return ValidationCandidate(
        fl_method=method,
        mu=mu,
        validation_macro_ap=score,
        selected_round=selected_round,
        split_manifest_sha256=split_digest,
        result_sha256=_sha256(source_path),
        result_file=relative,
        checkpoint_sha256=actual_checkpoint_sha,
        checkpoint_file=checkpoint_relative,
        architecture_sha256=_canonical_sha256(architecture),
        parameter_counts_sha256=_canonical_sha256(parameter_counts),
        frozen_base_sha256=frozen_base_sha,
    )


def select_by_validation(
    candidates: list[ValidationCandidate],
) -> dict[str, ValidationCandidate]:
    expected_pairs = {(method, mu) for method in METHODS for mu in MU_GRID}
    observed_pairs = [(item.fl_method, item.mu) for item in candidates]
    duplicates = sorted({pair for pair in observed_pairs if observed_pairs.count(pair) > 1})
    if duplicates:
        raise ValueError(f"Duplicate method/mu pilot results: {duplicates}")
    missing = sorted(expected_pairs - set(observed_pairs))
    unexpected = sorted(set(observed_pairs) - expected_pairs)
    if missing or unexpected:
        raise ValueError(f"Pilot grid mismatch; missing={missing}, unexpected={unexpected}")
    digests = {item.split_manifest_sha256 for item in candidates}
    if len(digests) != 1:
        raise ValueError(f"Pilot candidates do not share one split manifest: {sorted(digests)}")

    selected: dict[str, ValidationCandidate] = {}
    for method in METHODS:
        method_candidates = [item for item in candidates if item.fl_method == method]
        # max AP, then smaller mu.  selected_round is already earliest on exact
        # round-level AP ties because the trainer updates on strict improvement.
        selected[method] = sorted(
            method_candidates,
            key=lambda item: (-item.validation_macro_ap, item.mu),
        )[0]
    return selected


def build_receipt(candidates: list[ValidationCandidate]) -> dict:
    selected = select_by_validation(candidates)
    return {
        "schema_version": 1,
        "kind": "aod4_alpha0.1_shared_state_fedprox_mu_selection",
        "status": "pass",
        "policy": {
            "dataset": "aod4",
            "partition": "dirichlet",
            "dirichlet_alpha": 0.1,
            "tuning_seed": TUNING_SEED,
            "candidate_mu_grid": list(MU_GRID),
            "score": "selected_checkpoint_equal_client_macro_validation_AP",
            "score_path": "client_val_summary.AP.macro_mean",
            "test_metrics_used_for_selection": False,
            "method_specific_mu": True,
            "tie_break": "smaller_mu_on_exact_validation_AP_tie",
            "round_tie_break": "earliest_round_via_strict_improvement_checkpointing",
            "proximal_scope": "federated_shared_trainable_parameters",
            "proximal_reference": "post_broadcast_server_state_at_round_start",
            "persistent_local_factor_policy": "unconstrained_by_proximal_term",
        },
        "split_manifest_sha256": candidates[0].split_manifest_sha256,
        "methods": [
            {
                "fl_method": method,
                "selected_mu": selected[method].mu,
                "selected_validation_macro_ap": selected[method].validation_macro_ap,
                "selected_round": selected[method].selected_round,
                "selected_result_file": selected[method].result_file,
                "selected_result_sha256": selected[method].result_sha256,
                "selected_validation_result_file": selected[method].result_file,
                "selected_validation_result_sha256": selected[method].result_sha256,
                "selected_checkpoint_file": selected[method].checkpoint_file,
                "selected_checkpoint_sha256": selected[method].checkpoint_sha256,
                "candidates": [
                    asdict(item)
                    for item in sorted(
                        (candidate for candidate in candidates if candidate.fl_method == method),
                        key=lambda candidate: candidate.mu,
                    )
                ],
            }
            for method in METHODS
        ],
    }


def _load_candidates(results_root: Path) -> list[ValidationCandidate]:
    paths = sorted(results_root.glob("mu_*/seed_42/*/fl_validation_results.json"))
    if not paths:
        raise FileNotFoundError(
            f"No seed-42 pilot results below {results_root}/mu_*/seed_42"
        )
    candidates = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Result root is not an object: {path}")
        candidates.append(
            validation_candidate_from_payload(
                payload, source_path=path, results_root=results_root
            )
        )
    return candidates


def verify_receipt(receipt_path: Path, results_root: Path) -> dict:
    """Recompute the full 12-cell selection and require an exact receipt match."""
    receipt = _load_json_object(receipt_path)
    recomputed = build_receipt(_load_candidates(results_root))
    if receipt != recomputed:
        raise ValueError(
            "Selection receipt does not equal the independently recomputed "
            "12-candidate validation-only receipt"
        )
    return recomputed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-result", type=Path)
    parser.add_argument("--verify-receipt", type=Path)
    parser.add_argument("--expected-method", choices=METHODS)
    parser.add_argument("--expected-mu", type=float)
    args = parser.parse_args(argv)

    results_root = args.results_root.resolve()
    if not results_root.is_dir():
        parser.error(f"--results-root is not a directory: {results_root}")
    if args.check_result is not None and args.verify_receipt is not None:
        parser.error("--check-result and --verify-receipt are mutually exclusive")
    if args.verify_receipt is not None:
        if args.output is not None:
            parser.error("--verify-receipt and --output are mutually exclusive")
        if args.expected_method is not None or args.expected_mu is not None:
            parser.error("--expected-method/--expected-mu require --check-result")
        verify_receipt(args.verify_receipt, results_root)
        print(f"[PASS] recomputed 12-candidate selection receipt: {args.verify_receipt}")
        return
    if args.check_result is not None:
        if args.output is not None:
            parser.error("--check-result and --output are mutually exclusive")
        if args.expected_method is None or args.expected_mu is None:
            parser.error("--check-result requires --expected-method and --expected-mu")
        payload = _load_json_object(args.check_result)
        candidate = validation_candidate_from_payload(
            payload, source_path=args.check_result, results_root=results_root
        )
        _require_equal(candidate.fl_method, args.expected_method, "fl_method")
        _require_equal(candidate.mu, _mu_from_grid(args.expected_mu), "fedprox_mu")
        print(f"[PASS] validation-only FedProx result: {args.check_result}")
        return
    if args.output is None:
        parser.error(
            "--output is required unless --check-result or --verify-receipt is used"
        )
    if args.expected_method is not None or args.expected_mu is not None:
        parser.error("--expected-method/--expected-mu require --check-result")
    if args.output.exists() or Path(str(args.output) + ".sha256").exists():
        parser.error("Selection output already exists; use a new evidence path")

    receipt = build_receipt(_load_candidates(results_root))
    _atomic_json(receipt, args.output)
    digest = _sha256(args.output)
    checksum = Path(str(args.output) + ".sha256")
    _atomic_text(f"{digest}  {args.output.name}\n", checksum)
    print(f"[PASS] validation-only FedProx mu selection: {args.output}")
    for record in receipt["methods"]:
        print(
            f"{record['fl_method']}: mu={record['selected_mu']:.3g} "
            f"val_macro_AP={record['selected_validation_macro_ap']:.6f} "
            f"round={record['selected_round']}"
        )
    print(f"receipt_sha256={digest}")


if __name__ == "__main__":
    main()
