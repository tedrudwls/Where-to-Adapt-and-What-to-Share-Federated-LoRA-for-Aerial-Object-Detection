"""FAIR-specific completion evidence tests; synthetic JSON only, no CUDA or models."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gates import primary_gate as gate
from gates import fair_gate as fair

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")

class PrimaryFixture(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.exp = self.base / "results/fixture"
        (self.exp / "weights").mkdir(parents=True)
        (self.exp / "weights/best_federated.pt").write_bytes(b"synthetic-best-not-torch")
        (self.exp / "weights/last_federated.pt").write_bytes(b"synthetic-last-not-torch")
        self.manifest_path = self.base / "frozen/manifest.json"
        self.manifest = {"condition": "group_random_reference", "partition_seed": 42,
                         "client_sizes": [8, 16, 24], "client_eval_sizes": [{"val": n, "test": n + 1} for n in (3, 4, 5)]}
        save(self.manifest_path, self.manifest)
        self.expected = {
            "dataset": "aod4", "fl_method": "lora", "model_name": "rtdetr-l", "model_weights": str(self.base / "rtdetr-l.pt"),
            "num_clients": 3, "fl_rounds": 20, "local_epochs": 5, "partition": "iid", "dirichlet_alpha": .1,
            "lora_rank": 8, "lora_alpha": 16., "lora_dropout": 0., "batch_size": 8, "img_size": 640,
            "lr": .0003, "head_lr": .0001, "weight_decay": .0001, "backbone_lr_ratio": .1,
            "warmup_epochs": 5., "min_lr_ratio": .01, "grad_clip_norm": .1, "close_mosaic_epochs": 10,
            "fedprox_mu": 0., "reset_optimizer_each_round": True, "amp": False, "patience": 0,
            "val_interval": 1, "seed": 1042, "partition_seed": 42, "num_workers": 4,
            "cross_client_eval": True, "visualize_interval": 0, "vis_samples": 0, "mia_max_samples": 1000,
            "mia_calibration_fraction": .5, "apply_lora_backbone": True, "apply_lora_decoder": True,
            "backbone_min_channels": 64, "mode": "fl", "device": "cuda:0", "fl_validation_only": True,
            "split_file": str(self.manifest_path), "exp_dir": str(self.exp), "output_dir": str(self.exp.parent),
            "log_dir": str(self.base / "logs"), "exp_name": "fixture", "log_file": str(self.base / "logs/fixture.log")}
        self.row = {"method": "lora", "training_seed": 1042, "partition_seed": 42, "condition": "group_random_reference",
                    "manifest": str(self.manifest_path), "manifest_sha256": gate.sha(self.manifest_path), "exp_name": "fixture"}
        self.protocol = {"pretrained_weights_sha256": "b" * 64}
        self.build()

    def summary(self, base):
        entries = [{"client_id": i, "num_images": self.manifest["client_eval_sizes"][i]["val"],
                    "metrics": {"AP": base + (i - 1) * .01, "AP50": base + .1 + (i - 1) * .01, "AP75": base - .05 + (i - 1) * .01}} for i in range(3)]
        summary = {m: {"macro_mean": sum(x["metrics"][m] for x in entries) / 3} for m in ("AP", "AP50", "AP75")}
        return entries, summary

    def build(self):
        expected = dict(self.expected)
        if expected["partition"] == "iid": expected["dirichlet_alpha"] = None
        experiment = {k: expected[k] for k in gate.EXPERIMENT_KEYS}
        experiment.update(optimizer="AdamW", lr_schedule="global_step_linear_warmup_then_cosine_decay",
                          client_participation="all_clients_every_round", aggregation_weighting="local_train_image_count",
                          validation_frequency_rounds=1, local_epoch_budget_per_client=100)
        counts = {"communication_params": 443292, "communication_bytes": 443292 * 4, "trainable_params": 443292}
        if self.row["method"] == "full_ft":
            counts = {"communication_params": 32881618, "communication_bytes": 131526960, "trainable_params": 32814296}
        shared, local, policy = gate.ROLES[self.row["method"]]
        rounds = []
        for n in range(1, 21):
            entries, summary = self.summary(.2 + min(n, 19) * .005)
            comm = {"one_client_one_way": {"params": counts["communication_params"], "bytes": counts["communication_bytes"],
                                          "dtype_breakdown": {"torch.float32": {"bytes": counts["communication_bytes"]}}},
                    "rounds_executed": n, "num_clients": 3, "cumulative_total": {"bytes": counts["communication_bytes"] * 6 * n}}
            rounds.append({"round": n, "avg_AP": summary["AP"]["macro_mean"], "avg_AP50": summary["AP50"]["macro_mean"],
                           "avg_AP75": summary["AP75"]["macro_mean"], "client_local_val": entries, "client_summary": summary,
                           "client_train": [{"global_epoch": n * 5, "global_step": n * 5 * (i + 1), "avg_loss": 1., "epoch_losses": [1.] * 5} for i in range(3)],
                           "communication": comm})
        chosen = rounds[18]
        self.result = {"status": "complete", "result_kind": "federated_validation_only", "result_schema_version": 1,
                       "validation_result_schema_version": 1, "test_evaluation_performed": False,
                       "dataset": "aod4", "mode": "fl", "fl_method": self.row["method"], "seed": 1042, "partition_seed": 42,
                       "partition": expected["partition"], "dirichlet_alpha": expected["dirichlet_alpha"], "num_clients": 3,
                       "rounds_planned": 20, "rounds_executed": 20, "local_epochs": 5,
                       "experiment": copy.deepcopy(experiment), "training_experiment": copy.deepcopy(experiment),
                       "shared_lora_factor_role": shared, "client_local_lora_factor_role": local, "federated_payload_policy": policy,
                       "nonfloating_state_policy": "retain_previous_server_value", "frozen_base_sha256": "c" * 64,
                       "parameter_counts": counts, "architecture": {"parameter_counts": counts, "model_weight_sha256": "b" * 64,
                           "class_names": ["airplane", "bird", "drone", "helicopter"]}, "round_metrics": rounds,
                       "client_local_val": copy.deepcopy(chosen["client_local_val"]), "client_val_summary": copy.deepcopy(chosen["client_summary"]),
                       "selection": {"criterion": "best_macro_client_local_val_AP", "round": 19, "checkpoint": "weights/best_federated.pt",
                                     "checkpoint_sha256": gate.sha(self.exp / "weights/best_federated.pt")},
                       "split_manifest_sha256": self.row["manifest_sha256"]}
        for key in ("lora_rank", "lora_alpha", "apply_lora_backbone", "apply_lora_decoder", "backbone_min_channels"):
            self.result[key] = expected[key] if self.row["method"] != "full_ft" else None
        if self.row["method"] == "full_ft":self.result["frozen_base_sha256"] = None
        self.runtime = {"status": "complete", "arguments": expected, "split_file_sha256": self.row["manifest_sha256"], "model_weight_sha256": "b" * 64}

    def check(self):
        save(self.exp / "fl_validation_results.json", self.result)
        save(self.exp / "run_manifest.json", self.runtime)
        return gate.validate_complete(self.exp, self.expected, self.row, self.protocol)


class FairGateTest(PrimaryFixture):
    def setUp(self):
        super().setUp()
        joint = "group_random_reference__p42__t1042__lora"
        name = "fair_ab_r8__" + joint
        self.row.update(aggregator=fair.ALGORITHM, joint_primary_exp_name=joint, exp_name=name)
        self.expected.update(exp_name=name)
        self.build()
        for record in self.result["round_metrics"]:
            payload = record["communication"]["one_client_one_way"]
            payload.update(tensor_count=123, nonfloating_tensor_count=0,
                           dtype_breakdown={"torch.float32": {"params": 443292, "bytes": 1773168}})
        self.train_protocol = copy.deepcopy(fair.PROTOCOL_FIELDS)
        self.contract = {"row": self.row, "arguments": self.expected,
                         "fair_protocol": copy.deepcopy(self.train_protocol),
                         "isolated_project": str(self.base), "accepted_loader": str(self.base / "loader"),
                         "workspace": str(self.base), "data_view_index": str(self.base / "data_view.json"),
                         "science": {"algorithm": fair.ALGORITHM}}
        self.fair_rounds = {"schema_version": 1, "status": "complete", "algorithm": fair.ALGORITHM,
                            "aggregation_method": fair.AGGREGATION_METHOD, "settings": copy.deepcopy(fair.SETTINGS),
                            "refinement_seed_base": 1042, "round_records": []}
        weights = [n / sum(self.manifest["client_sizes"]) for n in self.manifest["client_sizes"]]
        factors = []
        for kind, count in (("linear", 6), ("conv2d", 42), ("mha_qkv", 6)):
            for index in range(count):
                for block in (["q", "k", "v"] if kind == "mha_qkv" else [kind]):
                    factor = {"a_key": "%s%d.A" % (kind, index), "b_key": "%s%d.B" % (kind, index),
                              "block": block, "kind": kind, "iterations": 1000, "scaling": 2.}
                    for key in ("initial_objective", "final_objective", "unrefined_objective",
                                "frobenius_error_before", "frobenius_error_after", "delta_norm",
                                "effective_frobenius_error_before", "effective_frobenius_error_after"):
                        factor[key] = .123
                    factors.append(factor)
        for number in range(1, 21):
            diagnostic = {"method": "sample_weighted_lora_fair_rtdetr_adaptation_v1",
                          "device": "cpu", "settings": copy.deepcopy(fair.SETTINGS), "seed": 1042 + number,
                          "adapter_count": 54, "factor_block_count": 66, "global_rng_modified": False,
                          "fallback_performed": False, "normalized_weights": weights,
                          "factor_diagnostics": copy.deepcopy(factors)}
            self.fair_rounds["round_records"].append({
                "status": "pass", "round": number, "aggregation_method": fair.AGGREGATION_METHOD,
                "refinement_device": "cpu", "one_client_one_way_bytes": 1773168,
                "original_non_B_FedAvg_exact": True, "client_uploads_unchanged": True,
                "CPU_Python_NumPy_RNG_preserved": True, "normalized_client_weights": weights,
                "refinement_elapsed_seconds": 1.2, "process_CPU_seconds": 1.1,
                "process_peak_RSS_bytes": 100000, "corrected_state_sha256": "a" * 64,
                "input_state_sha256": "c" * 64, "diagnostics": diagnostic})

    def write(self, completion=True):
        save(self.exp / "fair_runtime_contract.json", self.contract)
        save(self.exp / "fair_rounds.json", self.fair_rounds)
        metadata = {"algorithm": fair.ALGORITHM, "settings": fair.SETTINGS,
                    "contract_sha256": fair.sha(self.exp / "fair_runtime_contract.json")}
        for record in (self.result, self.runtime):
            record.setdefault("aggregation_algorithm", fair.ALGORITHM)
            record.setdefault("fair_runtime", metadata)
        self.result.setdefault("method", "LoRA-FAIR adapted to RT-DETR")
        save(self.exp / "fl_validation_results.json", self.result)
        save(self.exp / "run_manifest.json", self.runtime)
        if completion:
            save(self.exp / "fair_completion_receipt.json", {
                "status": "complete", "algorithm": fair.ALGORITHM, "training_runs": 1,
                "test_evaluation_performed": False, "rounds_executed": 20,
                "sha256_by_file": {name: fair.sha(self.exp / name) for name in fair.COMPLETION_FILES}})

    def check_fair(self, require_completion=True):
        return fair.validate_complete(self.exp, self.expected, self.row, self.protocol,
                                      self.train_protocol, require_completion=require_completion)

    def test_complete_fair_evidence_and_exact_earliest_tie(self):
        self.write()
        receipt = self.check_fair()
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["selected_round"], 19)
        self.assertEqual(receipt["refinement"]["matrix_blocks_per_round"], 66)
        self.assertEqual(receipt["evidence_sha256"]["weights/best_federated.pt"],
                         self.result["selection"]["checkpoint_sha256"])

    def test_ordinary_main_lora_cannot_pass_without_algorithm_metadata(self):
        self.write()
        self.result["aggregation_algorithm"] = "fedavg"
        self.write()
        with self.assertRaisesRegex(ValueError, "explicit FAIR runtime"):
            self.check_fair()

    def test_missing_round_or_factor_block_rejected(self):
        original = copy.deepcopy(self.fair_rounds)
        self.fair_rounds["round_records"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "round coverage"):
            self.check_fair()
        self.fair_rounds = original
        self.fair_rounds["round_records"][0]["diagnostics"]["factor_diagnostics"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "factor block history"):
            self.check_fair()

    def test_changed_budget_fallback_seed_or_invariant_rejected(self):
        original = copy.deepcopy(self.fair_rounds)
        for key, value in (("settings", dict(fair.SETTINGS, iterations=2)), ("seed", 1042),
                           ("global_rng_modified", True), ("fallback_performed", True)):
            with self.subTest(key=key):
                self.fair_rounds = copy.deepcopy(original)
                self.fair_rounds["round_records"][0]["diagnostics"][key] = value
                self.write()
                with self.assertRaises(ValueError):
                    self.check_fair()
        self.fair_rounds = copy.deepcopy(original)
        self.fair_rounds["round_records"][0]["client_uploads_unchanged"] = False
        self.write()
        with self.assertRaisesRegex(ValueError, "invariant"):
            self.check_fair()

    def test_nonfinite_cost_or_diagnostic_rejected(self):
        original = copy.deepcopy(self.fair_rounds)
        for key in ("refinement_elapsed_seconds", "process_CPU_seconds", "process_peak_RSS_bytes"):
            self.fair_rounds = copy.deepcopy(original)
            self.fair_rounds["round_records"][0][key] = float("nan")
            self.write()
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                self.check_fair()
        self.fair_rounds = copy.deepcopy(original)
        self.fair_rounds["round_records"][0]["diagnostics"]["factor_diagnostics"][0]["delta_norm"] = float("inf")
        self.write()
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.check_fair()

    def test_error_increase_is_diagnostic_not_success_filter(self):
        for record in self.fair_rounds["round_records"]:
            for factor in record["diagnostics"]["factor_diagnostics"]:
                factor.update(frobenius_error_before=0., frobenius_error_after=123.,
                              effective_frobenius_error_before=0., effective_frobenius_error_after=246.)
        self.write()
        self.assertEqual(self.check_fair()["status"], "pass")

    def test_contract_protocol_and_pairing_must_match(self):
        self.contract["fair_protocol"]["refinement_settings"]["learning_rate"] = .02
        self.write()
        with self.assertRaisesRegex(ValueError, "contract protocol"):
            self.check_fair()
        self.contract["fair_protocol"] = copy.deepcopy(self.train_protocol)
        self.row["joint_primary_exp_name"] = "wrong"
        self.write()
        with self.assertRaisesRegex(ValueError, "paired primary"):
            self.check_fair()

    def test_completion_is_final_hash_binding_but_can_be_deferred_by_runtime(self):
        self.write(completion=False)
        self.assertFalse(self.check_fair(require_completion=False)["fair_completion_checked"])
        with self.assertRaises(FileNotFoundError):
            self.check_fair()
        self.write()
        receipt = fair.read(self.exp / "fair_completion_receipt.json")
        receipt["sha256_by_file"]["fair_rounds.json"] = "f" * 64
        save(self.exp / "fair_completion_receipt.json", receipt)
        with self.assertRaisesRegex(ValueError, "file SHA binding"):
            self.check_fair()

    def test_wrong_weights_duplicate_blocks_and_payload_rejected(self):
        original = copy.deepcopy(self.fair_rounds)
        self.fair_rounds["round_records"][0]["normalized_client_weights"] = [1/3]*3
        self.write()
        with self.assertRaisesRegex(ValueError, "weighting"):
            self.check_fair()
        self.fair_rounds = original
        factors = self.fair_rounds["round_records"][0]["diagnostics"]["factor_diagnostics"]
        factors[-1] = copy.deepcopy(factors[-2])
        self.write()
        with self.assertRaisesRegex(ValueError, "duplicate factor blocks"):
            self.check_fair()

    def test_original_primary_gate_still_rejects_test_and_bad_selection(self):
        self.result["common_test"] = {}
        self.write()
        with self.assertRaisesRegex(ValueError, "Test fields"):
            self.check_fair()
        self.result.pop("common_test")
        self.result["selection"]["round"] = 20
        self.write()
        with self.assertRaisesRegex(ValueError, "earliest"):
            self.check_fair()

