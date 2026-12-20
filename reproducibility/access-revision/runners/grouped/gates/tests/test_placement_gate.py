"""Synthetic JSON completion contracts; no model loading or GPU."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("placement_gate_under_test", Path(__file__).resolve().parents[1] / "placement_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


class PlacementGateTest(unittest.TestCase):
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
            "lora_rank": 35, "lora_alpha": 70., "lora_dropout": 0., "batch_size": 8, "img_size": 640,
            "lr": .0003, "head_lr": .0001, "weight_decay": .0001, "backbone_lr_ratio": .1,
            "warmup_epochs": 5., "min_lr_ratio": .01, "grad_clip_norm": .1, "close_mosaic_epochs": 10,
            "fedprox_mu": 0., "reset_optimizer_each_round": True, "amp": False, "patience": 0,
            "val_interval": 1, "seed": 1042, "partition_seed": 42, "num_workers": 4,
            "cross_client_eval": True, "visualize_interval": 0, "vis_samples": 0, "mia_max_samples": 1000,
            "mia_calibration_fraction": .5, "apply_lora_backbone": False, "apply_lora_decoder": True,
            "backbone_min_channels": 64, "mode": "fl", "device": "cuda:0", "fl_validation_only": True,
            "split_file": str(self.manifest_path), "exp_dir": str(self.exp), "output_dir": str(self.exp.parent),
            "log_dir": str(self.base / "logs"), "exp_name": "fixture", "log_file": str(self.base / "logs/fixture.log")}
        self.row = {"method": "lora", "placement": "decoder_ab_r35", "training_seed": 1042, "partition_seed": 42, "condition": "group_random_reference",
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
        spec = gate.PLACEMENTS[self.row["placement"]]
        counts = {"communication_params": spec["trainable"], "communication_bytes": spec["bytes"], "trainable_params": spec["trainable"]}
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
                           "class_names": ["airplane", "bird", "drone", "helicopter"], "fine_tuning_mode": "lora",
                           "shared_lora_factor_role": "A+B", "client_local_lora_factor_role": None,
                           "adapters": [{"name": kind + str(i), "type": kind, "rank": spec["rank"], "scaling": 2.0}
                                        for kind, n in spec["adapters"].items() for i in range(n)]}, "round_metrics": rounds,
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

    def test_complete_run_and_exact_tie_choose_earliest(self):
        receipt = self.check()
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["selected_round"], 19)
        self.assertFalse(receipt["test_evaluation_performed"])

    def test_both_measured_placements_pass_with_exact_counts(self):
        for placement, spec in gate.PLACEMENTS.items():
            self.row["placement"] = placement
            self.expected.update(lora_rank=spec["rank"], lora_alpha=spec["alpha"],
                                 apply_lora_backbone=spec["backbone"], apply_lora_decoder=spec["decoder"])
            self.build()
            with self.subTest(placement=placement):
                self.assertEqual(self.check()["placement"], placement)

    def test_reference_alpha_is_normalized_to_none(self):
        self.assertIsNone(self.runtime["arguments"]["dirichlet_alpha"])
        self.check()
        self.runtime["arguments"]["dirichlet_alpha"] = .1
        with self.assertRaisesRegex(ValueError, "dirichlet_alpha"):self.check()

    def test_skew_alpha_is_preserved(self):
        self.expected["partition"] = "dirichlet"
        self.row["condition"] = self.manifest["condition"] = "dirichlet_weighted_group_skew_alpha0.1"
        save(self.manifest_path, self.manifest)
        self.row["manifest_sha256"] = gate.sha(self.manifest_path)
        self.build();self.check()

    def test_incomplete_round_epoch_and_step_are_rejected(self):
        for mutate in (lambda r:r["round_metrics"].pop(), lambda r:r["round_metrics"][2]["client_train"][1].update(global_epoch=14),
                       lambda r:r["round_metrics"][-1]["client_train"][2].update(global_step=299)):
            before = copy.deepcopy(self.result);mutate(self.result)
            with self.assertRaises(ValueError):self.check()
            self.result = before

    def test_later_tied_selection_and_wrong_macro_mean_are_rejected(self):
        self.result["selection"]["round"] = 20
        with self.assertRaisesRegex(ValueError, "earliest"):self.check()
        self.result["selection"]["round"] = 19
        self.result["client_val_summary"]["AP"]["macro_mean"] += .01
        with self.assertRaisesRegex(ValueError, "Metric mismatch"):self.check()

    def test_test_fields_or_final_test_result_are_rejected(self):
        self.result["common_test"] = {}
        with self.assertRaisesRegex(ValueError, "Test fields"):self.check()
        self.result.pop("common_test")
        save(self.exp / "fl_results.json", {})
        with self.assertRaisesRegex(ValueError, "final-test"):self.check()

    def test_changed_checkpoint_or_missing_last_are_rejected(self):
        p = self.exp / "weights/best_federated.pt";p.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA"):self.check()
        self.result["selection"]["checkpoint_sha256"] = gate.sha(p)
        (self.exp / "weights/last_federated.pt").unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint"):self.check()

    def test_changed_manifest_or_weight_is_rejected(self):
        self.runtime["model_weight_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "Pretrained"):self.check()
        self.runtime["model_weight_sha256"] = "b" * 64
        self.manifest_path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "split manifest"):self.check()

    def test_nonfinite_validation_or_training_loss_is_rejected(self):
        self.result["round_metrics"][0]["client_local_val"][0]["metrics"]["AP"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):self.check()
        self.build()
        self.result["round_metrics"][0]["client_train"][1]["epoch_losses"][2] = float("inf")
        with self.assertRaisesRegex(ValueError, "Non-finite"):self.check()

    def test_wrong_client_population_routing_and_payload_are_rejected(self):
        for mutate in (lambda r:r["client_local_val"][0].update(num_images=99),
                       lambda r:r.update(shared_lora_factor_role="A"),
                       lambda r:r["round_metrics"][4]["communication"]["cumulative_total"].update(bytes=1)):
            before = copy.deepcopy(self.result);mutate(self.result)
            with self.assertRaises(ValueError):self.check()
            self.result = before

    def test_runtime_and_training_hyperparameters_are_strict(self):
        self.runtime["arguments"]["amp"] = True
        with self.assertRaisesRegex(ValueError, "Runtime argument"):self.check()
        self.runtime["arguments"]["amp"] = False
        self.result["training_experiment"]["seed"] = 43
        with self.assertRaisesRegex(ValueError, "training_experiment"):self.check()

    def test_selected_ap50_ap75_and_client_metrics_match_winning_round(self):
        # Preserve the selected macro mean while corrupting client assignment.
        self.result["client_local_val"][0]["metrics"]["AP50"] += .01
        self.result["client_local_val"][1]["metrics"]["AP50"] -= .01
        with self.assertRaisesRegex(ValueError, "selected client"):self.check()
        self.build()
        self.result["client_val_summary"]["AP75"]["macro_mean"] += .01
        for entry in self.result["client_local_val"]:entry["metrics"]["AP75"] += .01
        with self.assertRaisesRegex(ValueError, "selected AP75"):self.check()

    def test_joint_capacity_or_payload_is_rejected(self):
        self.result["parameter_counts"]["trainable_params"] = 443292
        with self.assertRaisesRegex(ValueError, "Placement trainable capacity"):self.check()
        self.build()
        self.result["parameter_counts"]["communication_bytes"] = 1773168
        with self.assertRaisesRegex(ValueError, "Placement payload"):self.check()

    def test_wrong_rank_alpha_target_flags_or_method_are_rejected(self):
        for key, value in [("lora_rank", 8), ("lora_alpha", 16.), ("apply_lora_backbone", True),
                           ("apply_lora_decoder", False), ("lora_dropout", .1)]:
            old = self.expected[key]
            self.expected[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Placement argument"):
                self.check()
            self.expected[key] = old
        self.expected["fl_method"] = self.row["method"] = "fedsa_lora"
        with self.assertRaisesRegex(ValueError, "AB sharing"):self.check()

    def test_adapter_architecture_rank_scaling_types_and_count_are_rejected(self):
        for mutate in [lambda a:a.pop(), lambda a:a[0].update(rank=8), lambda a:a[0].update(scaling=1.),
                       lambda a:a[0].update(type="LoRAConv2d"), lambda a:a[1].update(name=a[0]["name"])]:
            self.build()
            mutate(self.result["architecture"]["adapters"])
            with self.assertRaisesRegex(ValueError, "[Pp]lacement adapter"):
                self.check()

    def test_unknown_placement_is_rejected(self):
        self.row["placement"] = "joint_ab"
        with self.assertRaisesRegex(ValueError, "Unknown placement"):self.check()


if __name__ == "__main__":
    unittest.main()
