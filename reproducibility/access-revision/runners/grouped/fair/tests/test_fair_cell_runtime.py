"""CPU tests of the actual pinned federated loop with toy clients, no detector."""
import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import typing
import unittest
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run_fair_cell as runtime
import fair_core

CORE = Path(os.environ.get("GROUPED_CORE", str(HERE.parents[2] / "representative/core"))).resolve()


class ToyWrapper:
    ft_mode = "lora"
    def __init__(self, state=None):
        self.modules, values = [], {}
        for kind, count in (("LoRALinear", 6), ("LoRAConv2d", 42), ("LoRAMultiheadAttention", 6)):
            for number in range(count):
                name = kind + str(number)
                module = type(kind, (), {})()
                module.rank, module.scaling, module.groups = 8, 2., 1
                self.modules.append((name, module))
                if kind == "LoRALinear":
                    a, b = (8, 1), (1, 8)
                elif kind == "LoRAConv2d":
                    a, b = (8, 1, 1, 1), (1, 8, 1, 1)
                else:
                    a, b = (3, 8, 1), (3, 1, 8)
                values[name + ".lora_A"] = torch.ones(a) * .01
                values[name + ".lora_B"] = torch.zeros(b)
        values["head.weight"] = torch.zeros(443292 - sum(x.numel() for x in values.values()))
        self.state = values if state is None else {k: v.clone() for k, v in state.items()}
        self.model = SimpleNamespace(named_modules=lambda: self.modules)
    def shared_lora_factor_role(self):
        return "A+B"
    def local_personalized_factor_role(self):
        return None
    def get_aggregation_state(self):
        return {k: v.clone() for k, v in self.state.items()}
    def set_aggregation_state(self, value):
        self.state = {k: v.clone() for k, v in value.items()}
    def count_params(self):
        return {"trainable_params": 443292, "communication_bytes": 1773168}


def actual_loop_namespace(output):
    project = CORE
    source = project / "trainers/fl_server.py"
    tree = ast.parse(source.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in {"FLServer", "run_federated_learning"}]
    require_names = {node.name for node in selected}
    assert require_names == {"FLServer", "run_federated_learning"}
    environment = {"np": np, "torch": torch, "os": os, "copy": copy,
                   "NONFLOATING_STATE_POLICY": "keep_previous_server_value"}
    environment.update(vars(typing))
    environment["_cpu_clone_state"] = lambda state: {k: v.detach().cpu().clone() for k, v in state.items()}
    environment["_payload_statistics"] = lambda state: {
        "params": sum(v.numel() for v in state.values()),
        "bytes": sum(v.numel() * v.element_size() for v in state.values()),
        "mb": sum(v.numel() * v.element_size() for v in state.values()) / 1e6}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), environment)
    module = SimpleNamespace(**environment)
    trace = {"models": [], "epochs": [], "validation_states": [], "selected": None}
    def new_models(args, data):
        trace["models"] = [ToyWrapper() for _ in range(3)]
        return trace["models"]
    class Trainer:
        def __init__(self, model, yaml, args, client_id, total_epochs):
            self.model, self.client = model, client_id
            assert total_epochs == 100
        def set_global_params(self):
            pass
        def train_epoch(self, epochs):
            trace["epochs"].append(epochs)
            for key in self.model.state:
                if key.endswith("lora_B"):
                    self.model.state[key] += .01 * (self.client + 1)
            return {"avg_loss": 1.0}
    def evaluate(models, data, args, split):
        assert split == "val"
        round_number = len(trace["validation_states"]) + 1
        values = [runtime.state_hash(model.get_aggregation_state()) for model in models]
        assert len(set(values)) == 1
        # Every validation must see the corrected output, never the unrefined mean.
        assert abs(float(next(v for k, v in models[0].state.items() if k.endswith("lora_B")).flatten()[0])
                   - (.145 * round_number)) < 1e-5
        trace["validation_states"].append(values[0])
        ap = .9 if round_number in (2, 3) else .2
        metrics = {name: {"macro_mean": ap, "sample_std": 0.} for name in ("AP", "AP50", "AP75")}
        return [{"metrics": {name: ap for name in metrics}} for _ in models], metrics
    def checkpoint(**kwargs):
        return {"shared_state": kwargs["server"].get_global_state(), "round": kwargs["round_number"],
                "selection": kwargs["selection"], "local_val": kwargs["local_val"],
                "local_val_summary": kwargs["local_val_summary"]}
    def apply_checkpoint(payload, models, args, data):
        trace["selected"] = payload["round"]
        for model in models:
            model.set_aggregation_state(payload["shared_state"])
    def validation_result(**kwargs):
        return {"rounds_executed": kwargs["rounds_executed"], "test_evaluation_performed": False,
                "selected_round": kwargs["selected_payload"]["round"],
                "round_metrics": kwargs["round_metrics"]}
    module._new_client_models = new_models
    module.FLLocalTrainer = Trainer
    module._validate_data_info = lambda *a: None
    module._evaluate_client_local = evaluate
    module._communication_accounting = lambda state, n, r: {"round": r}
    module._make_checkpoint = checkpoint
    module._atomic_torch_save = lambda payload, path: torch.save(payload, path)
    module._load_checkpoint = lambda path: torch.load(path, map_location="cpu", weights_only=False)
    module._apply_checkpoint = apply_checkpoint
    module._build_validation_only_results = validation_result
    module._build_final_results = lambda **kwargs: (_ for _ in ()).throw(AssertionError("test touched"))
    module._save_plots = lambda *a: None
    module.save_results_json = lambda payload, path: Path(path).write_text(json.dumps(payload))
    module.save_detection_samples = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("visualization touched"))
    # The actual function retains this dictionary as its globals. Forward all
    # dynamic monkeypatches through it so it exercises the real loop ordering.
    class Proxy:
        def __getattr__(self, name):
            return environment[name]
        def __setattr__(self, name, value):
            environment[name] = value
    for key, value in vars(module).items():
        environment[key] = value
    return Proxy(), trace, hashlib.sha256(source.read_bytes()).hexdigest()


def fake_refinement(states, weights, previous, specs, settings, seed):
    assert settings == runtime.SETTINGS and settings["iterations"] == 1000
    corrected, normalized = fair_core._averaged_state(states, weights, previous)
    for key in corrected:
        if key.endswith("lora_B"):
            corrected[key] += .125
    factors = []
    for spec in specs:
        for label in (("q", "k", "v") if spec["kind"] == "mha_qkv" else ("single",)):
            factors.append(dict(spec, block=label, iterations=1000))
    return corrected, {"factor_diagnostics": factors, "seed": seed, "settings": settings,
                       "normalized_weights": normalized.tolist()}


class RuntimeIntegrationTest(unittest.TestCase):
    def test_actual20round_loop_uses_correction_before_validation_and_earliest_tie_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            module, trace, before_sha = actual_loop_namespace(output)
            main = SimpleNamespace(_runtime_manifest=lambda *a: {"status": "running"})
            original = module.FLServer.aggregate
            args = SimpleNamespace(fl_method="lora", num_clients=3, fl_rounds=20, local_epochs=5,
                exp_dir=str(output), visualize_interval=0, patience=0, fl_validation_only=True)
            data = {"class_names": ["a", "b", "c", "d"], "client_yamls": ["unused"] * 3,
                    "client_sizes": [1, 1, 1]}
            meta = {"algorithm": runtime.ALGORITHM, "settings": runtime.SETTINGS, "contract_sha256": "a" * 64}
            with mock.patch.object(fair_core, "aggregate_fair", side_effect=fake_refinement), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                with runtime.FairTrainingHooks(module, main, output, output, meta, 1042) as hook:
                    result = module.run_federated_learning(args, data)
                    self.assertEqual(len(hook.records), 20)
                    self.assertEqual(main._runtime_manifest()["fair_runtime"], meta)
                    rounds = hook._rounds("complete")
            self.assertIs(module.FLServer.aggregate, original)
            self.assertFalse(hasattr(module.FLServer, "_isolated_lora_fair_installed"))
            self.assertEqual(result["selected_round"], 2)
            self.assertEqual(trace["selected"], 2)
            self.assertEqual(result["method"], runtime.METHOD_LABEL)
            self.assertEqual(result["fair_runtime"], meta)
            self.assertEqual(trace["epochs"], [5] * 60)
            for name, number in (("best_federated.pt", 2), ("last_federated.pt", 20)):
                checkpoint = torch.load(output / "weights" / name, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["round"], number)
                self.assertEqual(checkpoint["fair_runtime"], meta)
                self.assertEqual(runtime.state_hash(checkpoint["shared_state"]), trace["validation_states"][number - 1])
            self.assertEqual([record["seed"] for record in rounds["round_records"]], list(range(1043, 1063)))
            self.assertTrue(all(record["CPU_Python_NumPy_RNG_preserved"] for record in hook.records))
            self.assertTrue(all(len(record["input_state_sha256"]) == 64 for record in hook.records))
            source = CORE / "trainers/fl_server.py"
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before_sha)

    def test_failure_restores_hooks_and_does_not_write_completed_result(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            module, _, _ = actual_loop_namespace(out)
            main = SimpleNamespace(_runtime_manifest=lambda *a: {})
            original = module.FLServer.aggregate
            args = SimpleNamespace(fl_method="lora", num_clients=3, fl_rounds=20, local_epochs=5,
                exp_dir=str(out), visualize_interval=0, patience=0, fl_validation_only=True)
            data = {"client_yamls": ["unused"] * 3, "client_sizes": [1, 1, 1]}
            with mock.patch.object(fair_core, "aggregate_fair", side_effect=FloatingPointError("fixture nonfinite")), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                with self.assertRaisesRegex(FloatingPointError, "fixture nonfinite"):
                    with runtime.FairTrainingHooks(module, main, out, out, {}, 1042):
                        module.run_federated_learning(args, data)
            self.assertIs(module.FLServer.aggregate, original)
            self.assertFalse((out / "fl_validation_results.json").exists())
            self.assertFalse((out / "fair_completion_receipt.json").exists())

    def test_test_evaluation_is_explicitly_blocked_and_patches_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            module, _, _ = actual_loop_namespace(Path(directory))
            main = SimpleNamespace(_runtime_manifest=lambda: {})
            original = module._build_final_results
            with runtime.FairTrainingHooks(module, main, directory, directory, {}, 1042):
                with self.assertRaisesRegex(RuntimeError, "test evaluation is forbidden"):
                    module._build_final_results()
            self.assertIs(module._build_final_results, original)

    def test_rng_snapshot_and_payload_hash_are_sensitive_without_initializing_CUDA(self):
        before = runtime._rng_snapshot()
        self.assertTrue(runtime._rng_equal(before, runtime._rng_snapshot()))
        changed = copy.deepcopy(before)
        changed["torch"][0] ^= 1
        self.assertFalse(runtime._rng_equal(before, changed))
        self.assertNotEqual(runtime.state_hash({"a": torch.zeros(1)}), runtime.state_hash({"a": torch.ones(1)}))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
