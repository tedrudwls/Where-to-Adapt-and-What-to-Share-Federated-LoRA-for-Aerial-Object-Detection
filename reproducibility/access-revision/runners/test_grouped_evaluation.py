import copy
import json
from pathlib import Path
import tempfile
import unittest

import evaluate_grouped as ev


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.result = {"status": "complete", "result_kind": "federated_validation_only",
                       "test_evaluation_performed": False, "rounds_executed": 20,
                       "round_metrics": [{"round": n, "client_summary": {"AP": {"macro_mean": float(n in (2, 8))}}}
                                         for n in range(1, 21)],
                       "selection": {"criterion": "best_macro_client_local_val_AP", "round": 2}}

    def test_earliest_tie(self):
        self.assertEqual(ev.best_round(self.result), 2)
        self.result["selection"]["round"] = 8
        with self.assertRaises(ValueError):
            ev.best_round(self.result)

    def test_refuse_incomplete_and_test_selected(self):
        for key, value in (("rounds_executed", 19), ("test_evaluation_performed", True), ("status", "running")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ev.best_round(dict(self.result, **{key:value}))

    def test_nonfinite_or_missing_round(self):
        self.result["round_metrics"][4]["client_summary"]["AP"]["macro_mean"] = float("nan")
        with self.assertRaises(ValueError):
            ev.best_round(self.result)
        self.result["round_metrics"].pop()
        with self.assertRaises(ValueError):
            ev.best_round(self.result)

    def test_iid_serialized_alpha_and_run_binding(self):
        recipe = next(r for r in ev.recipes().values() if r["study"] == "primary" and r["condition"] == "group_random_reference")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / recipe["exp_name"]
            (path / "weights").mkdir(parents=True)
            weight = path / "weights/best_federated.pt"
            weight.write_bytes(b"fixture weight")
            split = path / "fixture.json"
            split.write_bytes(b"{}")
            write = lambda name, value: (path/name).write_text(json.dumps(value))
            args = dict(recipe["arguments_excluding_host_paths"], dirichlet_alpha=None, exp_dir=str(path), split_file=str(split))
            write("run_manifest.json", {"status":"complete", "arguments":args, "split_file_sha256":ev.sha(split)})
            result = copy.deepcopy(self.result)
            result.update(split_manifest_sha256=ev.sha(split))
            result["selection"].update(checkpoint="weights/best_federated.pt", checkpoint_sha256=ev.sha(weight))
            for row in result["round_metrics"]:
                row["client_summary"].update(AP50={"macro_mean":0.5}, AP75={"macro_mean":0.25})
            write("fl_validation_results.json", result)
            self.assertEqual(ev.make_record(path, recipe, False)["selected_round"], 2)
            with self.assertRaises(ValueError):
                ev.make_record(path, recipe, True)
            weight.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                ev.make_record(path, recipe, False)
