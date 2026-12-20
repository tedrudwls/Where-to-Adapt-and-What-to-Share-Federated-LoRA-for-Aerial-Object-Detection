import argparse
from collections import Counter
import tempfile
import unittest
from pathlib import Path

from run import args_for, catalog, flags, load, HERE


class CatalogTests(unittest.TestCase):
    def test_full_crossing(self):
        rows = catalog()["runs"]
        self.assertEqual(
            Counter(r["family"] for r in rows),
            {
                "historical": 96,
                "source-filtered": 12,
                "fedprox-pilot": 12,
                "fedprox-selected": 12,
            },
        )
        for seed in (42, 43, 44):
            legacy = [
                r
                for r in rows
                if r["family"] == "historical" and r["args"]["seed"] == seed
            ]
            self.assertEqual(
                Counter(r["args"]["mode"] for r in legacy),
                {"fl": 24, "solo": 6, "centralized": 2},
            )
        self.assertEqual(len({r["id"] for r in rows}), 132)

    def test_pilot_and_finalize_share_selected_output(self):
        opts = argparse.Namespace(
            work=Path("/scratch"),
            data_root=Path("raw"),
            weights=Path("rtdetr-l.pt"),
            device="cpu",
        )
        db = catalog()
        for method, mu in db["frozen_mu"].items():
            pilots = [
                r
                for r in db["runs"]
                if r["family"] == "fedprox-pilot" and r["args"]["fl_method"] == method
            ]
            self.assertEqual(
                {p["args"]["fedprox_mu"] for p in pilots}, {0.001, 0.01, 0.1}
            )
            selected = next(
                r for r in db["runs"] if r["id"] == f"fedprox-selected/{method}_s42"
            )
            trial = next(r for r in pilots if r["args"]["fedprox_mu"] == mu)
            a = args_for(trial, opts, Path("split.json"))
            b = args_for(selected, opts, Path("split.json"))
            self.assertTrue(a["fl_validation_only"])
            self.assertNotIn("resume", a)
            self.assertFalse(b["fl_validation_only"])
            self.assertEqual(str(Path(a["output_dir"]) / a["exp_name"]), b["resume"])

    def test_frozen_filtered_checkpoint_provenance(self):
        refs = load(HERE / "filtered_reference.json")
        rows = [r for r in catalog()["runs"] if r["family"] == "source-filtered"]
        self.assertEqual(len(refs), len(rows))
        for r in rows:
            endpoint = refs[r["id"].split("/", 1)[1]]
            self.assertEqual(
                r["reference"]["filtered_common_macro"], endpoint["filtered"]["macro"]
            )
            self.assertEqual(len(endpoint["raw"]["per_client_model"]), 3)
            self.assertEqual(sum(endpoint["filtered"]["class_support"].values()), 2573)
            self.assertNotEqual(
                r["checkpoint"]["public_sha256"], r["checkpoint"]["historical_sha256"]
            )

    def test_boolean_option_forms(self):
        self.assertEqual(
            flags(
                {
                    "apply_lora_backbone": False,
                    "run_mia": False,
                    "amp": False,
                    "fl_validation_only": True,
                    "client_id": 0,
                    "resume": None,
                }
            ),
            [
                "--no-apply_lora_backbone",
                "--no-amp",
                "--fl_validation_only",
                "--client_id",
                "0",
            ],
        )


if __name__ == "__main__":
    unittest.main()
