import os
import tempfile
import unittest
from pathlib import Path

from replay_helpers import official_lines, selected_round
from run import HERE, private_protocol, read
from score_selected import validate_oracle


class ProtocolTests(unittest.TestCase):
    def test_complete_design_and_optimized_parameters(self):
        runs = read(HERE / "protocol.json")["runs"]
        methods = {"full_ft", "lora", "fedsa_lora", "fixed_share_b_lora"}
        self.assertEqual(len(runs), 24)
        self.assertEqual({(r["method"], r["seed"], r["condition"]) for r in runs},
                         {(m, s, c) for m in methods for s in (42, 43, 44) for c in ("iid", "alpha0.1")})
        self.assertEqual(len({r["split_sha256"] for r in runs}), 6)
        for row in runs:
            e = row["experiment"]
            self.assertEqual((e["fl_rounds"],e["local_epochs"],e["num_clients"]), (20,5,3))
            self.assertEqual(e["batch_size"],8)
            self.assertEqual(e["lr"],.0001 if row["method"] == "full_ft" else .0003)
            self.assertTrue(e["reset_optimizer_each_round"])
            self.assertFalse(e["amp"])

    def test_private_views_rebase_links_and_exclude_caches(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            raw, original, new = root / "raw.jpg", root / "original", root / "tmp" / "clone"
            raw.write_bytes(b"sample")
            tag = "fixture"
            split = "manifests/split_fixture.json"
            for name in ("dataset_manifest.json", split):
                file = original / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("{}")
                Path(str(file) + ".sha256").write_text("sha")
            files = original / "yolo" / tag
            files.mkdir(parents=True)
            (files / "one.jpg").symlink_to(os.path.relpath(raw, files))
            (files / "one.txt").write_text("gt")
            (files / "labels.cache").touch()
            private_protocol(original, {"split_relative_path":split}, new)
            relocated = new / "yolo" / tag
            self.assertEqual((relocated / "one.jpg").resolve(), raw.resolve())
            self.assertFalse(Path(os.readlink(relocated / "one.jpg")).is_absolute())
            self.assertFalse((relocated / "labels.cache").exists())
            (relocated / "one.txt").write_text("modified")
            self.assertEqual((files / "one.txt").read_text(),"gt")

    def test_earliest_validation_peak_and_submission_order(self):
        history = [{"round": r, "avg_AP": 1 if r in (4,8) else 0} for r in range(1,21)]
        self.assertEqual(selected_round({"round_metrics":history}),4)
        rows = official_lines([[0,0,4,6,.2,0], [1,1,5,6,.9,9]]).splitlines()
        self.assertEqual([r.split(",")[5] for r in rows],["10","1"])
        self.assertEqual(rows[0].split(",")[:4],["1","1","4","5"])

    def test_uncertified_official_evaluator_rejected(self):
        with self.assertRaises(ValueError):
            validate_oracle({"status":"not_run_no_matlab_or_octave"})


if __name__ == "__main__":
    unittest.main()
