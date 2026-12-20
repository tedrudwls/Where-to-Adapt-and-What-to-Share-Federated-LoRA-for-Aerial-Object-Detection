"""Rebuild the release's seed summaries from portable individual-run rows (stdlib)."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

SEEDS = {42, 43, 44}
METRICS = ("AP", "AP50", "AP75")
METHODS = {"full_ft": "FedAvg-FT", "lora": "FedLoRA-AB",
           "fedsa_lora": "FedLoRA-A", "fixed_share_b_lora": "FedLoRA-B"}


def write_csv(path, rows):
    if not rows:
        raise ValueError("Empty table: " + str(path))
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".10f") if isinstance(v, float) else v for k, v in row.items()})


def generate(individual, output):
    cohorts = defaultdict(lambda: defaultdict(dict))
    for row in individual:
        group = cohorts[row["cohort"]][tuple(row["configuration"])]
        pair = (row["partition_seed"], row["training_seed"])
        if pair in group or not all(math.isfinite(x) for x in row["metrics"].values()):
            raise ValueError("Invalid or duplicate run: " + row["run"])
        group[pair] = row
    sizes = {"historical96": 32, "source_filtered12": 4, "visdrone_official24": 8,
             "fedprox12": 4, "video84": 14}
    if set(cohorts) != set(sizes):
        raise ValueError("Table cohorts incomplete")
    tables = {}
    for name, expected in sizes.items():
        series = cohorts[name]
        if len(series) != expected:
            raise ValueError("Unexpected configuration count: " + name)
        crossed = name == "video84"
        pairs = {(p, t) for p in SEEDS for t in (1042, 1043)} if crossed else {(s, s) for s in SEEDS}
        grouped = []
        for config, by_seed in sorted(series.items()):
            if set(by_seed) != pairs:
                raise ValueError("Incomplete seed pairing: " + str(config))
            examples = [by_seed[p] for p in sorted(by_seed)]
            dims = {"historical96": ("configuration",), "source_filtered12": ("method",),
                    "visdrone_official24": ("condition","method"), "fedprox12": ("method",),
                    "video84": ("condition","study","method")}[name]
            row = dict(zip(dims,config))
            if name == "fedprox12":
                mus = {r["selected_mu"] for r in examples}
                if len(mus) != 1:
                    raise ValueError("Inconsistent selected mu")
                row["selected_mu"] = mus.pop()
            for metric in sorted(examples[0]["metrics"]):
                values = [r["metrics"][metric] for r in examples]
                row[metric + "_mean"] = mean(values)
                row[metric + "_sample_sd"] = stdev(values)
            grouped.append(row)
        tables[name] = grouped
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / (name + "_summary.csv"), rows)
    return tables


def reference_check(tables, accepted):
    """Check every numeric summary column represented by the respective RC1 CSV."""
    files = {"source_filtered12": "source_filtered_results.csv", "fedprox12": "fedprox_results.csv",
             "visdrone_official24": "visdrone_official_results.csv", "video84": "accepted_summary.csv"}
    checked = {}
    for cohort, filename in files.items():
        actual = tables[cohort]
        keys = [k for k in ("condition", "study", "method") if k in actual[0]]
        rows = {tuple(r[k] for k in keys): r for r in actual}
        count = 0
        with (accepted / filename).open(newline="", encoding="utf-8") as stream:
            references = list(csv.DictReader(stream))
        if set(rows) != {tuple(r[k] for k in keys) for r in references} or len(rows) != len(references):
            raise ValueError("Different method groups: " + filename)
        for ref in references:
            row = rows[tuple(ref[k] for k in keys)]
            for k, val in row.items():
                if k in keys:
                    continue
                target = k
                if cohort == "fedprox12":
                    target = k.replace("_sample_sd", "_sd")
                    if target.startswith("paired_delta_"):
                        target += "_pp"
                if not math.isclose(float(val), float(ref[target]), rel_tol=0, abs_tol=1e-8):
                    raise ValueError("Different metric: " + filename + " " + k)
                count += 1
        checked[filename] = count
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path(__file__).with_name("run_rows.json"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for generated CSVs")
    opts = parser.parse_args()
    generate(json.loads(opts.rows.read_text(encoding="utf-8")), opts.output)
