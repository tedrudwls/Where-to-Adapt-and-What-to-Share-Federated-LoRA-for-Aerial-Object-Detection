#!/usr/bin/env python3
"""Reproduce the archived AOD-4 studies from a relocated candidate tree."""
import argparse
import contextlib
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
sys.path.insert(0, str(CORE))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def catalog():
    return load(HERE / "catalog.json")


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def public_split(root, row, db):
    name = row["split"]
    path = root / "splits" / "aod4_historical" / name
    require(
        digest(path) == db["splits"][name]["portable_sha256"],
        f"Frozen public split differs: {name}",
    )
    return path


def prepare(opts, row, db):
    from data.dataset import generated_yolo_tree_sha256
    from scripts.evaluate_aod4_source_filtered import _load_source_catalog
    from scripts.prepare_split import _build_yolo_tree

    original = load(public_split(opts.candidate, row, db))
    local = opts.work / "data" / row["split"][:-5]
    target = local / row["split"]
    viewname = target.stem.replace("split_", "yolo_", 1)
    with lock(local.parent / (local.name + ".lock")):
        if local.exists():
            receipt = load(local / "binding.json")
            stored = load(target)
            require(
                stored["metadata"]["data_root"] == str(opts.data_root),
                "Use another work root for different source data",
            )
            require(
                receipt["local_split_sha256"] == digest(target),
                "Changed local manifest",
            )
            require(
                receipt["public_split_sha256"]
                == db["splits"][row["split"]]["portable_sha256"],
                "Changed public binding",
            )
            require(
                generated_yolo_tree_sha256(str(local / viewname))
                == stored["metadata"]["generated_yolo_tree_sha256"],
                "Changed local YOLO view",
            )
            normalized = copy.deepcopy(stored)
            for key in ("data_root", "generated_yolo_tree_sha256"):
                normalized["metadata"][key] = original["metadata"][key]
            require(normalized == original, "Relocated membership or protocol differs")
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=local.parent) as temp:
                stage = Path(temp) / "stage"
                stage.mkdir()
                selected, selection, _ = _load_source_catalog(original, opts.data_root)
                require(
                    selection["selection_sha256"] == db["filter_selection_sha256"],
                    "Source inventory differs",
                )
                selected["_data_root"] = str(opts.data_root)
                meta = original["metadata"]
                assignments = {
                    split: [
                        client["splits"][split]["image_ids"]
                        for client in sorted(
                            original["clients"], key=lambda c: int(c["client_id"])
                        )
                    ]
                    for split in ("train", "val", "test")
                }
                _build_yolo_tree(
                    str(stage / viewname),
                    str(local / viewname),
                    selected,
                    assignments,
                    {int(k): int(v) for k, v in meta["cat_id_to_label"].items()},
                    meta["class_names"],
                    meta["num_clients"],
                )
                meta["data_root"] = str(opts.data_root)
                meta["generated_yolo_tree_sha256"] = generated_yolo_tree_sha256(
                    str(stage / viewname)
                )
                dump(stage / target.name, original)
                dump(
                    stage / "binding.json",
                    {
                        "public_split_sha256": db["splits"][row["split"]][
                            "portable_sha256"
                        ],
                        "historical_split_sha256": db["splits"][row["split"]][
                            "historical_sha256"
                        ],
                        "local_split_sha256": digest(stage / target.name),
                        "path_dependent_fields": [
                            "metadata.data_root",
                            "metadata.generated_yolo_tree_sha256",
                        ],
                    },
                )
                stage.rename(local)
    return target


def flags(values):
    argv = []
    for name, value in values.items():
        if value is None:
            continue
        flag = "--" + name
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            elif name in (
                "apply_lora_backbone",
                "apply_lora_decoder",
                "amp",
                "reset_optimizer_each_round",
                "cross_client_eval",
            ):
                argv.append("--no-" + name)
        else:
            argv.extend([flag, str(value)])
    return argv


def args_for(row, opts, split):
    values = dict(row["args"])
    resultroot = opts.work / "results"
    if row["family"] == "historical":
        study = Path("historical") / ("seed_" + str(values["seed"]))
    else:
        mu = str(values["fedprox_mu"]).replace(".", "p")
        study = Path("fedprox") / ("mu_" + mu) / ("seed_" + str(values["seed"]))
    out = resultroot / study
    change = dict(
        data_root=str(opts.data_root),
        split_file=str(split),
        output_dir=str(out),
        log_dir=str(opts.work / "logs" / study),
        model_weights=str(opts.weights),
        device=opts.device,
    )
    values.update(change)
    if row["family"] == "fedprox-selected" and values["seed"] == 42:
        values["fl_validation_only"] = False
        values["resume"] = str(out / values["exp_name"])
    return values


def check(root):
    from configs.config import get_args
    from collections import Counter

    db = catalog()
    rows = db["runs"]
    counts = Counter(r["family"] for r in rows)
    require(
        counts
        == {
            "historical": 96,
            "fedprox-selected": 12,
            "fedprox-pilot": 12,
            "source-filtered": 12,
        },
        counts,
    )
    require(
        len(set(r["id"] for r in rows)) == len(rows) and len(db["splits"]) == 9,
        "Duplicate ID/missing split",
    )
    for name, rec in load(HERE / "core_sources.json").items():
        require(digest(CORE / name) == rec["packaged_sha256"], f"Changed source {name}")
    for name in db["splits"]:
        public_split(root, {"split": name}, db)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        weight = work / "argument-parser-fixture.pt"
        weight.touch()
        opts = argparse.Namespace(
            work=work, data_root=work / "raw", weights=weight, device="cpu"
        )
        for row in rows:
            if row["family"] == "source-filtered":
                continue
            values = args_for(row, opts, work / row["split"])
            parsed = get_args(flags(values))
            for key, value in values.items():
                if (
                    key == "dirichlet_alpha"
                    and parsed.partition == "iid"
                    and value is None
                ):
                    continue  # The executable ignores alpha for IID and records it as null.
                require(
                    getattr(parsed, key) == value, f"{row['id']} parser changes {key}"
                )
            if row["family"] == "fedprox-pilot":
                require(
                    parsed.fl_validation_only
                    and parsed.seed == 42
                    and not parsed.resume,
                    row["id"],
                )
            if row["family"] == "fedprox-selected":
                require(
                    parsed.fedprox_mu == db["frozen_mu"][parsed.fl_method], row["id"]
                )
    return {
        "status": "pass",
        "split_files": len(db["splits"]),
        "families": dict(counts),
        "parsed_training_or_resume_commands": 120,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    commands.add_parser("check").add_argument("--candidate", type=Path, required=True)
    for action in ("plan", "run", "smoke", "prepare"):
        p = commands.add_parser(action)
        p.add_argument("id")
        for key in ("candidate", "data-root", "weights", "work"):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        p.add_argument(
            "--checkpoint",
            type=Path,
            help="Original or published checkpoint for a source-filtered cell",
        )
        p.add_argument(
            "--selection",
            type=Path,
            help="Fresh 12-pilot receipt for post-selection training/evaluation",
        )
    a = parser.parse_args()
    db = catalog()
    if a.action == "list":
        print("\n".join(r["id"] for r in db["runs"]))
        return
    a.candidate = a.candidate.resolve()
    if a.action == "check":
        print(json.dumps(check(a.candidate), indent=2))
        return
    rows = {r["id"]: r for r in db["runs"]}
    require(a.id in rows, f"Unknown run ID {a.id}; see list")
    row = rows[a.id]
    for key in ("work", "weights", "data_root", "checkpoint", "selection"):
        v = getattr(a, key, None)
        if v is not None:
            setattr(a, key, v.resolve())
    split = a.work / "data" / row["split"][:-5] / row["split"]
    source = public_split(a.candidate, row, db)
    filtered = row["family"] == "source-filtered"
    recipe = {"id": a.id, "frozen_split": str(source), "local_split": str(split)}
    if filtered:
        recipe.update(
            checkpoint=row["checkpoint"],
            selection_sha256=db["filter_selection_sha256"],
            test_images=2036,
            archived_ap=row["reference"],
        )
    else:
        values = args_for(row, a, split)
        program = CORE / ("scripts/preflight.py" if a.action == "smoke" else "main.py")
        cmd = [sys.executable, str(program), *flags(values)]
        recipe.update(argv=cmd)
    if a.action == "plan":
        print(json.dumps(recipe, indent=2))
        return
    for external in (a.candidate, a.data_root):
        require(
            a.work != external and external not in a.work.parents,
            "Work must be outside the candidate and raw inputs",
        )
    require(a.data_root.is_dir(), "Missing AOD-4 Images root")
    if a.action == "prepare":
        print(prepare(a, row, db))
        return
    require(digest(a.weights) == db["pretrained_sha256"], "Base weight SHA-256 differs")
    a.work.mkdir(parents=True, exist_ok=True)
    if filtered:
        require(
            a.action == "run", "Use the historical training role for a labeled smoke"
        )
        from filtered import evaluate

        evaluate(a, row, db, source)
        return
    prepare(a, row, db)
    exp = Path(values["output_dir"]) / values["exp_name"]
    lockname = str(exp.relative_to(a.work)).replace("/", "--") + ".lock"
    with lock(a.work / "locks" / lockname):
        if a.action == "smoke":
            # get_args creates output/log directories; keep those private to the smoke.
            with tempfile.TemporaryDirectory(dir=a.work) as scratch:
                values.update(output_dir=scratch, log_dir=scratch, resume=None)
                cmd = [sys.executable, str(program), *flags(values)]
                subprocess.run(cmd, check=True, cwd=scratch)
            return
        if row["family"] == "fedprox-selected":
            from scripts.select_fedprox_mu import verify_receipt

            require(
                a.selection is not None,
                "Pass --selection produced by the released select_fedprox_mu.py on all 12 pilot results",
            )
            receipt = verify_receipt(a.selection, a.work / "results/fedprox")
            choice = next(
                x for x in receipt["methods"] if x["fl_method"] == values["fl_method"]
            )
            require(
                choice["selected_mu"] == values["fedprox_mu"],
                f"Fresh validation selected {choice['selected_mu']}; archived cell uses {values['fedprox_mu']}. Record this discrepancy.",
            )
            if values.get("resume"):
                require(
                    (exp / "fl_validation_results.json").is_file()
                    and not (exp / "fl_results.json").exists(),
                    "Expected the selected validation-only seed-42 pilot without a completed final result",
                )
            else:
                require(not exp.exists(), f"Output already exists: {exp}")
        else:
            require(not exp.exists(), f"Output already exists: {exp}")
        print(json.dumps(recipe, sort_keys=True), flush=True)
        subprocess.run(cmd, cwd=a.work, check=True)


if __name__ == "__main__":
    main()
