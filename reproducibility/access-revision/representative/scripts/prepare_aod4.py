"""Rebuild the six frozen AOD-4 video-group data views in a new directory."""
import argparse
import collections
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import sys

PACKAGE = Path(__file__).resolve().parents[1]
TOOLS = PACKAGE / "video_loader"
BINDING = PACKAGE / "data_contract" / "binding.json"
INVENTORY = PACKAGE / "data_contract" / "source_inventory.json"
BINDING_SHA256 = "ce90fc0796edb8393a9c706ef2850177b8fe8b9c9ca7ebdd0425f38ab764c44b"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((raw + "\n").encode("utf-8")).hexdigest()


def binding():
    require(digest(BINDING) == BINDING_SHA256, "Public data binding differs")
    return json.loads(BINDING.read_text(encoding="utf-8"))


def checked_loader():
    identity = binding()
    ledger = TOOLS / "SHA256SUMS"
    require(digest(ledger) == identity["packaged_loader_ledger_sha256"], "Packaged loader ledger differs")
    for line in ledger.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = TOOLS / name
        require(path.is_file() and path.resolve() == TOOLS / name and digest(path) == expected,
                "Changed packaged loader source or data: " + name)
    require(digest(INVENTORY) == identity["public_source_inventory_sha256"], "Public image inventory differs")
    sys.path.insert(0, str(TOOLS))
    loader = importlib.import_module("loader")
    require(Path(loader.__file__).resolve() == TOOLS / "loader.py", "Wrong loader module")
    require(loader.HISTORICAL_SHA in {identity["original_historical_manifest_sha256"],
                                      identity["public_source_inventory_sha256"]}, "Unknown loader inventory contract")
    # The accepted loader reads only metadata.source_hash_inventory.records from the old file.
    # Its original path-bearing JSON envelope is replaced by a hash-pinned public envelope.
    loader.HISTORICAL_SHA = identity["public_source_inventory_sha256"]
    return loader


def normalized_manifest(document):
    doc = dict(document)
    base = PurePosixPath(doc["dataset_root"])
    doc["dataset_root"] = "."
    doc["client_yamls"] = [PurePosixPath(p).relative_to(base).as_posix() for p in doc["client_yamls"]]
    doc["full_yaml"] = PurePosixPath(doc["full_yaml"]).relative_to(base).as_posix()
    return doc


def verify_relocated(dataset, *, require_receipt=True):
    """Verify the relocated data paths and all membership, label and fold fields in six manifests."""
    dataset = Path(dataset).resolve()
    accepted = binding()["accepted_manifests"]
    digests = {}
    for name, expected in accepted.items():
        p = dataset / "cells" / name / "manifest.json"
        doc = json.loads(p.read_text())
        require(Path(doc["dataset_root"]).resolve() == dataset, "Manifest names another dataset")
        current = canonical_digest(normalized_manifest(doc))
        require(current == expected["normalized_sha256"], "Semantic split mismatch: " + name)
        digests[name] = {"local_sha256": digest(p), "normalized_sha256": current,
                         "accepted_original_sha256": expected["original_sha256"]}
    if require_receipt:
        report = json.loads((dataset.parent / "portable_data_receipt.json").read_text())
        require(report["status"] == "pass" and report["manifests"] == digests, "Relocated manifest binding changed")
    return digests


def check_data_contract(raw_root=None):
    loader = checked_loader()
    raw = loader.read(INVENTORY)["metadata"]["source_hash_inventory"]["records"]
    records = {(s + ":" + str(i)): (name, h) for s, members in raw.items() for i, name, h in members}
    included = loader.jsonl(TOOLS / "frozen/included_images.jsonl")
    held = loader.jsonl(TOOLS / "frozen/held_images.jsonl")
    assignments = loader.read(TOOLS / "frozen/assignments.json")
    require(len(records) == len(included) + len(held) == 22516, "Original UID coverage changed")
    require(len({r["original_uid"] for r in included + held}) == len(records), "Duplicate UIDs")
    for r in included + held:
        require(records.get(r["original_uid"]) == (r["file_name"], r["content_sha256"]),
                "Inventory disagrees with frozen row " + r["original_uid"])
    if raw_root is not None:
        cocos = {}
        for split, expected in loader.COCO_SHA.items():
            p = Path(raw_root) / split / "_annotations.coco.json"
            require(digest(p) == expected, "Raw annotation file differs: " + split)
            cocos[split] = loader.read(p)
        loader.validate_metadata(cocos, included, held, assignments, records)
    inputs = {"included": included, "held": held, "assignments": assignments}
    _, views = loader.expected_views(inputs, Path.cwd())
    roles = {role: loader.group_summary(views["pooled/" + role]) for role in loader.ROLES}
    require({r: v["images"] for r, v in roles.items()} == binding()["role_counts"], "Population differs")
    require(len(views) == 27, "Unexpected number of image views")
    for name, ref in binding()["accepted_manifests"].items():
        condition, seed = name.rsplit("_s", 1)
        sizes, splits, eval_sizes = [], [], []
        for c in range(3):
            members = views["cells/%s/client_%d/train" % (name, c)]
            sizes.append(len(members))
            splits.append([r["image_id"] for r in members])
            eval_sizes.append({key: len(views["evaluation/%s/client_%d" % (role, c)])
                               for key, role in (("val", "validation"), ("test", "test"))})
        doc = {"schema_version": 1, "policy": loader.POLICY, "condition": condition,
               "partition_seed": int(seed), "assignments_sha256": loader.ASSIGNMENTS_SHA,
               "dataset_root": ".", "client_yamls": ["cells/%s/client_%d/dataset.yaml" % (name, c) for c in range(3)],
               "client_splits": splits, "client_sizes": sizes, "client_eval_sizes": eval_sizes,
               "class_names": loader.CLASSES, "full_yaml": "full.yaml", "split_counts": roles}
        require(canonical_digest(doc) == ref["normalized_sha256"], "Frozen partition reconstruction differs: " + name)
    return {"status": "pass", "images_included": len(included), "images_held": len(held),
            "roles": roles, "checked_partitions": 6, "checked_views": len(views),
            "raw_annotation_checks": 3 if raw_root is not None else 0, "pixel_checks_in_this_metadata_check": 0}


def build(args):
    raw, project, out = (p.resolve() for p in (args.raw_root, args.project, args.output))
    require(not out.exists(), "Choose a new output directory")
    for source in (PACKAGE, project, raw):
        require(out != source and source not in out.parents and out not in source.parents,
                "Place the output outside the package, training code and raw data")
    require((project / "main.py").is_file(), "Training core unavailable")
    check_data_contract(raw)
    out.mkdir(parents=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics_config")
    # Run the same acceptance entry point and all 27 CPU data-loader batches as the original study.
    sys.argv = [str(TOOLS / "verify_server.py"), "--project", str(project), "--data-root", str(raw),
                "--historical-manifest", str(INVENTORY), "--output", str(out)]
    try:
        runpy.run_path(str(TOOLS / "verify_server.py"), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    accepted = json.loads((out / "acceptance_receipt.json").read_text())
    require(accepted["status"] == "pass" and (out / "READY").is_file(), "CPU data acceptance incomplete")
    manifest_digests = verify_relocated(out / "dataset", require_receipt=False)
    result = {"status": "pass", "manifests": manifest_digests, "cpu_view_checks": accepted["cpu_dataloader_views"],
              "assignment_sha256": accepted["assignments_sha256"], "local_acceptance_sha256": digest(out / "acceptance_receipt.json"),
              "source_inventory_sha256": digest(INVENTORY)}
    (out / "portable_data_receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Portable data receipt:", out / "portable_data_receipt.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="Verify frozen membership and six reference manifests without pixel data")
    check.add_argument("--raw-root", type=Path, help="Optionally verify the three original annotations and all UID/class records")
    prepare = actions.add_parser("build", help="Materialize and CPU-check the dataset and all six manifests")
    prepare.add_argument("--raw-root", type=Path, required=True)
    prepare.add_argument("--project", type=Path, default=PACKAGE / "core")
    prepare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "check":
        print(json.dumps(check_data_contract(args.raw_root), indent=2))
    else:
        build(args)


if __name__ == "__main__":
    main()
