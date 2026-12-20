"""Frozen video-group/UID loader. Does not call the historical AOD-4 splitter."""
import collections
import hashlib
import json
import math
import os
import re
from pathlib import Path

CLASSES = ["airplane", "bird", "drone", "helicopter"]
CONDITIONS = ("group_random_reference", "dirichlet_weighted_group_skew_alpha0.1")
SEEDS = (42, 43, 44)
ROLES = ("train", "validation", "test")
POLICY = "aod4_video_uid_frozen_groups_v1"
ASSIGNMENTS_SHA = "684c9b46a1eaca18fd98c925eebf08ce4bb01e6b1b993e7d942c29cd67c562ef"
COCO_SHA = {
    "train": "2747ec58917c399c4bc20ef110900fcda5df45b655e7d350d96013da22d2ffa4",
    "val": "55e232cf11e1012460288864ea00c2a4b2fed9d6684eec8d63b72cfb4a6707f4",
    "test": "761fa3c537c15017edccb5acdcd35ae78ca52746bf010630862de1798d572595",
}
HISTORICAL_SHA = "74a45a37f4b05c474564993ff15f5548875f3e767abc19a0d2d30f195e1754c5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def check_sums(root, name="SHA256SUMS"):
    root = Path(root).resolve()
    count = 0
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        p = root / relative
        require(not p.is_symlink() and root in p.resolve().parents, "Unsafe checksum path: " + relative)
        require(sha(p) == expected, "SHA mismatch: " + relative)
        count += 1
    require(count > 0, "Empty checksum manifest")
    return count


def image_key(name):
    # Historical key is retained for collision checks only; never a new video ID.
    name = str(name).replace("\\", "/").lower().rsplit("/", 1)[-1]
    return re.sub(r"\.rf\.[0-9a-f]{20,64}(?=\.[^.]+$)", "", name)


def validate_metadata(cocos, included, held, assignments, inventory):
    """Pure validation, also exercised using synthetic fixtures in the unit tests."""
    originals, annotations = {}, collections.defaultdict(list)
    for split, coco in cocos.items():
        categories = {int(c["id"]): c["name"] for c in coco["categories"]}
        require(all(categories.get(i + 1) == c for i, c in enumerate(CLASSES)), "Class ID/name mismatch")
        seen_ann = set()
        for im in coco["images"]:
            uid = split + ":" + str(im["id"])
            require(uid not in originals, "Duplicate raw UID: " + uid)
            require(isinstance(im["id"], int) and im["id"] >= 0, "Invalid raw image ID")
            require(Path(im["file_name"]).name == im["file_name"], "Unsafe raw filename")
            require(int(im["width"]) > 0 and int(im["height"]) > 0, "Invalid image dimensions")
            originals[uid] = im
        for ann in coco["annotations"]:
            require(ann["id"] not in seen_ann, "Duplicate raw annotation ID")
            seen_ann.add(ann["id"])
            uid = split + ":" + str(ann["image_id"])
            require(uid in originals, "Orphan annotation")
            require(ann["category_id"] in (1, 2, 3, 4), "Unexpected annotated category")
            require(int(ann.get("iscrowd", 0)) == 0, "Unexpected crowd annotation")
            box = ann["bbox"]
            require(len(box) == 4 and all(math.isfinite(float(v)) for v in box), "Invalid bbox")
            x, y, w, h = map(float, box)
            im = originals[uid]
            require(w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= im["width"] + 1e-6
                    and y + h <= im["height"] + 1e-6, "Out-of-bounds or empty bbox")
            annotations[uid].append(ann)
    records = {}
    for kept, rows in ((True, included), (False, held)):
        for row in rows:
            uid = row["original_uid"]
            require(uid not in records, "Duplicate included/held UID: " + uid)
            require(uid in originals, "Unknown UID: " + uid)
            require(uid == row["original_split"] + ":" + str(row["original_image_id"]), "UID components differ")
            im = originals[uid]
            require(row["file_name"] == im["file_name"], "Original filename changed")
            require(row["original_image_key"] == image_key(im["file_name"]), "Historical image key changed")
            require(inventory.get(uid) == (row["file_name"], row["content_sha256"]), "Image hash inventory mismatch")
            actual_counts = dict(collections.Counter(CLASSES[a["category_id"] - 1] for a in annotations[uid]))
            require(actual_counts == row["raw_class_boxes"], "Annotation class/count mismatch")
            if kept:
                group = row["group_block_id"]
                require(group in assignments["global_group_assignment"], "Unknown included video group")
                require(row["draft_role"] == assignments["global_group_assignment"][group], "Frozen role mismatch")
            records[uid] = (kept, row)
    require(set(records) == set(originals), "Included/held coverage mismatch")
    blocks = {r["group_block_id"] for r in included}
    require(set(assignments["global_group_assignment"]) == blocks, "Global block coverage mismatch")
    require(set(assignments["global_group_assignment"].values()) == set(ROLES), "Unexpected global role")
    for field in ("content_sha256", "original_image_key"):
        groups_by_value = collections.defaultdict(set)
        for r in included:
            groups_by_value[r[field]].add(r["group_block_id"])
        require(all(len(v) == 1 for v in groups_by_value.values()), "Cross-block collision: " + field)
    for role in ("validation", "test"):
        expected = {g for g in blocks if assignments["global_group_assignment"][g] == role}
        folds = assignments["fixed_evaluation_client_folds"][role]
        require(set(folds) == expected and set(folds.values()) == {0, 1, 2}, "Evaluation-fold coverage mismatch")
    train_groups = {g for g in blocks if assignments["global_group_assignment"][g] == "train"}
    require(set(assignments["training_partitions"]) == set(map(str, SEEDS)), "Unexpected partition seed")
    for seed in SEEDS:
        by_condition = assignments["training_partitions"][str(seed)]
        require(set(by_condition) == set(CONDITIONS), "Unexpected condition")
        for condition in CONDITIONS:
            partition = by_condition[condition]
            require(set(partition) == train_groups and set(partition.values()) == {0, 1, 2}, "Train block/client coverage mismatch")
    return originals, annotations


def load_inputs(frozen, data_root, historical_manifest, verify_pixels=False):
    frozen, data_root = Path(frozen).resolve(), Path(data_root).resolve()
    check_sums(frozen)
    require(sha(frozen / "assignments.json") == ASSIGNMENTS_SHA, "Frozen assignments changed")
    require(sha(historical_manifest) == HISTORICAL_SHA, "Historical image hash manifest changed")
    cocos = {}
    for split, expected in COCO_SHA.items():
        path = data_root / split / "_annotations.coco.json"
        require(sha(path) == expected, "Raw COCO changed: " + split)
        cocos[split] = read(path)
    old = read(historical_manifest)["metadata"]["source_hash_inventory"]["records"]
    inventory = {split + ":" + str(i): (name, digest) for split, rows in old.items() for i, name, digest in rows}
    included, held = jsonl(frozen / "included_images.jsonl"), jsonl(frozen / "held_images.jsonl")
    assignments = read(frozen / "assignments.json")
    originals, annotations = validate_metadata(cocos, included, held, assignments, inventory)
    require(len(originals) == 22516 and len(included) == 20229 and len(held) == 2287, "Population count changed")
    require(len(assignments["global_group_assignment"]) == 285, "Video block count changed")
    counts = dict(collections.Counter(r["draft_role"] for r in included))
    require(counts == {"train": 14160, "validation": 4046, "test": 2023}, "Global role counts changed")
    result = {"included": included, "held": held, "assignments": assignments, "originals": originals,
              "annotations": annotations, "data_root": data_root, "frozen": frozen,
              "historical_manifest": Path(historical_manifest).resolve()}
    verify_images(result, decode=verify_pixels)
    return result


def raw_path(inputs, row):
    parent = inputs["data_root"] / row["original_split"]
    p = parent / row["file_name"]
    require(p.is_file() and p.resolve().parent == parent.resolve(), "Missing/unsafe raw image: " + row["original_uid"])
    return p.resolve()


def verify_images(inputs, decode=False):
    if decode:
        from PIL import Image
    for i, row in enumerate(inputs["included"], 1):
        p = raw_path(inputs, row)
        require(sha(p) == row["content_sha256"], "Raw image SHA changed: " + row["original_uid"])
        if decode:
            with Image.open(p) as im:
                original = inputs["originals"][row["original_uid"]]
                require(im.size == (original["width"], original["height"]), "Raw image dimensions changed")
                if im.format == "JPEG":
                    with p.open("rb") as stream:
                        stream.seek(-2, 2)
                        require(stream.read() == b"\xff\xd9", "JPEG lacks EOI; prevent runtime auto-repair of raw pixels")
                im.verify()
            with Image.open(p) as im:
                require(im.getexif().get(274, 1) == 1, "Nontrivial EXIF orientation needs an explicit geometry policy")
                im.convert("RGB").load()
        if i % 2000 == 0:
            print("[HASH/DECODE] %d/%d" % (i, len(inputs["included"])), flush=True)


def label_text(im, annotations):
    lines = []
    for ann in sorted(annotations, key=lambda a: a["id"]):
        x, y, w, h = map(float, ann["bbox"])
        values = ((x + w / 2) / im["width"], (y + h / 2) / im["height"], w / im["width"], h / im["height"])
        # Twelve significant digits make the inverse pixel error < 1e-6 here.
        lines.append(str(ann["category_id"] - 1) + " " + " ".join(format(v, ".12g") for v in values))
    return "\n".join(lines) + ("\n" if lines else "")


def converted_records(inputs):
    rows = []
    for new_id, row in enumerate(sorted(inputs["included"], key=lambda r: r["original_uid"]), 1):
        r = dict(row)
        r["image_id"] = new_id
        r["view_file_name"] = "aod4_%s_%08d%s" % (r["original_split"], r["original_image_id"], Path(r["file_name"]).suffix.lower())
        rows.append(r)
    require(len({r["view_file_name"] for r in rows}) == len(rows), "UID-derived filename collision")
    return rows


def group_summary(rows):
    boxes = collections.Counter()
    for r in rows:
        boxes.update(r["raw_class_boxes"])
    return {"images": len(rows), "groups": len({r["group_block_id"] for r in rows}),
            "boxes": [boxes[c] for c in CLASSES], "backgrounds": sum(not r["raw_class_boxes"] for r in rows)}


def expected_views(inputs, root):
    root = Path(root).resolve()
    rows = converted_records(inputs)
    assignments = inputs["assignments"]
    views = {}
    for role in ROLES:
        views["pooled/" + role] = [r for r in rows if r["draft_role"] == role]
    for role in ("validation", "test"):
        folds = assignments["fixed_evaluation_client_folds"][role]
        for client in range(3):
            views["evaluation/%s/client_%d" % (role, client)] = [r for r in views["pooled/" + role] if folds[r["group_block_id"]] == client]
    for seed in SEEDS:
        for condition in CONDITIONS:
            partition = assignments["training_partitions"][str(seed)][condition]
            for client in range(3):
                key = "cells/%s_s%d/client_%d/train" % (condition, seed, client)
                views[key] = [r for r in views["pooled/train"] if partition[r["group_block_id"]] == client]
    return rows, views


def yaml_data(root, train, validation, test):
    root = Path(root).resolve()
    return {"path": str(root), "train": str(root / train / "images"),
            "val": str(root / validation / "images"), "test": str(root / test / "images"),
            "nc": 4, "names": CLASSES, "channels": 3}


def metadata_digest(root):
    root = Path(root)
    files = [root / "uid_map.jsonl", root / "train_coco.json", root / "full.yaml", root / "source_binding.json"]
    files += sorted((root / "cells").glob("*/manifest.json"))
    files += sorted((root / "cells").glob("*/client_*/dataset.yaml"))
    return {p.relative_to(root).as_posix(): sha(p) for p in files}


def expected_train_coco(inputs, rows):
    coco = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    for r in rows:
        uid = r["original_uid"]
        if r["draft_role"] != "train":
            continue
        im = dict(inputs["originals"][uid])
        im.update(id=r["image_id"], file_name=r["view_file_name"], _original_uid=uid,
                  original_file_name=r["file_name"], original_split=r["original_split"],
                  original_image_id=r["original_image_id"], group_block_id=r["group_block_id"], _source_group_id=r["group_block_id"])
        coco["images"].append(im)
        for ann in sorted(inputs["annotations"][uid], key=lambda a: a["id"]):
            a = dict(ann)
            a.update(id=len(coco["annotations"]) + 1, image_id=r["image_id"], original_annotation_uid=r["original_split"] + ":" + str(ann["id"]))
            coco["annotations"].append(a)
    return coco


def source_binding(inputs):
    return {"policy": POLICY, "assignments_sha256": ASSIGNMENTS_SHA,
            "raw_coco_sha256": COCO_SHA, "historical_manifest_sha256": HISTORICAL_SHA,
            "historical_manifest": str(inputs["historical_manifest"]),
            "frozen_directory": str(inputs["frozen"]), "raw_root": str(inputs["data_root"]),
            "training_seed_values_not_yet_selected": True, "is_full_aod4": False,
            "reference_is_exact_iid": False, "skew_is_vanilla_dirichlet": False}


def materialize(inputs, root):
    """Create new image-directory views; never edit or copy raw image pixels."""
    root = Path(root).resolve()
    require(not root.exists(), "Dataset output already exists; use a new check directory")
    root.mkdir(parents=True)
    rows, views = expected_views(inputs, root)
    with (root / "uid_map.jsonl").open("w", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    for key, members in views.items():
        images, labels = root / key / "images", root / key / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        for r in members:
            name = r["view_file_name"]
            os.symlink(str(raw_path(inputs, r)), images / name)
            label = labels / (Path(name).stem + ".txt")
            if key.startswith("pooled/"):
                label.write_text(label_text(inputs["originals"][r["original_uid"]], inputs["annotations"][r["original_uid"]]), encoding="utf-8")
            else:
                # Labels are derived, so hardlinks avoid hundreds of thousands of copies.
                os.link(root / "pooled" / r["draft_role"] / "labels" / label.name, label)
    save(root / "train_coco.json", expected_train_coco(inputs, rows))
    save(root / "full.yaml", yaml_data(root, "pooled/train", "pooled/validation", "pooled/test"))
    save(root / "source_binding.json", source_binding(inputs))
    for seed in SEEDS:
        for condition in CONDITIONS:
            cell = root / "cells" / (condition + "_s" + str(seed))
            paths, ids, eval_sizes = [], [], []
            for client in range(3):
                prefix = cell.relative_to(root).as_posix() + "/client_%d" % client
                y = cell / ("client_%d" % client) / "dataset.yaml"
                save(y, yaml_data(root, prefix + "/train", "evaluation/validation/client_%d" % client, "evaluation/test/client_%d" % client))
                paths.append(str(y))
                ids.append([r["image_id"] for r in views[prefix + "/train"]])
                eval_sizes.append({"val": len(views["evaluation/validation/client_%d" % client]), "test": len(views["evaluation/test/client_%d" % client])})
            save(cell / "manifest.json", {"schema_version": 1, "policy": POLICY, "condition": condition,
                "partition_seed": seed, "assignments_sha256": ASSIGNMENTS_SHA,
                "dataset_root": str(root), "client_yamls": paths, "client_splits": ids,
                "client_sizes": list(map(len, ids)), "client_eval_sizes": eval_sizes,
                "class_names": CLASSES, "full_yaml": str(root / "full.yaml"),
                "split_counts": {role: group_summary(views["pooled/" + role]) for role in ROLES}})
    save(root / "metadata_sha256.json", metadata_digest(root))
    return verify_materialized(inputs, root)


def verify_materialized(inputs, root):
    root = Path(root).resolve()
    require(read(root / "metadata_sha256.json") == metadata_digest(root), "Derived metadata changed")
    rows, views = expected_views(inputs, root)
    require(jsonl(root / "uid_map.jsonl") == rows, "UID map differs from frozen population")
    require(read(root / "train_coco.json") == expected_train_coco(inputs, rows), "Remapped COCO annotations or UID/group identity changed")
    require(read(root / "source_binding.json") == source_binding(inputs), "Source binding changed")
    require(read(root / "full.yaml") == yaml_data(root, "pooled/train", "pooled/validation", "pooled/test"), "Pooled YAML changed")
    label_checks = 0
    for key, members in views.items():
        images, labels = root / key / "images", root / key / "labels"
        require({p.name for p in images.iterdir()} == {r["view_file_name"] for r in members}, "View image membership changed: " + key)
        require({p.name for p in labels.iterdir()} == {Path(r["view_file_name"]).stem + ".txt" for r in members}, "View label membership changed: " + key)
        for r in members:
            p = images / r["view_file_name"]
            require(p.is_symlink() and p.resolve() == raw_path(inputs, r), "Image link target changed")
            label = labels / (p.stem + ".txt")
            expected = label_text(inputs["originals"][r["original_uid"]], inputs["annotations"][r["original_uid"]])
            require(not label.is_symlink() and label.read_text(encoding="utf-8") == expected, "YOLO label differs: " + r["original_uid"])
            label_checks += 1
    manifests = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            path = root / "cells" / (condition + "_s" + str(seed)) / "manifest.json"
            m = read(path)
            require(m["condition"] == condition and m["partition_seed"] == seed and m["policy"] == POLICY, "Manifest identity changed")
            require(m["assignments_sha256"] == ASSIGNMENTS_SHA and m["class_names"] == CLASSES, "Manifest binding changed")
            for client in range(3):
                prefix = path.parent.relative_to(root).as_posix() + "/client_%d" % client
                expected_ids = [r["image_id"] for r in views[prefix + "/train"]]
                require(m["client_splits"][client] == expected_ids and m["client_sizes"][client] == len(expected_ids), "Client UID/ID allocation changed")
                y = path.parent / ("client_%d/dataset.yaml" % client)
                require(m["client_yamls"][client] == str(y), "Client YAML path changed")
                require(read(y) == yaml_data(root, prefix + "/train", "evaluation/validation/client_%d" % client, "evaluation/test/client_%d" % client), "Client YAML changed")
                expected_eval = {"val": len(views["evaluation/validation/client_%d" % client]), "test": len(views["evaluation/test/client_%d" % client])}
                require(m["client_eval_sizes"][client] == expected_eval, "Client evaluation fold changed")
            manifests.append(str(path))
    return {"manifests": manifests, "view_count": len(views), "image_link_and_label_checks": label_checks,
            "included_images": len(rows), "held_images": len(inputs["held"]), "video_blocks": 285,
            "global_split": {role: group_summary(views["pooled/" + role]) for role in ROLES}}


def prepare_data(args):
    """Existing FL data_info interface, with exact video groups and original UIDs."""
    manifest = Path(args.split_file).resolve()
    m = read(manifest)
    root = Path(m["dataset_root"]).resolve()
    require((root.parent / "READY").is_file(), "CPU server acceptance has not passed")
    receipt = read(root.parent / "acceptance_receipt.json")
    require(receipt["status"] == "pass" and receipt["training_performed"] is False, "Invalid acceptance receipt")
    require(receipt["package_loader_sha256"] == sha(Path(__file__)), "Loader changed after acceptance")
    require(m["policy"] == POLICY and m["assignments_sha256"] == ASSIGNMENTS_SHA, "Wrong loader policy")
    require(read(root / "metadata_sha256.json") == metadata_digest(root), "Derived metadata changed after acceptance")
    require(receipt["dataset_metadata_sha256"] == sha(root / "metadata_sha256.json"), "Acceptance metadata binding changed")
    require(m["condition"] in CONDITIONS and m["partition_seed"] in SEEDS, "Unsupported frozen cell")
    require(manifest == root / "cells" / (m["condition"] + "_s" + str(m["partition_seed"])) / "manifest.json", "Manifest is outside its accepted cell")
    require(args.num_clients == 3 and args.num_classes == 4, "Requires three clients/four classes")
    if hasattr(args, "data_root"):
        require(Path(args.data_root).resolve() == Path(read(root / "source_binding.json")["raw_root"]), "CLI raw data root differs from accepted input")
    require(args.partition_seed == m["partition_seed"], "Partition seed differs from frozen manifest")
    legacy_label = "iid" if m["condition"] == CONDITIONS[0] else "dirichlet"
    require(args.partition == legacy_label, "CLI partition alias differs from explicit manifest condition")
    if m["condition"] == CONDITIONS[1]:
        require(float(args.dirichlet_alpha) == 0.1, "Skew requires --dirichlet_alpha 0.1")
    require(float(args.min_bbox_area) == 0 and float(args.min_bbox_side) == 0 and not getattr(args, "drop_empty_images", False), "Box/background policy differs")
    return data_info_from_manifest(manifest)


def data_info_from_manifest(manifest):
    manifest = Path(manifest).resolve()
    m = read(manifest)
    root = Path(m["dataset_root"])
    sizes = m["client_eval_sizes"]
    return {"train_coco": read(root / "train_coco.json"), "client_splits": m["client_splits"],
            "client_yamls": m["client_yamls"], "client_sizes": m["client_sizes"],
            "client_eval_sizes": sizes, "full_yaml": m["full_yaml"], "class_names": CLASSES,
            "num_train_images": 14160, "split_metadata": m, "split_manifest_sha256": sha(manifest),
            "client_mia_excluded_test_files": [[], [], []],
            "client_mia_source_audit": [{"policy": "frozen_video_blocks_disjoint_between_global_roles",
                "raw_test_images": s["test"], "excluded_source_overlap_images": 0,
                "eligible_nonmember_images": s["test"], "member_nonmember_source_group_intersection": 0} for s in sizes]}
