"""Independent train/validation pixels, labels and cache paths for FAIR only."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_loader(directory):
    spec = importlib.util.spec_from_file_location("fair_private_view_accepted_loader", Path(directory) / "loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create(workspace, base_protocol, rows, accepted_loader):
    workspace = Path(workspace).resolve()
    accepted = Path(base_protocol["accepted_dataset_directory"]).resolve()
    root = workspace / "dataset"
    require(not root.exists(), "Private FAIR dataset already exists; do not overwrite")
    loader = load_loader(accepted_loader)
    uids = loader.jsonl(accepted / "uid_map.jsonl")
    uids = [row for row in uids if row["draft_role"] in ("train", "validation")]
    require(len(uids) == 18206, "Expected14160train+4046validation images")
    raw_root = Path(read(accepted / "source_binding.json")["raw_root"])
    source_metadata = {str(accepted / name): sha(accepted / name)
                       for name in ("uid_map.jsonl", "train_coco.json", "source_binding.json", "metadata_sha256.json")}
    for name in ("train", "val", "test"):
        path = raw_root / name / "_annotations.coco.json"
        require(sha(path) == loader.COCO_SHA[name], "Original annotation metadata changed")
        source_metadata[str(path)] = loader.COCO_SHA[name]
    cocos = {name: read(raw_root / name / "_annotations.coco.json") for name in ("train", "val", "test")}
    images, annotations = {}, collections.defaultdict(list)
    for split, coco in cocos.items():
        for im in coco["images"]:
            images[split + ":" + str(im["id"])] = im
        for ann in coco["annotations"]:
            annotations[split + ":" + str(ann["image_id"])].append(ann)
    need = sum((raw_root / row["original_split"] / row["file_name"]).stat().st_size for row in uids)
    require(shutil.disk_usage(workspace).free >= need + 1024 ** 3, "Not enough disk for independent train/validation pixel copies")
    root.mkdir()
    pool = root / "pool"
    (pool / "images").mkdir(parents=True)
    (pool / "labels").mkdir()
    assets = {}
    for number, row in enumerate(uids, 1):
        name = row["view_file_name"]
        require(Path(name).name == name, "Unsafe UID view filename")
        source = raw_root / row["original_split"] / row["file_name"]
        require(sha(source) == row["content_sha256"], "Raw image SHA differs: " + row["original_uid"])
        target = pool / "images" / name
        shutil.copyfile(source, target)
        require(not target.is_symlink() and sha(target) == row["content_sha256"], "Independent pixel copy differs")
        label = pool / "labels" / (Path(name).stem + ".txt")
        content = loader.label_text(images[row["original_uid"]], annotations[row["original_uid"]])
        label.write_text(content)
        original_label = accepted / "pooled" / row["draft_role"] / "labels" / label.name
        require(original_label.read_text() == content, "Accepted label differs from original annotations")
        assets[row["image_id"]] = {"image": str(target), "label": str(label),
            "image_sha256": row["content_sha256"], "label_sha256": sha(label),
            "source_image": str(source), "source_label": str(original_label),
            "original_uid": row["original_uid"], "role": row["draft_role"]}
        if number % 2000 == 0:
            print("[PRIVATE DATA] copied/hash-checked %d/%d train/validation pairs" % (number, len(uids)), flush=True)

    links, metadata = [], {}
    def view(destination, ids):
        image_dir, label_dir = destination / "images", destination / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        for identity in ids:
            asset = assets[identity]
            for key, directory in (("image", image_dir), ("label", label_dir)):
                source = Path(asset[key])
                target = directory / source.name
                # Hardlinks stay wholly within this new FAIR workspace.
                os.link(source, target)
                links.append({"path": str(target), "pool": str(source)})
        return image_dir
    by_name = {Path(asset["image"]).name: identity for identity, asset in assets.items()}
    validation_paths = []
    for client in range(3):
        accepted_images = accepted / "evaluation/validation" / ("client_%d" % client) / "images"
        ids = [by_name[p.name] for p in sorted(accepted_images.iterdir())]
        require(all(assets[i]["role"] == "validation" for i in ids), "Wrong evaluation role")
        validation_paths.append(view(root / "validation" / ("client_%d" % client), ids))
    train_ids = [i for i, asset in assets.items() if asset["role"] == "train"]
    full_train = view(root / "pooled_train", train_ids)
    full_val = view(root / "pooled_validation", [i for i, a in assets.items() if a["role"] == "validation"])
    empty_test = root / "unused_test/images"
    empty_test.mkdir(parents=True)
    classes = ["airplane", "bird", "drone", "helicopter"]
    def yaml(path, train, validation):
        write(path, {"path": str(root), "train": str(train), "val": str(validation),
                     "test": str(empty_test), "nc": 4, "names": classes, "channels": 3})
        metadata[str(path)] = sha(path)
    full_yaml = root / "full.yaml"
    yaml(full_yaml, full_train, full_val)
    cells = {}
    for row in rows:
        key = row["manifest"]
        if key in cells:
            continue
        manifest = read(key)
        paths = []
        for client, ids in enumerate(manifest["client_splits"]):
            require(len(ids) == manifest["client_sizes"][client]
                    and all(assets[i]["role"] == "train" for i in ids), "Wrong private train population")
            destination = root / "cells" / Path(key).parent.name / ("client_%d" % client)
            training = view(destination / "train", ids)
            path = destination / "dataset.yaml"
            yaml(path, training, validation_paths[client])
            paths.append(str(path))
        cells[key] = {"client_yamls": paths, "full_yaml": str(full_yaml), "manifest_sha256": sha(key)}
    index = {"schema_version": 1, "workspace": str(workspace), "dataset_root": str(root),
             "accepted_dataset_root": str(accepted), "cells": cells, "assets": list(assets.values()),
             "links": links, "metadata_sha256": metadata, "copied_images": len(assets),
             "copied_test_images": 0, "source_cache_constructor_invoked": False,
             "copy_pixel_bytes": need, "identity_policy": "same_UIDs_groups_assignments_labels_only_runtime_paths_relocated"}
    index["source_metadata_sha256"] = source_metadata
    index_path = workspace / "evidence/private_data_views.json"
    write(index_path, index)
    verify(index_path)
    return index_path


def verify(index_path):
    index = read(index_path)
    root = Path(index["dataset_root"]).resolve()
    expected_members = collections.defaultdict(set)
    for asset in index["assets"]:
        for key in ("image", "label"):
            path = Path(asset[key])
            expected_members[path.parent].add(path.name)
            require(not path.is_symlink() and root in path.resolve().parents
                    and sha(path) == asset[key + "_sha256"], "Private pixels/labels changed")
            require(sha(asset["source_" + key]) == asset[key + "_sha256"], "Original source pixels/labels changed")
    for link in index["links"]:
        path, pool = Path(link["path"]), Path(link["pool"])
        expected_members[path.parent].add(path.name)
        require(not path.is_symlink() and root in path.resolve().parents
                and os.path.samefile(path, pool), "Private view escaped or changed")
    for directory, names in expected_members.items():
        require({path.name for path in directory.iterdir()} == names,
                "Private image/label directory membership changed")
    unused_test = root / "unused_test/images"
    if unused_test.exists():
        require(not any(unused_test.iterdir()), "Private unused test placeholder gained images")
    for name, digest in index["metadata_sha256"].items():
        require(sha(name) == digest, "Private dataset YAML changed")
    for name, cell in index["cells"].items():
        require(sha(name) == cell["manifest_sha256"], "Original split manifest changed")
    for name, digest in index.get("source_metadata_sha256", {}).items():
        require(sha(name) == digest, "Original annotation/source metadata changed")
    return {"status": "pass", "private_images": len(index["assets"]), "test_images_copied": 0}


def prepare_data(args, index_path, accepted_loader):
    index = read(index_path)
    loader = load_loader(accepted_loader)
    data = loader.prepare_data(args)
    key = str(Path(args.split_file).resolve())
    require(key in index["cells"], "No private view for requested frozen manifest")
    cell = index["cells"][key]
    require(sha(key) == cell["manifest_sha256"], "Frozen manifest changed")
    data["client_yamls"] = cell["client_yamls"]
    data["full_yaml"] = cell["full_yaml"]
    return data
