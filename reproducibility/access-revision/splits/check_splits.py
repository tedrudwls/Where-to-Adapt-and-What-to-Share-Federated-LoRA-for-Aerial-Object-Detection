"""Check the frozen portable splits and resolve the runtime directory fields when requested."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def read(rel):
    return json.loads((HERE / rel).read_bytes())


def canonical(doc):
    return h((json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode())


def validate():
    entries = read("manifest_identities.json")
    check(Counter(r["family"] for r in entries) == {"aod4_historical":9, "aod4_video":6, "visdrone":6}, "Split coverage")
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        sha, name = row.split("  ", 1)
        check(h((HERE / name).read_bytes()) == sha, "File digest mismatch: " + name)
    video = HERE / "aod4_video/frozen"
    assignments = read("aod4_video/frozen/assignments.json")
    included, held = ([json.loads(l) for l in (video / fn).read_text().splitlines()] for fn in ("included_images.jsonl","held_images.jsonl"))
    check((len(included), len(held), len({r["original_uid"] for r in included + held})) == (20229, 2287, 22516), "UID coverage")
    inc = sorted(included, key=lambda r:r["original_uid"])
    global_role = assignments["global_group_assignment"]
    for r in inc:
        check(global_role[r["group_block_id"]] == r["draft_role"], "Source role mismatch: "+r["original_uid"])
    vdata = read("visdrone/dataset_manifest.json")
    vs = {r["image_key"]:r for r in vdata["records"] if r["retained"]}
    for entry in entries:
        path = HERE / entry["file"]
        doc = json.loads(path.read_bytes())
        check(h(path.read_bytes()) == entry["portable_sha256"], "Manifest differs: " + str(path))
        family = entry["family"]
        if family == "aod4_video":
            check(canonical(doc) == entry["accepted_normalized_sha256"] and doc["dataset_root"] == ".", "Video scientific fields")
            check(doc["assignments_sha256"] == h((video/"assignments.json").read_bytes()), "Video assignment binding")
            split = assignments["training_partitions"][str(doc["partition_seed"])][doc["condition"]]
            for c in range(3):
                ids = [i for i,r in enumerate(inc,1) if r["draft_role"] == "train" and split[r["group_block_id"]] == c]
                check(ids == doc["client_splits"][c], "Video train IDs")
                for role, field in (("validation","val"),("test","test")):
                    folds = assignments["fixed_evaluation_client_folds"][role]
                    n = sum(r["draft_role"] == role and folds[r["group_block_id"]] == c for r in inc)
                    check(n == doc["client_eval_sizes"][c][field], "Video evaluation folds")
        elif family == "aod4_historical":
            for role in ("train", "val", "test"):
                ids = [i for client in doc["clients"] for i in client["splits"][role]["image_ids"]]
                check(len(ids) == len(set(ids)) == doc["metadata"]["split_counts"][role]["images"], "Historical partition coverage")
        else:
            check(doc["dataset_manifest_sha256"] == h((HERE/"visdrone/dataset_manifest.json").read_bytes()), "VisDrone dataset binding")
            for role, raw in (("train","train"),("val","val"),("test","test-dev")):
                expected = {k for k,r in vs.items() if r["raw_split"] == raw}
                keys = []
                group_clients = {}
                for c in doc["clients"]:
                    part = c["splits"][role]["image_keys"]
                    keys.extend(part)
                    for k in part:
                        g = vs[k]["source_group_id"]
                        check(group_clients.setdefault(g,c["client_id"]) == c["client_id"], "Split VisDrone group: " + k)
                check(set(keys) == expected and len(keys) == len(expected), "VisDrone client partition coverage")
    print("Verified 9 historical AOD-4, 6 video-grouped AOD-4 and 6 VisDrone manifests.")


def render(manifest, data_root, output):
    entries = {r["file"]:r["family"] for r in read("manifest_identities.json")}
    family = entries[manifest]
    doc = read(manifest)
    root = Path(data_root).resolve()
    if family == "aod4_video":
        doc["client_yamls"] = [str(root / value) for value in doc["client_yamls"]]
        doc["full_yaml"] = str(root / doc["full_yaml"])
        doc["dataset_root"] = str(root)
    elif family == "aod4_historical":
        doc["metadata"]["data_root"] = str(root)
    else:
        raise ValueError("VisDrone manifests already contain relative identifiers and need no rewriting.")
    with Path(output).open("x") as f:
        json.dump(doc,f,indent=2,ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", nargs=3, metavar=("MANIFEST", "DATASET_ROOT", "OUTPUT"))
    args = parser.parse_args()
    validate()
    if args.render:
        render(*args.render)
