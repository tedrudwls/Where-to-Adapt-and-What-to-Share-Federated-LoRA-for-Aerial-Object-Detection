"""Publish the reviewed TAR assets and reproduce one held-out result from anonymous downloads."""
import argparse
import collections
import csv
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

REPO = "tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection"
API = "https://api.github.com/repos/" + REPO
INNER = "reproducibility/access-revision"
LEDGER = "5331e7ee189c1ebef4cb119883b366b0600d7e09746f1f67cc57ecf77f04c697"
CELL = "backbone_ab_r10__group_random_reference__p42__t1042__lora"
METRICS = ("local_AP", "local_AP50", "local_AP75", "worst_client_AP", "common_AP", "common_AP50", "common_AP75")
TOLERANCE_PP = 0.0001
CHUNK = 1024 * 1024
HEADERS = {"User-Agent": "AOD4-public-release-verifier/1", "Accept": "application/vnd.github+json",
           "X-GitHub-Api-Version": "2022-11-28"}
# This opener never uses cookies, netrc or a GitHub token. TLS remains verified.
class AnonymousRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        github_url(newurl)
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None:
            for name in ("Authorization", "Cookie", "Proxy-Authorization"):
                result.remove_header(name)
        return result


def require(ok, message):
    if not ok:
        raise ValueError(message)


def github_url(url):
    p = urllib.parse.urlsplit(url)
    require(p.scheme == "https" and not p.username and not p.password and p.port in (None, 443)
            and (p.hostname in ("github.com", "api.github.com", "codeload.github.com") or
                 (p.hostname or "").endswith(".githubusercontent.com")), "Unexpected download origin")
    return url


def notice(s):
    print(s, flush=True)


def sha_stream(fp):
    h = hashlib.sha256()
    for b in iter(lambda: fp.read(CHUNK), b""):
        h.update(b)
    return h.hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return sha_stream(stream)


def json_file(path, v):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def public_get(url):
    return urllib.request.build_opener(AnonymousRedirect()).open(
        urllib.request.Request(github_url(url), headers={"User-Agent": HEADERS["User-Agent"]}), timeout=180)


def public_json(url, missing=False):
    try:
        with public_get(url) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if missing and exc.code == 404:
            return None
        raise RuntimeError("Anonymous GitHub metadata request failed with HTTP %d" % exc.code) from None


def fetch(url, dest, expected=None, size=None):
    for attempt in range(1, 4):
        try:
            with public_get(url) as response, dest.open("wb") as fp:
                shutil.copyfileobj(response, fp, CHUNK)
            value = digest(dest)
            require(size is None or dest.stat().st_size == size, "Downloaded byte count differs: " + dest.name)
            require(expected is None or value == expected, "Downloaded SHA-256 differs: " + dest.name)
            return value
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if attempt == 3:
                detail = "HTTP " + str(exc.code) if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
                raise RuntimeError("Anonymous download failed: %s (%s)" % (dest.name, detail)) from None
            time.sleep(attempt * 2)


def resolve_tag(tag, commit):
    for delay in (0, 2, 4, 8, 15, 30):
        if delay:
            time.sleep(delay)
        ref = public_json(API + "/git/ref/tags/" + tag + "?verify=" + str(time.time_ns()), missing=True)
        if ref is not None:
            break
    require(ref is not None, "Public tag unavailable at the expected repository")
    require(ref["ref"] == "refs/tags/" + tag, "Unexpected tag ref")
    obj = ref["object"]
    seen = set()
    while obj["type"] == "tag":
        require(obj["sha"] not in seen, "Repeated annotated tag")
        seen.add(obj["sha"])
        obj = public_json(API + "/git/tags/" + obj["sha"])["object"]
    require(obj["type"] == "commit" and obj["sha"] == commit, "Public tag does not resolve to the approved commit")


def materialize_verified(zip_path, output):
    # Only ledger-listed package files are copied from the repository archive.
    with zipfile.ZipFile(zip_path) as z:
        listings = [i for i in z.infolist() if i.filename.endswith("/" + INNER + "/SHA256SUMS")
                    and len(PurePosixPath(i.filename).parts) == 4]
        require(len(listings) == 1, "Cannot identify release source tree")
        entry = listings[0]
        ledger = z.read(entry)
        require(hashlib.sha256(ledger).hexdigest() == LEDGER, "Reviewed execution package differs")
        prefix = entry.filename[:-len("SHA256SUMS")]
        want = {}
        for line in ledger.decode().splitlines():
            h, name = line.split("  ", 1)
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts and str(p) == name and name not in want,
                    "Unsafe source entry")
            want[name] = h
        require(len(want) == 187, "Incomplete source ledger")
        want["SHA256SUMS"] = LEDGER
        source_names = [i.filename[len(prefix):] for i in z.infolist() if not i.is_dir() and i.filename.startswith(prefix)]
        require(len(source_names) == len(set(source_names)) and set(source_names) == set(want),
                "Tag contains unexpected or missing files inside the reviewed execution package")
        output.mkdir()
        for name, h in want.items():
            data = z.read(prefix + name)
            require(hashlib.sha256(data).hexdigest() == h, "Tagged file differs: " + name)
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        notes_path = entry.filename.split("/", 1)[0] + "/tools/access_revision_release/RELEASE_NOTES.md"
        require(z.namelist().count(notes_path) == 1, "Tagged release notes missing")
        notes = z.read(notes_path).decode("utf-8").strip()
        require(0 < len(notes) < 120000 and "<!-- access-revision" not in notes, "Invalid tagged release notes")
        return notes


def catalog(package):
    with (package / "artifacts/candidate_assets.csv").open() as fp:
        assets = list(csv.DictReader(fp))
    require(len(assets) == len({r["candidate_asset"] for r in assets}) == 11, "Expected eleven distinct TARs")
    members = collections.defaultdict(dict)
    with (package / "artifacts/checkpoints.csv").open() as fp:
        candidates = [r for r in csv.DictReader(fp) if r["candidate_asset"]]
    for r in candidates:
        key, member = r["candidate_asset"], r["candidate_member"]
        require(member not in members[key], "Duplicate checkpoint in index")
        members[key][member] = r
    require(len(candidates) == 205 and set(members) == {a["candidate_asset"] for a in assets},
            "Checkpoint index coverage differs")
    for a in assets:
        n = a["candidate_asset"]
        require(re.fullmatch(r"[a-zA-Z0-9.-]+\.tar", n) and len(members[n]) == int(a["member_count"]),
                "Invalid candidate asset entry")
    return {r["candidate_asset"]: r for r in assets}, members


def credential():
    token = os.environ.pop("GH_TOKEN", "") or os.environ.pop("GITHUB_TOKEN", "")
    if not token and shutil.which("gh"):
        p = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"], capture_output=True, text=True)
        if p.returncode == 0:
            token = p.stdout.strip()
    require(bool(token), "Publishing requires a GitHub credential with repository Contents write access. "
            "Sign in with gh auth login --hostname github.com, or supply GH_TOKEN, then rerun.")
    require("\n" not in token and "\r" not in token, "Malformed GitHub token")
    return token


def auth_call(token, method, endpoint, body=None, upload=None, file_digest=None, file_size=None, binary_hash=False):
    # No authenticated redirects. Direct requests only to GitHub's API/upload hosts.
    host = "uploads.github.com" if upload else "api.github.com"
    conn = http.client.HTTPSConnection(host, timeout=600, blocksize=CHUNK)
    headers = dict(HEADERS, Authorization="Bearer " + token)
    if binary_hash:
        headers["Accept"] = "application/octet-stream"
    path = "/repos/" + REPO + endpoint
    try:
        if upload:
            headers.update({"Content-Type": "application/x-tar", "Content-Length": str(file_size)})
            with upload.open("rb") as stream:
                require(os.fstat(stream.fileno()).st_size == file_size and sha_stream(stream) == file_digest,
                        "Local file changed before upload: " + upload.name)
                stream.seek(0)
                conn.request(method, path, stream, headers)
        else:
            data = None if body is None else json.dumps(body).encode()
            if data is not None:
                headers["Content-Type"] = "application/json"
            conn.request(method, path, data, headers)
        r = conn.getresponse()
        if binary_hash and r.status in (301, 302, 303, 307, 308):
            # GitHub signed download URL. The anonymous opener sends no credential.
            with public_get(github_url(r.getheader("Location"))) as response:
                return sha_stream(response)
        require(200 <= r.status < 300, "GitHub %s %s failed with HTTP %d" % (method, endpoint, r.status))
        if binary_hash:
            return sha_stream(r)
        raw = r.read()
        return json.loads(raw) if raw else None
    finally:
        conn.close()


def all_pages(token, endpoint):
    items = []
    for page in range(1, 1001):
        rows = auth_call(token, "GET", endpoint + "?per_page=100&page=%d" % page)
        items.extend(rows)
        if len(rows) < 100:
            return items
    raise ValueError("Excessive GitHub pagination")


def released_assets(release, want):
    rows = release["assets"]
    by_name = {r["name"]: r for r in rows}
    require(len(by_name) == len(rows) and set(by_name) == set(want), "Published asset set differs from the eleven TARs")
    for name, a in want.items():
        actual = by_name[name]
        require(actual["state"] == "uploaded" and actual["size"] == int(a["candidate_bytes"]) and
                (not actual.get("digest") or actual["digest"] == "sha256:" + a["candidate_sha256"]),
                "Published asset identity differs: " + name)
    return by_name


def publish(tag, commit, folder, assets, verify_only, notes):
    lookup = API + "/releases/tags/" + tag
    public = public_json(lookup, missing=True)
    if public:
        require(public["tag_name"] == tag and not public["draft"], "Wrong public tag or draft state")
        released_assets(public, assets)
        return public
    require(not verify_only, "Public release unavailable; verify-only cannot publish")
    token = credential()
    for name, a in assets.items():
        f = folder / name
        require(f.is_file() and not f.is_symlink() and f.stat().st_size == int(a["candidate_bytes"])
                and digest(f) == a["candidate_sha256"], "Unexpected or missing local TAR: " + str(f))
    marker = "<!-- access-revision %s %s %s -->" % (tag, commit, LEDGER)
    body = notes + "\n\n" + marker
    drafts = [r for r in all_pages(token, "/releases") if r["tag_name"] == tag]
    if drafts:
        require(len(drafts) == 1 and drafts[0]["draft"] and marker in (drafts[0]["body"] or ""),
                "Existing release is not this publisher's draft")
        draft = drafts[0]
    else:
        draft = auth_call(token, "POST", "/releases", {"tag_name":tag, "target_commitish":commit,
                           "name":"IEEE Access revision reproducibility package", "draft":True, "body":body})
    rid = int(draft["id"])
    notice("Draft release ID %d" % rid)
    endpoint = "/releases/%d/assets" % rid
    existing_rows = all_pages(token, endpoint)
    existing = {r["name"]: r for r in existing_rows}
    require(len(existing) == len(existing_rows) and set(existing) <= set(assets), "Unexpected existing draft assets")
    for name, a in assets.items():
        sha, size = a["candidate_sha256"], int(a["candidate_bytes"])
        r = existing.get(name)
        if r and r["state"] == "starter" and r["size"] == 0:
            # GitHub leaves an empty placeholder on failed uploads. Only clear the empty uncommitted
            # placeholder in our explicitly bound draft. Completed releases/assets are never deleted.
            auth_call(token, "DELETE", "/releases/assets/%d" % int(r["id"]))
            r = None
        if r is None:
            notice("Uploading " + name)
            r = auth_call(token, "POST", endpoint + "?" + urllib.parse.urlencode({"name":name}),
                          upload=folder/name, file_digest=sha, file_size=size)
        require(r["name"] == name and r["state"] == "uploaded" and r["size"] == size, "Incomplete draft asset: " + name)
        observed = r.get("digest") or ("sha256:" + auth_call(token, "GET", "/releases/assets/%d" % int(r["id"]), binary_hash=True))
        require(observed == "sha256:" + sha, "Remote draft asset digest differs: " + name)
        notice("Verified draft asset " + name)
    resolve_tag(tag, commit)
    draft_now = auth_call(token, "GET", "/releases/%d" % rid)
    require(draft_now["draft"] and marker in (draft_now["body"] or ""), "Draft changed before publication")
    released_assets(draft_now, assets)
    auth_call(token, "PATCH", "/releases/%d" % rid, {"draft":False, "make_latest":"false"})
    del token
    for delay in (0, 2, 4, 8, 15, 30):
        if delay:
            time.sleep(delay)
        public = public_json(lookup + "?published=" + str(time.time_ns()), missing=True)
        if public:
            require(public["id"] == rid and public["tag_name"] == tag and not public["draft"], "Unexpected public release")
            released_assets(public, assets)
            return public
    raise RuntimeError("Release published but anonymous metadata is not yet visible; rerun --verify-only")


def verify_members(tar_path, expected, saved_weight, target_member):
    seen = set()
    with tarfile.open(tar_path, "r:") as tar:
        for member in tar:
            name = member.name
            require(member.isfile() and name not in seen and name in expected, "Unexpected TAR member: " + name)
            r = expected[name]
            require(member.size == int(r["candidate_bytes"]), "Checkpoint byte count differs: " + name)
            with tar.extractfile(member) as src:
                if name == target_member:
                    with saved_weight.open("xb") as dst:
                        shutil.copyfileobj(src, dst, CHUNK)
                    value = digest(saved_weight)
                else:
                    value = sha_stream(src)
            require(value == r["candidate_sha256"], "Checkpoint member SHA differs: " + name)
            seen.add(name)
    require(seen == set(expected), "Missing indexed TAR members")
    return len(seen)


def full_replay(args, package, weight, chosen, attempt):
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(args.device_index), "--query-gpu=uuid",
                                   "--format=csv,noheader"], text=True).strip()
    require(re.fullmatch(r"GPU-[0-9a-fA-F-]+", gpu), "Unexpected GPU UUID")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", YOLO_AUTOINSTALL="False",
               PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", MPLCONFIGDIR=str(attempt/"mpl"))
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    out = attempt / "public_backbone_test"
    cmd = [str(args.project/".venv/bin/python3"), "-B", str(package/"runners/evaluate_grouped.py"), "test",
           "--run", CELL, "--checkpoint", str(weight), "--weights", str(args.project/"rtdetr-l.pt"),
           "--data-check", str(args.review_evidence/"aod4_video_loader_check.f1OYTm"), "--output", str(out)]
    with (attempt/"backbone_test.log").open("w") as stream:
        notice("Evaluating the downloaded Backbone checkpoint on 2,023 held-out images; log=" + str(stream.name))
        subprocess.run(cmd, env=env, cwd=attempt, stdout=stream, stderr=subprocess.STDOUT, check=True)
    score = json.loads((out/"evaluation.json").read_text())
    with (package/"representative/results/accepted_individual.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["exp_name"] == CELL]
    return compare_replay(score, rows, chosen)


def compare_replay(score, rows, chosen):
    require(len(rows) == 1 and score["status"] == "pass" and score["action"] == "test" and score["run"] == CELL
            and score["test_metrics_computed"] is True and score["checkpoint_from_catalog"] is True
            and score["metric_scale"] == "raw_fraction_0_to_1" and score["restoration"]["model_count"] == 3
            and score["restoration"]["all_restored_tensors_exactly_match_checkpoint"] is True
            and score["model_state_before"] == score["model_state_after"] and
            [r["client_id"] for r in score["forward_counts"]] == [0, 1, 2]
            and score["selected_round"] == int(chosen["selected_at"]) == int(rows[0]["selected_round"])
            and score["checkpoint_sha256"] == chosen["candidate_sha256"], "Held-out replay identity differs")
    expected = {k:float(rows[0][k+"_pct"]) for k in METRICS}
    actual = {k:float(score["summary_fields"][k])*100 for k in METRICS}
    require(all(math.isfinite(v) for v in list(expected.values()) + list(actual.values())), "Nonfinite AP")
    maximum = max(abs(actual[k]-expected[k]) for k in METRICS)
    return {"status":"pass" if maximum <= TOLERANCE_PP else "mismatch", "checkpoint_run":CELL,
            "selected_round":score["selected_round"], "restored_client_count":3, "pooled_test_images":2023,
            "test_fold_images":[679,669,675], "reference_percent":expected, "public_result_percent":actual,
            "maximum_absolute_difference_pp":maximum, "tolerance_pp":TOLERANCE_PP}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="access-revision-v1.0.0")
    parser.add_argument("--commit", required=True, help="Approved full 40-hex tag commit")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--review-evidence", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}", args.commit) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]+",args.tag)
            and ".." not in args.tag and args.device_index >= 0, "Invalid commit/tag/device")
    os.umask(0o077)
    args.work = args.work.resolve()
    args.project = args.project.resolve()
    args.review_evidence = args.review_evidence.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return verify(args)


def verify(args):
    attempt = Path(tempfile.mkdtemp(prefix="attempt-",dir=args.work))
    report = {"status":"running", "repository":REPO, "tag":args.tag, "commit":args.commit,
              "attempt":attempt.name, "training_performed":False, "anonymous_assets":{}}
    stage = "public_tag_and_code"
    try:
        resolve_tag(args.tag, args.commit)
        tagged = attempt/"tagged-source.zip"
        report["tag_zip_sha256"] = fetch("https://codeload.github.com/%s/zip/refs/tags/%s" % (REPO,args.tag), tagged)
        package = attempt/"tagged_package"
        notes = materialize_verified(tagged, package)
        assets, members = catalog(package)
        report["verified_inner_ledger_sha256"] = LEDGER
        cases = [r for m in members.values() for r in m.values() if r["checkpoint_cohort"] == "AOD4_video_new84" and r["checkpoint_run"] == CELL]
        require(len(cases) == 1, "Replay row missing")
        chosen = cases[0]
        stage = "release_publication"
        release = publish(args.tag,args.commit,args.review_evidence/"r204_weight_candidates.K9E39B",assets,args.verify_only,notes)
        rows = released_assets(release, assets)
        report["release_id"] = release["id"]
        report["release_url"] = release["html_url"]
        stage = "anonymous_download"
        weight_dir = attempt/"downloaded_weight"
        weight_dir.mkdir()
        weight = weight_dir/"best_federated.pt"
        for name, a in assets.items():
            canonical = "https://github.com/%s/releases/download/%s/%s" % (REPO,args.tag,name)
            require(rows[name]["browser_download_url"] == canonical, "Unexpected browser download URL")
            notice("Anonymous download and member verification: " + name)
            with tempfile.TemporaryDirectory(dir=attempt) as scratch:
                dest = Path(scratch)/name
                value = fetch(canonical + "?verification=" + str(time.time_ns()),dest,a["candidate_sha256"],int(a["candidate_bytes"]))
                n = verify_members(dest,members[name],weight,chosen["candidate_member"])
            report["anonymous_assets"][name] = {"asset_id":rows[name]["id"],"bytes":int(a["candidate_bytes"]),
                                               "sha256":value,"verified_checkpoint_members":n}
        require(digest(weight) == chosen["candidate_sha256"],"Replay file differs from the anonymously received asset")
        resolve_tag(args.tag,args.commit)
        stage = "held_out_replay"
        report["checkpoint_sha256"] = chosen["candidate_sha256"]
        report["weight_asset"] = chosen["candidate_asset"]
        report["gpu_index"] = args.device_index
        report["replay"] = full_replay(args, package, weight, chosen, attempt)
        require(report["replay"]["status"] == "pass", "Held-out metrics exceed the declared tolerance")
        report.update(status="pass", public_download_authenticated=False, verified_checkpoint_members=205,
                      full_training_runs_launched=0)
    except Exception as exc:
        report.update(status="fail", failed_stage=stage, error=str(exc))
        notice("Verification stopped at %s: %s" % (stage,exc))
    finally:
        path = attempt/"public_release_verification.json"
        json_file(path, report)
        path.with_suffix(".json.sha256").write_text(digest(path)+"  "+path.name+"\n")
        for n in (path.name,path.name+".sha256"):
            tmp = args.work/(n+".next")
            shutil.copyfile(attempt/n,tmp)
            tmp.replace(args.work/n)
        notice("Receipt: " + str(args.work/path.name))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
