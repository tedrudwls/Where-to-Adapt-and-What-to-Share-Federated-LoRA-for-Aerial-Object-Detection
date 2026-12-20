"""Construct the exact tagged Git commit from the verified runner ZIP and a pinned parent."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import zipfile

ARCHIVE_SHA = "71539304a4c1aaaee8d3018fcfc0d292fe945288d1ca17315b8a78bb4e240d59"
LEDGER_SHA = "5331e7ee189c1ebef4cb119883b366b0600d7e09746f1f67cc57ecf77f04c697"
PREFIX = "reproducibility/access-revision/"
TAG = "access-revision-v1.0.0"
URL = "https://github.com/tedrudwls/Where-to-Adapt-and-What-to-Share-Federated-LoRA-for-Aerial-Object-Detection.git"


def pinned_source(repo, archive, parent):
    def git(*args, data=None, env=None):
        return subprocess.run(["git", "-C", str(repo), *args], input=data, check=True,
                              capture_output=True, env=env).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", parent) or git("rev-parse", "HEAD").decode() != parent:
        raise ValueError("Preparation checkout differs from the pinned commit")
    if git("ls-tree", parent, "--", PREFIX.rstrip("/")):
        raise ValueError("The package path is already present in the preparation tree")
    with archive.open("rb") as fp, tempfile.TemporaryDirectory() as scratch:
        h = hashlib.sha256()
        for block in iter(lambda: fp.read(1024*1024), b""):
            h.update(block)
        if h.hexdigest() != ARCHIVE_SHA:
            raise ValueError("Runner ZIP differs from the accepted archive")
        fp.seek(0)
        with zipfile.ZipFile(fp) as z:
            ledger_name = PREFIX + "SHA256SUMS"
            ledger = z.read(ledger_name)
            if hashlib.sha256(ledger).hexdigest() != LEDGER_SHA:
                raise ValueError("Runner ledger differs")
            want = {ledger_name: LEDGER_SHA}
            for line in ledger.decode().splitlines():
                sha, name = line.split("  ", 1)
                full = PREFIX + name
                if (str(PurePosixPath(name)) != name or PurePosixPath(name).is_absolute()
                        or ".." in PurePosixPath(name).parts or full in want
                        or not re.fullmatch(r"[0-9a-f]{64}", sha)):
                    raise ValueError("Invalid runner ledger entry")
                want[full] = sha
            if len(want) != 188 or sorted(z.namelist()) != sorted(want):
                raise ValueError("Unexpected runner package file set")
            index_env = dict(os.environ, GIT_INDEX_FILE=os.path.join(scratch, "index"))
            git("read-tree", parent, env=index_env)
            entries = bytearray()
            for name, sha in want.items():
                content = z.read(name)
                if hashlib.sha256(content).hexdigest() != sha or z.getinfo(name).external_attr >> 16 != 0o100644:
                    raise ValueError("Unexpected runner file " + name)
                blob = git("hash-object", "-w", "--stdin", data=content)
                entries.extend(b"100644 " + blob + b"\t" + name.encode() + b"\0")
            git("update-index", "-z", "--index-info", data=bytes(entries), env=index_env)
            tree = git("write-tree", env=index_env).decode()
    stamp = "1797724800 +0000"
    identity = "Reproducibility Release <noreply@github.com>"
    commit = ("tree " + tree + "\nparent " + parent + "\nauthor " + identity + " " + stamp +
              "\ncommitter " + identity + " " + stamp +
              "\n\nRelease the verified IEEE Access revision package\n")
    return git("hash-object", "-t", "commit", "-w", "--stdin", data=commit.encode()).decode()


def publish_tag(repo, commit):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    ref = "refs/tags/" + TAG
    def remote(*args):
        return subprocess.check_output(["git", "-C", str(repo), "-c", "credential.helper=", *args], env=env, text=True).strip()
    def resolve():
        rows = dict(reversed(line.split("\t")) for line in remote("ls-remote", URL, ref, ref+"^{}").splitlines())
        return rows.get(ref+"^{}", rows.get(ref))
    with tempfile.TemporaryDirectory() as scratch:
        askpass = Path(scratch)/"askpass"
        askpass.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token ;; *Password*) printf "%s\\n" "$GH_TOKEN" ;; *) exit 1 ;; esac\n')
        askpass.chmod(0o700)
        env["GIT_ASKPASS"] = str(askpass)
        found = resolve()
        if found is None:
            remote("push", "--porcelain", URL, commit+":"+ref)
        elif found != commit:
            raise ValueError("Existing release tag targets a different commit")
        if resolve() != commit:
            raise ValueError("Remote tag verification failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--publish", metavar="EXPECTED_COMMIT")
    args = p.parse_args()
    commit = pinned_source(args.repo, args.zip, args.parent)
    if args.publish:
        if args.publish != commit:
            raise ValueError("Local release commit differs from the approved commit")
        publish_tag(args.repo, commit)
    print(commit, flush=True)


if __name__ == "__main__":
    main()
