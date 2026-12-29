"""Pin source equivalence and exact diffs without dumping complete source files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default="97a1c8b14f26f387214c8cfb8fc7e890390b93b4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    upstream = git("rev-parse", args.upstream + "^{commit}").decode().strip()
    prefixes = ["csrc/attention/cuda/sm120/", "csrc/attention/cuda/sm89/",
                "csrc/attention/cuda/sm90/", "anemoi/layers/attention/mpa/"]
    paths = git("ls-files", "--", *prefixes).decode().splitlines()
    records = []
    for name in paths:
        path = ROOT / name
        current = path.read_bytes()
        exists = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{upstream}:{name}"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        previous = git("show", f"{upstream}:{name}") if exists else None
        record = dict(path=name, current_sha256=hashlib.sha256(current).hexdigest(),
                      upstream_sha256=hashlib.sha256(previous).hexdigest() if exists else None,
                      unchanged_from_upstream=current == previous)
        if exists and current != previous:
            record["diff_numstat"] = git("diff", "--numstat", upstream, "--", name).decode().strip()
        records.append(record)
    report = dict(upstream=upstream, head=git("rev-parse", "HEAD").decode().strip(),
                  worktree_status=git("status", "--porcelain").decode().splitlines(),
                  files=records, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope="source identity only; loaded binary provenance is measured separately")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(files=len(records), unchanged=sum(r["unchanged_from_upstream"] for r in records))))


if __name__ == "__main__":
    main()
