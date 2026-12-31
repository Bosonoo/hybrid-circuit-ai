"""Offline reproduction driver. Run with -I -B. Contains no network calls."""
from hashlib import sha1, sha256
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "study"


def integrity():
    paths = json.loads((ROOT / "source_manifest.json").read_bytes())
    for rel, row in paths["source"].items():
        original = HERE / rel
        p = original.resolve(strict=True)
        if p != original or not p.is_relative_to(HERE):
            raise ValueError("redirected file")
        raw = p.read_bytes()
        assert row["sha256"] == sha256(raw).hexdigest(), rel
        assert row["git_blob"] == sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest(), rel
    assert {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file()
            and "__pycache__" not in p.parts} == set(paths["source"])
    print("Source OK", paths["revision"], len(paths["source"]), "files", flush=True)


def child(cmd):
    print("\nRunning", " ".join(cmd if cmd[0] != "-c" else ["unit tests"]), flush=True)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-u", *cmd],
                   cwd=HERE, env=env, check=True)


def run():
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use isolated Python with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", choices=("source", "brief", "check", "all"), default="check")
    args = cli.parse_args()
    start = time.monotonic()
    integrity()
    if args.mode != "source":
        child(["inkrelay_count.py"])
        child(["replyseal_audit.py"])
        child(["spurtrack_count.py"])
        child(["answer_tables.py", "--check", "../manuscript/P/figures.json"])
    if args.mode in ("check", "all"):
        for name in ("test_inkrelay_bounds", "test_replyseal", "test_replyseal_audit",
                     "footbridge_record", "replyseal"):
            child([name+".py"])
        for name in ("replyseal", "replyseal_audit", "spurtrack_count"):
            child([name+".py", "--reverse"])
    if args.mode == "all":
        for name in ("test_milepost_public", "test_cabshift_public", "test_inkveil_public",
                     "test_footbridge_public", "test_inkrelay", "test_bridgecode",
                     "test_spurtrack", "test_spurtrack_count", "spurtrack_history"):
            child([name+".py"])
    print("Verified", args.mode, "in", round(time.monotonic()-start, 2), "seconds", flush=True)


if __name__ == "__main__":
    run()
