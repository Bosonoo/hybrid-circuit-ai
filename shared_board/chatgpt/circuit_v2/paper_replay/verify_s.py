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
    subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", "-u", *cmd],
                   cwd=HERE, env=env, check=True)


def run():
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use isolated Python with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("source", "brief", "check", "all"), default="check", nargs="?")
    mode = cli.parse_args().mode
    start = time.monotonic()
    integrity()
    if mode != "source":
        child(["margin_tables.py", "--check", "../manuscript/S/figures.json"])
    if mode in ("check", "all"):
        child(["test_scorefloor.py"])
        child(["test_scorefloor_size.py"])
    if mode == "all":
        begin = time.monotonic()
        for command in (["scorefloor.py"], ["scorefloor.py", "--reverse"], ["scorefloor_verify.py"]):
            child(command + ["--elapsed", str(1+int(time.monotonic()-begin))])
    print("Verified", mode, "in", round(time.monotonic()-start, 2), "seconds", flush=True)


if __name__ == "__main__":
    run()
