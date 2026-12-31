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
    cli.add_argument("mode", choices=("source", "geometry", "search", "check", "all"), nargs="?", default="check")
    args = cli.parse_args()
    clock = time.monotonic()
    integrity()
    if args.mode != "source":
        child(["cubelabel_verify.py"])
        child(["oneanchor_verify.py"])
        child(["fouranchor.py"])
    if args.mode == "search":
        child(["fouranchor_search.py", "--elapsed", str(1+int(time.monotonic()-clock))])
    if args.mode in ("check", "all"):
        for group in ("cubelabel", "oneanchor", "inkruler"):
            child(["test_"+group+".py"])
        child(["oneanchor_replay.py"])
        child(["inkruler_verify.py"])
        child(["cube_report.py","--check","../manuscript/T/figures.json"])
        for name in ("twoinks", "splitink"):
            child(["cubelabel_apply.py", name])
    if args.mode == "all":
        for plans in (
                ["cubelabel.py", "cubelabel_four.py", "cubelabel_apply.py twoinks", "cubelabel_apply.py splitink"],
                ["oneanchor_atlas.py", "oneanchor_joint.py", "oneanchor_replay.py"],
                ["inkruler_run.py", "inkruler_verify.py"]):
            for line in plans:
                for flags in ([], ["--reverse"]):
                    if flags and line == "oneanchor_replay.py":
                        continue
                    spent = 1 + int(time.monotonic() - clock)
                    if spent >= 7200:
                        raise RuntimeError("Time cap")
                    child(line.split()+flags+["--elapsed", str(spent)])
    print("Verified", args.mode, "seconds", round(time.monotonic()-clock, 2), flush=True)


if __name__ == "__main__":
    run()
