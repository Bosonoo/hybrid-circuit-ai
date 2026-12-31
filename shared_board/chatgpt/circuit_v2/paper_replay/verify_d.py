"""Offline reproduction driver. Run with -I -B. Contains no network calls."""
from hashlib import sha1, sha256
from pathlib import Path
import argparse
import json
import os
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


def verification(jobs, tests):
    if tests:
        child(["-c", "import sys,os,unittest; sys.path.insert(0,os.getcwd()); unittest.main(module=None)",
               *tests])
    for job in jobs:
        child(job.split())


def run():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",nargs="?",default="check",
                     choices=("source","brief","check","all"))
    mode=cli.parse_args().mode
    t=time.monotonic()
    integrity()
    if mode!="source":
        verification(["tiltsum_exhibits.py --check ../manuscript/D/figures.json",
                      "tiltshadow.py"], ["test_tiltcut","test_tiltshadow","test_tiltmass","test_tiltpair","test_tiltsplit",
                                   "test_tiltfork","test_tiltedge","test_tiltsum"])
        if mode in ("check","all"):
            verification(["tiltcut_check.py","tiltcut_check.py --reverse",
                          "tiltshadow.py --reverse","tiltmass.py","tiltmass.py --reverse",
                          "tiltpair.py","tiltpair.py --reverse",
                          "tiltsplit.py","tiltsplit.py --reverse",
                          "tiltfork.py","tiltfork.py --reverse",
                          "tiltedge.py","tiltedge.py --reverse",
                          "tiltsum.py","tiltsum.py --reverse"],[])
    print("Verified",mode,"seconds",round(time.monotonic()-t,2),flush=True)


if __name__ == "__main__":
    run()
