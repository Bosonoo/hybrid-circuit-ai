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
    cli.add_argument("mode",nargs="?",default="brief",
                     choices=("source","brief","check","binary","alphabet","extensions","all"))
    mode=cli.parse_args().mode
    t=time.monotonic()
    integrity()
    if mode!="source":
        f=ROOT/"manuscript"/"M"/"figures.json"
        child(["spurwire_exhibits.py","--check",str(f)])
        child(["twowire_confirm.py"])
        child(["sevenwire_verify.py"])
        if mode in ("check","all"):
            verification([],["test_"+p+"wire" for p in
                ("mark","grid","ridge","verge","crest","crown","plane","two","spur","seven")])
        jobs=[]
        if mode in ("binary","all"):
            jobs+=["markwire_check","markwire_extension","gridwire_check",
                   "ridgewire_check","vergewire_check","crestwire_check",
                   "crownwire_check","planewire_check"]
        if mode in ("alphabet","all"):
            jobs.append("twowire_check")
        if mode in ("extensions","all"):
            jobs+=["spurwire_check","sevenwire_pack","sevenwire_verify","sevenwire_check"]
        verification([name+".py"+flag for name in jobs for flag in (""," --reverse")],[])
    print("Verified",mode,"seconds",round(time.monotonic()-t,2),flush=True)


if __name__ == "__main__":
    run()
