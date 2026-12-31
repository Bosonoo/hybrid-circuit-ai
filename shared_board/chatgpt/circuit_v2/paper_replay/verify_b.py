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


def verification(jobs, tests):
    if tests:
        child(["-c", "import sys,os,unittest; sys.path.insert(0,os.getcwd()); unittest.main(module=None)",
               *tests])
    for job in jobs:
        child(job.split())


def run():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", default="check", choices=("source", "brief", "check", "fit", "audit", "all", "legacy", "extrema", "support"))
    cli.add_argument("work", type=Path, nargs="?", help="own empty directory on a local disk outside Git")
    args = cli.parse_args()
    t = time.monotonic()
    integrity()
    if args.mode == "brief":
        verification(BRIEF, [])
    if args.mode in ("check", "all"):
        verification(GRADES, TESTS)
    if args.mode in ("extrema","support"):
        start = time.monotonic()
        for job in EXTREMA if args.mode=="extrema" else SUPPORT:
            used = time.monotonic() - start
            child(job.split()+["--elapsed", str(used)])
        if time.monotonic() - start > 10800:
            raise RuntimeError("Optimization replication exceeded three hours")
    if args.mode in ("fit", "all", "audit", "legacy"):
        if args.work is None:
            cli.error("supply an external scratch directory")
        external = args.work.absolute()
        if external.is_relative_to(ROOT) or ".." in external.parts:
            cli.error("use a separate scratch directory outside the distribution")
        if not external.exists() and args.mode != "audit":
            external.mkdir(exist_ok=False)
        if (external.is_symlink() or not external.is_dir() or
                external.resolve(strict=True) != external):
            cli.error("use an ordinary scratch directory")
        def job_list(parts):
            for part in parts:
                if shutil.disk_usage(external).free < 17*2**30:
                    raise RuntimeError("Keep 17 GiB free")
                child([str(external) if field == "WORK" else field for field in part.split()])
        if args.mode in ("fit", "all"):
            job_list(FIT)
        if args.mode in ("audit", "all"):
            job_list(AUDIT)
        if args.mode == "legacy":
            job_list(LEGACY)
    print("Verified", args.mode, "seconds", round(time.monotonic()-t, 2), flush=True)


TESTS = "test_crossgrid test_factortable test_blockswap test_labeldoor test_transversal test_freedonor test_prefixcost".split()
GROVER = ["test_grover_public.py", "test_ringread_public.py", "test_crossseat_public.py", "crossgrid.py"]
GRADES = GROVER + ["factortable_grade.py", "blockswap_grade.py", "labeldoor.py",
                   "labeldoor.py --reverse", "transversal_grade.py", "transversal_grade.py --reverse"]
GRADES.append("factortable_exhibits.py --check ../manuscript/B/figures.json")
GRADES.append("freedonor_verify.py")
BRIEF = GROVER + ["factortable_grade.py", "freedonor_verify.py",
                  "factortable_exhibits.py --check ../manuscript/B/figures.json"]
EXTREMA = ["freedonor_grade.py","freedonor_grade.py --reverse",
           "freedonor_refine.py","freedonor_refine.py --reverse"]
SUPPORT = ["prefixcost_study.py","prefixcost_study.py --reverse", "prefixcost_proof.py"]
FIT = ["factortable_train.py WORK"]
AUDIT = ["factortable_exam.py WORK exam", "factortable_exam.py WORK reverse",
         "factortable_exam.py WORK export", "factortable_grade.py",
         "blockswap_run.py WORK exam", "blockswap_run.py WORK reverse",
         "blockswap_run.py WORK export", "blockswap_grade.py",
         "transversal_run.py WORK exam", "transversal_run.py WORK reverse",
         "transversal_run.py WORK export"]
JOBS = " ".join(f"{i}/{arm}" for i in (1,2,3) for arm in ("rc","raw","shuffled","gru","plain"))
LEGACY = ["grover_run.py WORK fit "+JOBS, "grover_run.py WORK check "+JOBS,
          "factortable_legacy.py WORK", "crossgrid_replay.py WORK --refit"]


if __name__ == "__main__":
    run()
