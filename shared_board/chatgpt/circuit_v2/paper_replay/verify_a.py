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
    cli.add_argument("mode", nargs="?", default="check", choices=("source", "brief", "check", "fit", "audit", "all"))
    cli.add_argument("work", type=Path, nargs="?", help="own empty directory on a local disk outside Git")
    args = cli.parse_args()
    t = time.monotonic()
    integrity()
    if args.mode == "brief":
        verification(BRIEF, [])
    if args.mode in ("check", "all"):
        verification(GRADES, TESTS)
    if args.mode in ("fit", "all", "audit"):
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
    print("Verified", args.mode, "seconds", round(time.monotonic()-t, 2), flush=True)


TESTS = "test_foothold test_readcone test_rowload test_polywrite test_heavyrows test_coattain test_wordcover test_spellrange test_counternames test_sourcehull test_budgetread test_rowbudget test_losspack test_gapcurve test_allrival test_samefloor".split()
GRADES = ["readcone.py", "rowload.py", "rowload_grade.py", "heavyrows.py", "heavyrows_sparse.py",
          "polywrite_grade.py", "coattain_grade.py", "wordcover.py", "spellrange_grade.py",
          "counternames_grade.py", "sourcehull_study.py", "sourcehull_study.py --reverse",
          "budgetread_study.py", "budgetread_study.py --reverse",
          "rowbudget.py", "rowbudget.py --reverse", "rowbudget_cert.py",
          "rowbudget_cert.py --reverse", "rowbudget_proof.py",
          "losspack_study.py", "losspack_study.py --reverse",
          "gapcurve_study.py", "gapcurve_study.py --reverse", "gapcurve_proof.py",
          "gapcurve_exact.py", "allrival_study.py", "allrival_study.py --reverse",
          "allrival_limits.py", "allrival_limits.py --reverse", "samefloor.py", "reader_exhibits.py --check ../manuscript/A/figures.json"]
BRIEF = ['rowbudget_proof.py', 'gapcurve_proof.py', 'test_rowbudget.py', 'test_allrival.py', 'test_samefloor.py',
         'reader_exhibits.py --check ../manuscript/A/figures.json']
FIT = ["readcone.py --deck", "wordcover.py --generator", "sourcehull_study.py --generator",
       "rowload_fit.py WORK"]
AUDIT = ["rowload_exam.py WORK", "rowload_exam.py WORK --reverse", "rowload_grade.py --from-run WORK",
         "heavyrows_exam.py WORK", "heavyrows_exam.py WORK --reverse", "heavyrows_sparse.py --local WORK",
         "polywrite_exam.py WORK", "polywrite_exam.py WORK --reverse", "polywrite_grade.py --local WORK",
         "polywrite_audit.py WORK", "polywrite_audit.py WORK --reverse", "coattain_exam.py WORK",
         "coattain_exam.py WORK --reverse", "coattain_grade.py --local WORK",
         "spellrange_exam.py WORK", "spellrange_exam.py WORK --reverse",
         "spellrange_grade.py --local WORK", "counternames_exam.py WORK",
         "counternames_exam.py WORK --reverse", "counternames_grade.py --local WORK --deck",
         "samefloor.py --work WORK", "samefloor.py --work WORK --reverse"]


if __name__ == "__main__":
    run()
