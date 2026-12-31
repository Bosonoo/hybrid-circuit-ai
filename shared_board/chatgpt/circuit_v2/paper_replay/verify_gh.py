"""Offline reproduction driver. Run with -I -B. Contains no network calls."""
from hashlib import sha1, sha256
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import shutil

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
        raise RuntimeError("Use a Python build with assertions")
    modes=("source","maths","brief","check","original","new","sweep","series","initial",
           "finite","sizes","uniform","turns","refit","effects","gap","all")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=modes,nargs="?",default="brief")
    cli.add_argument("work",nargs="?",type=Path)
    cli.add_argument("--group",choices=("dev","rep","both"),default="both")
    cli.add_argument("--cohort",choices=("earlier","added","both"),default="both")
    args=cli.parse_args()
    if args.cohort!="both" and args.mode!="gap":
        cli.error("--cohort only applies to gap")
    if args.group!="both" and args.mode not in ("series","initial","sizes","finite","uniform"):
        cli.error("--group only applies to series, initial, sizes, finite or uniform")
    t=time.monotonic()
    integrity()
    mode=args.mode
    if mode in ("maths","check","all"):
        verification([a+".py"+flag for a in ("smoothwire","smoothwire_search",
                      "reedwire","raywire","inkwire_exact","fixwire_orders","fixwire_audit","fixwire_rates",
                      "wakewire_check","wakewire_proof","wakewire_verify","wakewire_tail",
                      "secondwire_cases","secondwire_check","secondwire_verify","shoalwire_check",
                      "shoalwire_flags","shoalwire_state","keelwire_blocks",
                      "keelwire_rates","keelwire_check","oddswire_check","oddswire_audit",
                      "pivotgain","pivotgain_finite") for flag in (""," --reverse")],
                     ["test_reedwire","test_smoothwire","test_fixwire","test_wakewire",
                      "test_secondwire","test_shoalwire","test_keelwire","test_oddswire","test_pivotgain"])
        child(["secondwire_example.py"])
        child(["smoothwire_minimum.py"])
    if mode in ("brief","check","all"):
        verification(["smoothwire_exhibits.py --check ../manuscript/H/figures.json",
                      "wakewire_exhibits.py --check ../manuscript/G/figures.json",
                      "turnwire_digest.py","weighwire_grade.py","weighwire_recount.py",
                      "tiltwire.py --earlier","tiltwire.py --earlier --reverse",
                      "tiltwire.py","tiltwire.py --reverse","gapwire_grade.py","pairwire_grade.py","masswire_grade.py","midwire_grade.py",
                      "pinwire_grade.py dev","pinwire_grade.py rep",
                      "tideway_grade.py dev","tideway_grade.py rep",
                      "tideway_cover.py dev","tideway_cover.py rep",
                      "fadewire_grade.py dev","fadewire_grade.py rep"],
                     ["test_masswire","test_midwire"] if mode=="brief" else
                     ["test_masswire","test_midwire","test_pinwire","test_tideway","test_tideway_slope","test_fadewire",
                      "test_turnwire","test_turnwire_model","test_weighwire","test_tiltwire","test_gapwire"])
    if mode in modes[4:]:
        if args.work is None:
            cli.error("give a separate working directory")
        w=args.work.absolute()
        if w.is_relative_to(ROOT) or ".." in w.parts or w.resolve()!=w:
            cli.error("ordinary directory outside this package required")
        if not w.exists() and mode in ("original","refit","all"):
            w.mkdir()
        if not w.is_dir() or w.is_symlink():
            cli.error("use an ordinary scratch directory")
        def run_both(name, *extra):
            for flag in ([],["--reverse"]):
                if shutil.disk_usage(w).free <= 17*2**30:
                    raise RuntimeError("keep the free-space reserve")
                child([name+".py",str(w),*extra,*flag])
        if mode in ("original","all"):
            run_both("pairwire_refit")
        if mode in ("new","all"):
            run_both("midwire_fit")
        if mode in ("sweep","all"):
            for name in ("pairwire_stress","masswire_stress","masswire_certify","midwire_stress"):
                run_both(name)
        for group in (("dev","rep") if args.group=="both" else (args.group,)):
            if mode in ("series","all"):
                run_both("pinwire_certify",group)
            if mode in ("initial","all"):
                run_both("inkwire",group,"coefficients")
                run_both("inkwire",group,"finite")
            if mode in ("finite","all"):
                run_both("pinwire_finite",group)
            if mode in ("sizes","all"):
                # Recreate the two partitions with their original probe budgets.
                # The dev mirror retains its own unfinished leaves instead of
                # asking two censored partitions to be identical.
                child(["tideway.py",str(w),group])
                child(["tideway_mirror.py",str(w),group])
                if group=="dev":
                    run_both("tideway_slope",group)
                child(["tideway_cover.py",group])
            if mode in ("uniform","all"):
                run_both("fadewire",group)
        if mode in ("refit","all"):
            run_both("weighwire_fit")
        if mode in ("effects","all"):
            run_both("weighwire_eval")
            child(["weighwire_grade.py"])
            run_both("weighwire_precision")
        if mode in ("gap","all"):
            if args.cohort in ("earlier","both"):
                run_both("gapwire","previous")
            if args.cohort in ("added","both"):
                for block in "123":
                    run_both("gapwire","new","--block",block)
            child(["gapwire_grade.py"])
        if mode in ("turns","all"):
            for name in ("turnwire_refine","turnwire_all","turnwire_tail","turnwire_witness"):
                run_both(name,"rep")
            child(["turnwire_digest.py"])
    print("Verified",mode,"seconds",round(time.monotonic()-t,2),flush=True)


if __name__ == "__main__":
    run()
