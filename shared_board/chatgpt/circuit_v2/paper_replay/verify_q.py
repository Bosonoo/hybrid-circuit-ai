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
    cli.add_argument("mode", nargs="?", default="check",
                     choices=("source", "brief", "check", "all", "parents", "fit", "paths", "audit", "tables", "replication", "cones", "mixtures", "span", "classes"))
    cli.add_argument("work", type=Path, nargs="?")
    args = cli.parse_args()
    start = time.monotonic()
    integrity()
    if args.mode in ("brief", "check", "all"):
        child(["writeback_public.py"])
        child(["twoinks_count.py"])
        child(["splitink_count.py"])
    if args.mode in ("check", "all"):
        for name in ("test_writeback", "test_twoinks"):
            child([name+".py"])
        child(["writeback_public.py", "--reverse"])
        child(["twoinks_count.py", "--reverse"])
        child(["test_splitink.py"])
        child(["feedback_tables.py", "--check", "../manuscript/Q/figures.json"])
        child(["test_scorecone.py"])
        child(["test_scorehull.py"])
        child(["test_scoreangle.py"])
        sa = time.monotonic()
        child(["scoreangle.py"])
        if args.mode == "all":
            child(["scoreangle.py", "--reverse", "--elapsed", str(1+int(time.monotonic()-sa))])
        child(["scoreangle_verify.py", "--elapsed", str(1+int(time.monotonic()-sa))])
        child(["scorecone_count.py","--certificates"])
        child(["splitink_count.py", "--reverse"])
    sf_before = time.monotonic()
    if args.mode in ("check", "all", "cones"):
        child(["test_scorefield.py"])
        child(["scorefield_verify.py", "--elapsed", str(1+int(time.monotonic()-sf_before))])
        if args.mode != "check":
            child(["scorefield.py", "--elapsed", str(1+int(time.monotonic()-sf_before))])
            child(["scorefield.py", "--reverse", "--elapsed", str(1+int(time.monotonic()-sf_before))])
    sf_used = int(time.monotonic()-sf_before)+2
    sc_before = time.monotonic()
    if args.mode in ("cones", "all"):
        child(["scorecone_count.py"])
        child(["scorecone_count.py","--reverse","--elapsed", str(1+int(time.monotonic()-sc_before))])
    sc_used = int(time.monotonic()-sc_before)+2
    sh_before = time.monotonic()
    if args.mode in ("check", "all", "cones"):
        child(["scorehull.py"])
        child(["scorehull.py", "--reverse", "--elapsed", str(1+int(time.monotonic()-sh_before))])
    sh_used = int(time.monotonic()-sh_before)+2
    if args.mode in ("parents", "fit", "paths", "all", "audit", "tables", "replication", "mixtures", "span", "classes"):
        if args.work is None:
            cli.error("supply an external scratch directory")
        root = args.work.absolute()
        if root.is_relative_to(ROOT) or ".." in root.parts:
            cli.error("use a directory outside the distribution")
        if not root.exists() and args.mode in ("all", "parents", "tables"):
            root.mkdir(exist_ok=False)
        if (root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root or
                any((p/".git").exists() for p in (root, *root.parents))):
            cli.error("supply a plain local directory outside Git")
        if args.mode == "all" and any(root.iterdir()):
            cli.error("all requires a fresh work directory")
        if os.name == "nt":
            import ctypes
            dll = ctypes.WinDLL("kernel32", use_last_error=True)
            dll.GetCurrentProcess.restype = ctypes.c_void_p
            dll.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
            if not dll.SetPriorityClass(dll.GetCurrentProcess(), 0x4000):
                raise ctypes.WinError(ctypes.get_last_error())
        def batch(jobs, cap, charged=0):
            before = time.monotonic()-charged
            for line in jobs:
                if shutil.disk_usage(root).free <= 17*2**30:
                    raise RuntimeError("Keep 17 GiB free")
                elapsed = int(time.monotonic() - before) + 1
                if elapsed >= cap:
                    raise RuntimeError("Time limit")
                child([str(root) if field == "WORK" else str(elapsed) if field == "SECONDS" else field
                       for field in line.split()])
            t = time.monotonic()-before
            if t >= cap:
                raise RuntimeError("Time limit")
            print("Block seconds", round(t, 3), flush=True)
        if args.mode in ("all", "parents"):
            batch(["grover_run.py WORK fit 1/rc 2/rc 3/rc",
                   "grover_run.py WORK check 1/rc 2/rc 3/rc"], 10800)
        if args.mode in ("all", "fit"):
            child(["test_writeback_cell.py"])
            batch(["writeback_train.py WORK WORK fit",
                   "writeback_train.py WORK WORK check --elapsed SECONDS"], 5400)
            batch(["writeback_exam.py WORK WORK", "writeback_exam.py WORK WORK --reverse --elapsed SECONDS",
                   "writeback_export.py WORK --elapsed SECONDS"], 2700)
        if args.mode in ("all", "paths"):
            child(["test_twoinks_paths.py"])
            batch(["twoinks_run.py WORK WORK", "twoinks_run.py WORK WORK --reverse --elapsed SECONDS",
                   "twoinks_export.py WORK --elapsed SECONDS",
                   "twoinks_count.py --elapsed SECONDS", "twoinks_count.py --reverse --elapsed SECONDS"], 4500)
        if args.mode in ("all", "tables"):
            batch(["splitink_train.py WORK WORK parents"], 61200)
        if args.mode in ("all", "replication"):
            child(["test_splitink_math.py"])
            batch(["splitink_train.py WORK WORK verify",
                   "splitink_train.py WORK WORK fit",
                   "splitink_train.py WORK WORK check --elapsed SECONDS"], 10800)
            batch(["splitink_exam.py WORK WORK", "splitink_exam.py WORK WORK --reverse --elapsed SECONDS",
                   "splitink_export.py WORK --elapsed SECONDS",
                   "splitink_count.py --elapsed SECONDS", "splitink_count.py --reverse --elapsed SECONDS"], 3600)
        if args.mode in ("all", "mixtures"):
            child(["test_scorecone_data.py"])
            batch(["scorecone_extract.py WORK WORK --elapsed SECONDS", "scorecone_extract.py WORK WORK --reverse --elapsed SECONDS"], 14400, sc_used)
        if args.mode in ("all", "span"):
            child(["test_scorehull_data.py"])
            batch(["scorehull_extract.py WORK WORK --elapsed SECONDS",
                   "scorehull_extract.py WORK WORK --reverse --elapsed SECONDS"], 7200, sh_used)
        if args.mode in ("all", "classes"):
            batch(["scorefield_extract.py WORK --elapsed SECONDS",
                   "scorefield_extract.py WORK --reverse --elapsed SECONDS"], 14400, sf_used)
        if args.mode == "audit":
            for prefix, dist in (("writeback", "v2writeback31"), ("twoinks", "v2twoinks31"),
                                 ("splitink", "v2splitink31")):
                recorded = json.loads((root/dist/"repeat.json").read_bytes())["clock"]
                child([prefix+"_export.py", str(root), "--elapsed", str(int(recorded)+1)])
    print("Verified", args.mode, "seconds", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    run()
