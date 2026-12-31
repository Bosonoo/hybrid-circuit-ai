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
    subprocess.run([sys.executable, "-I", "-B", *(["-S"] if sys.flags.no_site else []), "-X", "utf8", "-u", *cmd],
                   cwd=HERE, env=env, check=True)


def run():
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use isolated Python with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", default="check",
                     choices=("source","brief","check","all","resume","audit"))
    cli.add_argument("work", type=Path, nargs="?")
    args = cli.parse_args()
    start = time.monotonic()
    integrity()
    if args.mode=="source":
        return
    if args.mode in ("brief","check","all","resume"):
        child(["test_fourcorners.py"])
        child(["test_fourcornersr_compare.py"])
        child(["fourcorners_cases.py"])
        child(["sameorder_bound.py"])
        child(["sameorder_density.py"])
        displays = ROOT / "manuscript" / "V" / "figures.json"
        child(["test_profiles.py"])
        child(["profile_tables.py"]+
              (["--check",str(displays)] if displays.is_file() else []))
    if args.mode in ("check","all","resume"):
        child(["test_fourcorners_scores.py"])
        child(["test_fourcorners_margin.py"])
        child(["test_sameorder.py"])
        child(["test_sameorder_partial.py"])
        child(["sameorder_bound.py","--reverse"])
        child(["sameorder_density.py","--reverse"])
    scratch = []
    if args.mode in ("all","resume","audit"):
        if args.work is None:
            cli.error("supply an external scratch directory")
        root = args.work.absolute()
        if root.is_relative_to(ROOT) or ".." in root.parts:
            cli.error("use a directory outside the distribution")
        if not root.exists() and args.mode == "all":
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
        if args.mode in ("all","resume"):
            child(["fourcorners_train.py",str(root)])
        scratch=[str(root)]
    measurement = time.monotonic()
    def elapsed(limit):
        seconds = int(time.monotonic()-measurement)+1
        if seconds >= limit:
            raise TimeoutError("measurement allowance exceeded")
        return str(seconds)
    if scratch:
        for phase in ("exam","reverse","export"):
            child(["fourcorners_exam.py",*scratch,phase,"--elapsed",elapsed(7200)])
    if args.mode in ("all","resume","audit","check"):
        for method in ("scores","enumerate"):
            for direction in ([],["--reverse"]):
                child(["fourcorners_"+method+".py","--elapsed",elapsed(7200),*direction])
        print("Measurement allowance used",elapsed(7200),"seconds")
        measurement=time.monotonic()
        for direction in ([],["--reverse"]):
            child(["fourcorners_margin.py",*scratch,"--elapsed",elapsed(3600),*direction])
        print("Secondary seconds",elapsed(3600))
        measurement=time.monotonic()
        for direction in ([],["--reverse"]):
            child(["profile_run.py","--elapsed",elapsed(2400),*direction])
        print("Order seconds",elapsed(2400))
        measurement=time.monotonic()
        for direction in ([],["--reverse"]):
            child(["profile_run.py","--partial","--elapsed",elapsed(1200),*direction])
        print("Partial seconds",elapsed(1200))
        measurement=time.monotonic()
        for direction in ([],["--reverse"]):
            child(["fourcornersr_compare.py","--original","--elapsed",elapsed(3600),*direction])
        print("Eligibility seconds",elapsed(3600))
    print("Verified",args.mode,"seconds",round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    run()
