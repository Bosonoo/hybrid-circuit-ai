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
        for name in ("test_rulepatchr", "rulepatchr_cases", "bicolor"):
            child([name+".py"])
        # This part reads saved primary and secondary public scores directly.
        displays = ROOT / "manuscript"/"U"/"figures.json"
        child(["rulepatchr_tables.py"]+
              (["--check",str(displays)] if displays.is_file() else []))
    if args.mode in ("check","all","resume"):
        child(["test_bicolor.py"])
        child(["test_pivotframe.py"])
        child(["test_rulepatchr_scores.py"])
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
            child(["rulepatchr_fixture.py"])
            child(["rulepatchr_train.py",str(root)])
    measurement = time.monotonic()
    def elapsed():
        seconds = int(time.monotonic()-measurement)+1
        if seconds >= 7200:
            raise TimeoutError("measurement allowance exceeded")
        return str(seconds)
    if args.mode in ("all","resume","audit"):
        for phase in ("exam","reverse","export"):
            child(["rulepatchr_exam.py",str(root),phase,"--elapsed",elapsed()])
    if args.mode in ("all","resume","audit","check"):
        for method in ("scores","enumerate"):
            for direction in ([],["--reverse"]):
                child(["rulepatchr_"+method+".py","--elapsed",elapsed(),*direction])
        print("Measurement allowance used",elapsed(),"seconds")
        measurement = time.monotonic()
        for direction in ([],["--reverse"]):
            child(["bicolor_exam.py","--elapsed",elapsed(),*direction])
        print("Secondary seconds",elapsed())
        measurement=time.monotonic()
        for direction in ([],["--reverse"]):
            child(["pivotframe.py","--elapsed",elapsed(),*direction])
        print("Frame seconds",elapsed())
    print("Verified",args.mode,"seconds",round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    run()
