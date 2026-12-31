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
                     choices=("source","brief","check","all","audit"))
    cli.add_argument("work", nargs="*", type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    integrity()
    both = args.mode in ("all","audit")
    if len(args.work)!=(2 if both else 0):
        cli.error("all and audit require two trusted directories, V then X. Other modes require neither.")
    if args.mode=="source":
        return
    if args.mode!="audit":
        displays=ROOT/"manuscript"/"Y"/"figures.json"
        child(["scorepool_tables.py"]+
              (["--check",str(displays)] if displays.is_file() else []))
    if args.mode in ("check","all"):
        child(["test_scorepool.py"])
    if args.mode in ("check","all","audit"):
        roots=[]
        for r in args.work:
            p=r.absolute()
            if p.is_relative_to(ROOT) or ".." in p.parts or p.resolve(strict=True)!=p or not p.is_dir():
                cli.error("use plain existing work directories outside this source package")
            roots.append(str(p))
        if both and roots[0]==roots[1]:
            cli.error("use two different trained cohorts")
        for i,side in enumerate((["--original"],[])):
            measurement=time.monotonic()
            def elapsed():
                seconds = int(time.monotonic()-measurement)+1
                if seconds>=5400:
                    raise TimeoutError("measurement allowance exceeded")
                return str(seconds)
            if both:
                for direction in ([],["--reverse"]):
                    child(["scorepool.py","read",roots[i],*side,*direction,"--elapsed",elapsed()])
            for direction in ([],["--reverse"]):
                child(["scorepool.py","measure",*side,*direction,"--elapsed",elapsed()])
            print("Cohort",i,"seconds",elapsed())
    print("Verified",args.mode,"seconds",round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    run()
