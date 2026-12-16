"""Put hybrid-circuit-ai v1's files where the project's scripts look for them, and check each file first.

Written by Claude (an AI assistant made by Anthropic) for the owner of the project, 16 December 2026.

usage:
  python setup_v1.py --code PATH/TO/hybrid-circuit-ai          copy the files into place
  python setup_v1.py --code PATH/TO/hybrid-circuit-ai --check  only say what would be copied

--code is the folder you cloned from https://github.com/Bosonoo/hybrid-circuit-ai (branch claude-v1-hand).
Run this script from the folder you downloaded from Hugging Face: it reads the files beside itself.

What goes where:
  v1_run2_CF_s1.pt, _s2.pt, _s3.pt   the three networks (seeds 1, 2, 3)
      -> ~/Documents/data/talk_world/               (where circuit_lang.py's NETS points; made if missing)
  results/CF_s1.json, CF_s2.json, CF_s3.json         each run's settings and test results
      -> <code>/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run2/
Nothing else is written. A file already in place with the right contents is left alone; one with other contents
is not overwritten unless you pass --force.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = Path("hybrid-circuit-model") / "hybrid-circuit-model" / "independent_review" / "lane_bench"
SHA256 = {
    "v1_run2_CF_s1.pt": "6f069febfe2cd98136d113f08d3fb2fc92d4127b481ee664693ef79b6e999318",
    "v1_run2_CF_s2.pt": "d51ab374de8ceb4869eb0da75a36867e617fb1872c97e7e67c9bbf394c53dbd0",
    "v1_run2_CF_s3.pt": "1aad8cce3387995e242d3311e597ecd97846c896cead829d14ab8bf4175fba22",
    "results/CF_s1.json": "13b96275b1b9cfb30560fb8c45fef1be5fe7aa119a2d1cc86c9810e1ea215c1b",
    "results/CF_s2.json": "30f0803846707070a09c0cc8957575652936867c570e815a95f53116f0034ec4",
    "results/CF_s3.json": "622e30d1439a98afdc5da614653b7c591c2e568441c0dd09ed06d8eb92041b64",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Put v1's files where the hybrid-circuit-ai scripts look for them.")
    ap.add_argument("--code", required=True, help="the cloned hybrid-circuit-ai folder")
    ap.add_argument("--nets", default=str(Path.home() / "Documents" / "data" / "talk_world"),
                    help="where the networks go (the scripts look in ~/Documents/data/talk_world)")
    ap.add_argument("--check", action="store_true", help="copy nothing: only check the files and say where they would go")
    ap.add_argument("--force", action="store_true", help="overwrite a file in place that has other contents")
    a = ap.parse_args()

    lane = Path(a.code).expanduser().resolve() / LANE
    if not (lane / "circuit_v1_chat.py").exists():
        sys.exit(f"{lane} has no circuit_v1_chat.py: is --code the cloned hybrid-circuit-ai folder, on branch "
                 "claude-v1-hand?")
    plan = []
    for name, want in SHA256.items():
        src = HERE / name
        if not src.exists():
            sys.exit(f"{name} is not beside this script: download the whole Hugging Face repository first")
        got = sha256(src)
        if got != want:
            sys.exit(f"{name} is not the file that was published (sha256 {got[:16]}..., expected {want[:16]}...): "
                     "download it again")
        dst = (Path(a.nets).expanduser() if name.endswith(".pt") else lane / "results" / "circuit_v1" / "run2") / src.name
        plan.append((src, dst, want))
    print(f"all {len(plan)} files are the published ones (sha256 checked)")
    for src, dst, want in plan:
        if dst.exists() and sha256(dst) == want:
            print(f"  in place already: {dst}")
        elif dst.exists() and not a.force:
            sys.exit(f"{dst} exists with other contents: move it away or pass --force")
        elif a.check:
            print(f"  would copy {src.name} -> {dst}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print(f"  copied {src.name} -> {dst}")
    if not a.check:
        print("\nv1 is ready. Talk to it:")
        print(f"  cd {lane}")
        print("  python -I -B -u circuit_v1_chat.py --set run2 --arm CF --seed 1 --rest")


if __name__ == "__main__":
    main()
