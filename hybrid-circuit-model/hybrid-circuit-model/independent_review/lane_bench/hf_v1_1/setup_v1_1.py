"""Put hybrid-circuit-ai v1.1's files where the project's scripts look for them, and check each file first.

Written by Claude (an AI assistant made by Anthropic) for the owner of the project, 16 December 2026.

usage:
  python setup_v1_1.py --code PATH/TO/hybrid-circuit-ai          copy the files into place
  python setup_v1_1.py --code PATH/TO/hybrid-circuit-ai --check  only say what would be copied

--code is the folder you cloned from https://github.com/Bosonoo/hybrid-circuit-ai (branch claude-v1-hand).
Run this script from the folder you downloaded from Hugging Face: it reads the files beside itself.

What goes where:
  v1_run3_CFB_s1.pt, _s2.pt, _s3.pt             the three networks (seeds 1, 2, 3)
  v1_run3_CFB_s1_state.pt, _s2_state.pt, _s3_state.pt
                                                the charges of each network's 64 practice readers when practice
                                                ended (a record: no script reads them)
      -> ~/Documents/data/talk_world/           (where circuit_lang.py's NETS points; made if missing)
  results/CFB_s1.json, CFB_s2.json, CFB_s3.json  each run's settings and test results
  results/world.txt                             which text the set was taught (picture world 4)
      -> <code>/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run3/
         (the code repository holds these four from commit 48fda5c on; they are then found in place and left alone)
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
    "v1_run3_CFB_s1.pt": "8d6ad016f4fcaaa8bfb9eab095c307b7de170de317ae25b0801f69658191a719",
    "v1_run3_CFB_s2.pt": "aacb18021795e3ae2744eb420a0451d330db17ae0d2f7f148eae8f5c49ffbc9f",
    "v1_run3_CFB_s3.pt": "8575640cb9eb96914624dbd7d8ac6ec7db13398ac6dbedf9bf5c70a4b9476d8b",
    "v1_run3_CFB_s1_state.pt": "485a50c12686819f49661375cb88f361bda5940c260d27e52891f9198b289aad",
    "v1_run3_CFB_s2_state.pt": "82c7488f28b86af152240a80322e8159debf075987d2ded41e7fda2c79480c2b",
    "v1_run3_CFB_s3_state.pt": "b1e13bd2bc22e7640aa9ee6b59c448932a356bdcf8d90015bfc36ce507bd3acc",
    "results/CFB_s1.json": "9d294d15ca668fad58ebd4da412c3182c80db9d2ecc6e0f83acd53800f21108e",
    "results/CFB_s2.json": "ae9e706840ee73ecc24a089f08d45fbb73c4436017c6b3aac890c8567e4345da",
    "results/CFB_s3.json": "250915fe4a471c3cda0038e640b00aab63994dda1088105d7cb3eee57c927246",
    "results/world.txt": "7de1555df0c2700329e815b93b32c571c3ea54dc967b89e81ab73b9972b72d1d",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Put v1.1's files where the hybrid-circuit-ai scripts look for them.")
    ap.add_argument("--code", required=True, help="the cloned hybrid-circuit-ai folder")
    ap.add_argument("--nets", default=str(Path.home() / "Documents" / "data" / "talk_world"),
                    help="where the networks go (the scripts look in ~/Documents/data/talk_world)")
    ap.add_argument("--check", action="store_true", help="copy nothing: only check the files and say where they would go")
    ap.add_argument("--force", action="store_true", help="overwrite a file in place that has other contents")
    a = ap.parse_args()

    lane = Path(a.code).expanduser().resolve() / LANE
    if not (lane / "circuit_v1_chat.py").exists() or not (lane / "desk_world4.py").exists():
        sys.exit(f"{lane} has no circuit_v1_chat.py and desk_world4.py: is --code the cloned hybrid-circuit-ai folder, "
                 "on branch claude-v1-hand?")
    plan = []
    for name, want in SHA256.items():
        src = HERE / name
        if not src.exists():
            sys.exit(f"{name} is not beside this script: download the whole Hugging Face repository first")
        got = sha256(src)
        if got != want:
            sys.exit(f"{name} is not the file that was published (sha256 {got[:16]}..., expected {want[:16]}...): "
                     "download it again")
        dst = (Path(a.nets).expanduser() if name.endswith(".pt") else lane / "results" / "circuit_v1" / "run3") / src.name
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
        print("\nv1.1 is ready. Talk to it:")
        print(f"  cd {lane}")
        print("  python -I -B -u circuit_v1_chat.py --set run3 --arm CFB --seed 1 --rest")


if __name__ == "__main__":
    main()
