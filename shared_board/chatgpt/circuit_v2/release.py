"""Load the original release from local storage only, verifying before use."""
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BENCH = ROOT / "hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench"
HOME = Path(os.environ.get("CIRCUIT_V2_HOME", Path.home() / "Documents/data/hybrid-circuit-v2")).resolve()
ARCHIVE = Path(os.environ.get("CFB_RELEASE", Path.home() / "Downloads/v1_run3_nets.tar"))
MANIFEST = "c29c142c3c4382cedc66f352500f9462191c352e7346398721b1bafc46e9c233"
if HOME.is_relative_to(ROOT):
    raise ValueError("Keep checkpoints outside Git")


def inv(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(None)
def manifest():
    raw = (BENCH / "hf_v1_1/SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    inv(digest(raw) == MANIFEST, "Wrong release manifest")
    return {name: key for key, name in (line.split() for line in raw.decode().splitlines())}


def verify():
    hashes = manifest()
    files = {}
    for k, h in hashes.items():
        if k.startswith("results/"):
            p = BENCH / "results/circuit_v1/run3" / Path(k).name
            inv(digest(p.read_bytes().replace(b"\r\n", b"\n")) == h, k)
            files[k] = h
    with tarfile.open(ARCHIVE) as tar:
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name in hashes:
                inv(name not in files and m.size < 40_000_000, "Unexpected release member")
                blob = tar.extractfile(m).read()
                inv(digest(blob) == hashes[name], name)
                files[name] = hashes[name]
    inv(len(files) == 12, "Expected three CFB fits, three states and six supporting files")
    return files


@lru_cache(None)
def legacy():
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    import circuit_v1_long as old
    old.use_world(4)
    old.v1.point(5_000_000, 256)
    inv((old.c3.V, old.c3.S, old.c3.DT) == (65, 4, .005), "Wrong CFB units")
    return old


def load(seed):
    inv(seed in (1, 2, 3), "Seed outside the release")
    filename = f"v1_run3_CFB_s{seed}.pt"
    hashes = manifest()
    name = f"CFB_s{seed}.json"
    info = (BENCH / "results/circuit_v1/run3" / name).read_bytes().replace(b"\r\n", b"\n")
    inv(digest(info) == hashes["results/" + name], "Wrong seed record")
    meta = json.loads(info)
    inv((meta["seed"], meta["size"], meta["numbers"]) == (seed, 404, 5009543), "Shape")
    with tarfile.open(ARCHIVE) as tar:
        matches = [m for m in tar if m.isfile() and Path(m.name).name == filename]
        inv(len(matches) == 1 and matches[0].size < 40_000_000, "Weight count")
        data = tar.extractfile(matches[0]).read()
    inv(digest(data) == hashes[filename], "Weight integrity")
    sd = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    old = legacy()
    with torch.random.fork_rng(devices=[]):
        net = old.c7.LoopCascade(65, 404, seed, "cpu", True, True)
        net.load_state_dict(sd, strict=True)
    inv(net.trained() == 5009543, "CFB active count")
    return net.requires_grad_(False).eval()


def fixture(seed, net=None):
    reference = net if net is not None else load(seed)
    old = legacy()
    questions = [
        "Hello.", "My dog's name is Rex.", "My picture is a small left square going right.",
        "The ball is under the left cup.", "What is my dog's name?", "Draw my picture.",
        "Make it big.", "I swap the left cup and the right cup.", "Draw my picture.",
        "Where is the ball?", "Draw a small path going up, right, up, left.", "Where do I live?"
    ]
    answers = ["Hello!", "Okay, your dog's name is Rex.",
        "Okay, your picture is a small left square going right.",
        "Okay, the ball is under the left cup.", "Your dog's name is Rex.",
        "Your picture is a small left square going right: ruld: 666888444222",
        "Okay, your picture is a big left square going right.", "Okay.",
        "Your picture is a big left square going right: ruld: 666666888888444444222222",
        "The ball is under the right cup.", "urul: 888666888444", "I don't know."]
    class Original:
        dev = "cpu"
        @staticmethod
        def run(x, st):
            return reference(x, st)
    got, st = old.say_on(Original(), questions, reference.start(1))
    return dict(seed=seed, active=reference.trained(), live=sum(x.numel() for x in st.values()),
                questions=questions, wanted=answers, answers=got, exact=sum(a==b for a,b in zip(got,answers)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    scores = dict(manifest=len(verify()), fixtures=[])
    for s in (1, 2, 3):
        v = fixture(s)
        scores["fixtures"].append(v)
        print(s, v["active"], v["live"], v["exact"], flush=True)
    HOME.mkdir(parents=True, exist_ok=True)
    path = HOME / "release.json"
    if path.exists():
        inv(json.loads(path.read_text()) == scores, "Prior fixture mismatch")
    else:
        path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
