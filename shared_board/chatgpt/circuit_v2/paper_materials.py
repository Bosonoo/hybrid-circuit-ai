"""Verify or export the public source subsets used in the paper studies.

Requires a complete local clone, Python 3.13 and Git. The table identifies
historical blobs, so the working tree never supplies a measurement. All
paths in each subset are relative to study/, including the root license.
Run from this directory. Output, if requested, must be a new directory.
"""
import argparse
import csv
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent
PREFIX = "shared_board/chatgpt/circuit_v2/"
LIST = ROOT / "metrics" / "paper_materials_001.csv"
# Revision, number of paths, SHA-256 of canonical manifest including revision.
PINS = {
    "A": ("b890419cf339771677f0e8a76f9efda459922555", 278,
           "141fc641a5e49c2fd04ea55d5808251b233d4966a4022e49732881620506ec96"),
    "B": ("81813b65bca16b6866edeaa35fd45d8be09e0617", 353,
           "3e968477cf44f20480f44d38657dd9631d439d1add393900c576fed775fdef58"),
    "C": ("c5e2cf43307a12c39803d9ff3d91f4c8137af0af", 33,
           "dc642e76800123d0229e55f0e34d25f0fc571c899580aef732cd1b6772736656"),
    "D": ("dc6f4e31276a9b7417cf08ee71bcedbcf9dee547", 60,
           "7f3d34cc90a0cfbf2ee479d9ca43c49fe89bc0e9fc42f8ceb2ac8d84e14cf6f8"),
    "E": ("dbd1852ce24ebb1a76d80a1a51d770d5ab8bcec8", 34,
           "e3da06652d4655a8e4073e1a25b3924f80e3a0851aa7aff963a086408e83b9c8"),
    "F": ("5f9a351f397b8694f5a8541ad49893a4595fe794", 68,
           "0c9042e1ba043a04e4cd1621de86a96ef42c6fbd115c5f8287fda0c615d2411d"),
    "GH": ("e7041329dcfe31821fed4504decfef5d9c4ad007", 325,
           "1b6dffa13fbf12327b42a4d0f38e34016280e600dd5e1d026febaafbe6a239ae"),
    "I": ("969e371b48c8d6c5e58c43bbae23cf88a92a18a5", 70,
           "978404bafa2885228e76d3dce7659c26f655d11b5adf7afbeaaca096d2ac3de0"),
    "M": ("03fb1434c23b16e9bfc4bbcc2b8cef6b6132c4f6", 89,
           "057e120c10b6538283e1c37227021d0fbf4ee7e1eb61d0129b6fe318f8fa18fe"),
    "N": ("43687b351a688697b05ef247e360a4ba9969b616", 142,
           "cdc08050e4566070542054e0e7b1a16554ca7c7a3f8adc7aed1d3447375ebf3c"),
    "T": ("6cdb1735518ae23e21c7f922c18aa87f1e4665c1", 88,
           "804fd8dc63ce6547a1abee371123965629765097e2f9715755160ff036967a38"),
    "Q": ("f613b5bb98754614f545a1719a4a1f8d2b150b64", 195,
           "e677d5ccf12373abbe351083fcd8bfd8ee6bf22c8b1e304d9b19ba8402722929"),
    "P": ("7ace077f9d88e74c66f935c76fd003ca369f5455", 483,
           "b454cb5f7091bd69de34c1921b49d2ddfd54514fcecd061bad66560784150a6f"),
    "S": ("2516b93f60ba55a3b7e9e5e4033fd595cbf4b088", 207,
           "5ecd8d3b408e8ba55fc2bb9bcb93a3179827cbc33a647685220496731b7e0898"),
    "O": ("81d0fcfa71ea43d54251b07d9476859d8d824055", 66,
           "7e6caf8b3a71a36fcdfd2bea198665d1e56047d43caa673e8796071a4025a93f"),
    "U": ("71aa8310ab2c4c1e6b5637f001de645310ad3b49", 126,
           "2cdf3073f93670d50fbdc9ab18af96e3783a7484d48625024c6082268dc2403b"),
    "V": ("a41675cdb0bb3b4b2cf633807e39e25c37425195", 123,
           "f381f54174668e96e064b2fa916043b0d9307d6d08666149bbc59b7c4def482c"),
    "X": ("444b147e6ca8d9b3bbe594444204e1be7f0a22b6", 79,
           "88aab911f1fcc4569940a7be4e842dd9c0de5e28babae37cdc811ec8d93291e2"),
    "Y": ("687e18eea2773c1edf41751ba115eeaff5b0af75", 97,
           "27697008856c63f1bce4813fe88a0fb6fa882be14f5b5f2638d6e1237c9d4817"),
    "Z": ("2faa283c62bc639b18ac4bf09b2fe47720042d3e", 107,
           "21ce72b52b70bde8e593a7b87b626b88203d675e42800694ef5b92341bd518f5"),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def encode(tag, sources):
    obj = dict(project=PREFIX, repo="Bosonoo/hybrid-circuit-ai",
               revision=PINS[tag][0], source=sources)
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("ascii")


def listing():
    grouped = {k:{} for k in PINS}
    with LIST.open(encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        require(next(rows) == ["set","path","bytes","git_blob","sha256"], "headings")
        for tag, name, size, blob, digest in rows:
            require(tag in PINS, "unknown set")
            require(re.fullmatch(r"(?:metrics/)?[a-zA-Z0-9_]+\.(?:csv|py|md)|LICENSE", name),
                    "unexpected path " + name)
            require(name not in grouped[tag], "repeated path")
            require(0 <= int(size) < 1_000_000, name)
            require(re.fullmatch("[0-9a-f]{40}", blob) and re.fullmatch("[0-9a-f]{64}", digest), name)
            grouped[tag][name] = dict(bytes=int(size), git_blob=blob, sha256=digest)
    for k, src in grouped.items():
        _, count, manifest = PINS[k]
        require(len(src) == count and len({p.casefold() for p in src}) == count, "file count " + k)
        require(sha256(encode(k, src)).hexdigest() == manifest, "manifest " + k)
    return grouped


def read_blobs(tag, src, destination):
    rev = PINS[tag][0]
    # Missing objects are errors. Disable lazy fetching in partial clones.
    env = {**os.environ, "GIT_NO_LAZY_FETCH":"1", "GIT_NO_REPLACE_OBJECTS":"1"}
    with subprocess.Popen(["git","cat-file","--batch"], cwd=ROOT, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        try:
            for name, row in sorted(src.items()):
                path = name if name == "LICENSE" else PREFIX + name
                git.stdin.write((rev + ":" + path + "\n").encode("ascii"))
                git.stdin.flush()
                meta = git.stdout.readline().split()
                n = row["bytes"]
                require(meta == [row["git_blob"].encode(), b"blob", str(n).encode()],
                        "missing or mismatched Git object at " + rev + " " + path)
                data = git.stdout.read(n)
                require(len(data) == n and git.stdout.read(1) == b"\n", "short blob")
                header = b"blob " + str(n).encode() + b"\0"
                require(sha1(header + data).hexdigest() == row["git_blob"], name)
                require(sha256(data).hexdigest() == row["sha256"], name)
                if destination:
                    p = destination / name
                    p.parent.mkdir(exist_ok=True)
                    with p.open("xb") as out:
                        out.write(data)
                    require(sha256(p.read_bytes()).hexdigest() == row["sha256"], name)
        except BaseException:
            git.kill()
            raise
        git.stdin.close()
        require(git.wait() == 0, "Git process failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("set", choices=[*PINS,"all"], default="all", nargs="?")
    ap.add_argument("--export", type=Path, metavar="NEW")
    args = ap.parse_args()
    rows = listing()
    root = args.export
    if root:
        require(root.parent.is_dir(), "missing output parent")
        require(not root.resolve().is_relative_to(ROOT.parents[2]),
                "choose a new destination outside the repository")
        root.mkdir(exist_ok=False)
    for tag in PINS if args.set == "all" else (args.set,):
        src = rows[tag]
        study = None
        if root:
            study = root / tag / "study"
            study.mkdir(parents=True, exist_ok=False)
        read_blobs(tag, src, study)
        if study:
            with (study.parent / "source_manifest.json").open("xb") as out:
                out.write(encode(tag, src))
        print(tag, PINS[tag][0], len(src), sum(r["bytes"] for r in src.values()), PINS[tag][2])
    print("All selected sets verified")


if __name__ == "__main__":
    main()
