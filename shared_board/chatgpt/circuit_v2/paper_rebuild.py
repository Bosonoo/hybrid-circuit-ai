"""Export a portable public study with its verification program and display data.

Requires a full, trusted checkout and Git. Never runs a study. The optional
output directory must not exist. Old evidence is read from pinned Git objects.
The supplied drivers and reference tables have separate checksums.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import paper_materials as evidence
from paper_materials import require

INDEX = ROOT / "metrics" / "paper_replay_001.csv"
FILES = ROOT / "paper_replay"
INDEX_SHA256 = "7b28e8ca2f4e5996209ad929c46101bcb953dc6842fd1706e7a2099dcbac7554"


def read(path):
    # Export the original LF bytes on a Windows text checkout as well.
    require(path.resolve(strict=True)==path, "unexpected redirected input "+path.name)
    content = path.read_bytes().replace(b"\r\n", b"\n")
    require(b"\r" not in content, path.name)
    return content


def output_names(tag):
    return {"verify_"+tag.lower()+".py":"verify.py",
            **{"figures_"+k.lower()+".json":"manuscript/"+k+"/figures.json" for k in tag}}


def resources():
    index = read(INDEX)
    require(sha256(index).hexdigest()==INDEX_SHA256, "changed verification index")
    rows = csv.reader(StringIO(index.decode("ascii")))
    require(next(rows)==["path","bytes","sha256"], "index headings")
    known = {key for name in evidence.PINS for key in output_names(name)}
    out = {}
    for key,n,digest in rows:
        require(key in known and key not in out, "unexpected file or duplicate")
        data = read(FILES/key)
        require(len(data)==int(n) and sha256(data).hexdigest()==digest, key)
        if key.endswith(".json"):
            require(isinstance(json.loads(data),dict), "display input")
        else:
            compile(data,key,"exec")
        out[key] = data
    require(set(out)==known, "missing reproduction materials")
    return out


def guard(root):
    require(root.is_absolute() and ".." not in root.parts, "use an absolute new path")
    require(root.parent.is_dir(), "missing parent")
    dest = root.parent.resolve(strict=True) / root.name
    require(not dest.is_relative_to(ROOT.parents[2]), "export outside this checkout")
    require(not any((p/".git").exists() for p in dest.parents), "choose a path outside Git")
    require(not dest.is_symlink() and not dest.exists(), "destination already exists")
    return dest


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    require(path.read_bytes()==data, "short write "+path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("set", choices=[*evidence.PINS,"all"], default="all", nargs="?")
    ap.add_argument("--export", type=Path, metavar="NEW")
    args = ap.parse_args()
    dst = guard(args.export) if args.export else None
    extra = resources()
    books = evidence.listing()
    if dst:
        dst.mkdir(exist_ok=False)
    for tag in (list(books) if args.set=="all" else [args.set]):
        target = dst/tag/"study" if dst else None
        if target:
            target.mkdir(parents=True,exist_ok=False)
        evidence.read_blobs(tag, books[tag], target)
        if target:
            save(target.parent/"source_manifest.json",evidence.encode(tag,books[tag]))
            for name,rel in output_names(tag).items():
                save(target.parent/rel,extra[name])
        print(tag,len(books[tag]),"sources",evidence.PINS[tag][0],
              "driver",sha256(extra["verify_"+tag.lower()+".py"]).hexdigest(),flush=True)
    print("All requested files verified. No model or driver was run.")


if __name__=="__main__":
    main()
