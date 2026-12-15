"""Account for every *_result.json, without private weights.

Default checks the public index. --compare also checks the local experimental
records. --export creates the index in the presence of those original records.
The B1s reporter adds three redundant fingerprints per series. Recompute those
before removing them so each saved row can be compared to the original.
"""
from pathlib import Path
import argparse
import csv
import hashlib
from io import StringIO
import json
import os
import re

BASE = Path(__file__).resolve().parent
SUMMARY = BASE/"checks"/"result_files.csv"
VALID = re.compile(r"[A-Za-z0-9_]+_result[.]json")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def series(v):
    if "continued" in v:
        v = v["continued"]
    hashes = v["states"]
    assert len(hashes)==168 and all(re.fullmatch("[0-9a-f]{64}",k) for k in hashes)
    code = hashlib.sha256(b"".join(map(bytes.fromhex,hashes))).hexdigest()
    assert v.pop("chain")==code
    assert v.pop("handover")==hashes[0] and v.pop("last")==hashes[-1]


def public(path):
    obj = read(path)
    if path.name.startswith("B1s_"):
        for k in ("original","same","exchange","empty"):
            for v in obj.get(k,[]):
                series(v)
    return obj


def stamp(x):
    data = json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.blake2b(data,digest_size=16).hexdigest()


def original():
    work = Path(os.environ["CIRCUIT_WORK"]).resolve()
    roots = {work:"first",work/"exact":"repeat"}
    items = {}
    for path in work.rglob("*_result.json"):
        assert path.parent in roots and VALID.fullmatch(path.name)
        label = roots[path.parent],path.name
        assert label not in items
        items[label] = path
    return items


def candidates():
    paths = {}
    for folder in ("results","checks"):
        for p in sorted((BASE/folder).rglob("*_result.json")):
            assert VALID.fullmatch(p.name) and p.resolve()==p
            paths.setdefault(p.name,[]).append(p)
    return paths


def build(items,sources):
    buffer = StringIO(newline="")
    rows = csv.writer(buffer,lineterminator="\n")
    rows.writerow(("batch","source","public_file","digest"))
    for (group,name),f in sorted(items.items()):
        x = read(f)
        for path in sources[name]:
            if public(path)==x:
                rows.writerow((group,name,path.relative_to(BASE).as_posix(),stamp(x)))
                break
        else:
            raise AssertionError(name)
    SUMMARY.write_text(buffer.getvalue(),encoding="utf-8",newline="\n")


def check(options):
    sources = candidates()
    items = original() if options.compare or options.export else {}
    if options.export:
        build(items,sources)
    seen = set()
    chains = 0
    with SUMMARY.open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            batch,name = r["batch"],r["source"]
            key = batch,name
            assert batch in ("first","repeat") and VALID.fullmatch(name) and key not in seen
            seen.add(key)
            loc = BASE/r["public_file"]
            assert loc in sources[name]
            obj = public(loc)
            assert stamp(obj)==r["digest"],name
            if items:
                assert obj==read(items[key]),name
            chains += name.startswith("B1s_")
    assert chains==12 and seen
    if items:
        assert seen==set(items)
    print("Checked",len(seen),"result records, including",sum(k[0]=="repeat" for k in seen),
          "in the repeat folder and",chains,"restart files.")
    if items:
        print("All original fields and every result filename matched.")


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--compare",action="store_true")
    check(p.parse_args())
