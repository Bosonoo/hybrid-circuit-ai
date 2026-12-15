"""Index all archived generated *_examples.json files beside their scored reports.

Public default verifies only. --export writes missing generated examples and a CSV.
Run --compare in the original private data directory to additionally prove equality.
A shared file is referenced only when the entire JSON value matches, including
the order of every list. No checkpoint, external user content or screen image.
"""
import argparse
import csv
from collections import Counter
from functools import lru_cache
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE/"checks"/"examples"
INDEX = ARCHIVE/"index.csv"
SOURCE = re.compile(r"(?:[A-Za-z0-9]+_){1,2}[CFGP][123](?:_[a-z]+)?_examples[.]json")
FOLDER = re.compile(r"[a-zA-Z0-9_]+")
TEXT = re.compile(r"""[a-zA-Z0-9 !"'(,./:?-]{0,200}""")
NUMBER = re.compile(r"\d{10,}")
TOTAL = 1734
UNIQUE = 1245


def valid(x):
    if type(x) is dict:
        for k,v in x.items():
            assert re.fullmatch(r"[A-Za-z0-9_. -]{1,50}",k)
            valid(v)
    elif type(x) is list:
        for v in x:
            valid(v)
    elif type(x) is str:
        assert TEXT.fullmatch(x) and not NUMBER.search(x)
    elif type(x) is float:
        assert math.isfinite(x)
    elif type(x) is int:
        assert abs(x)<1000000
    else:
        assert type(x) is bool or x is None


def encoded(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":"))


def fingerprint(obj):
    return hashlib.blake2b(encoded(obj).encode("utf-8"),digest_size=16).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path):
    return path.relative_to(BASE).as_posix()


def location(key):
    parts = key.split("/")
    assert len(parts)>=3 and parts[0] in {"results","checks"}
    assert all(FOLDER.fullmatch(x) for x in parts[:-1])
    assert re.fullmatch(r"[A-Za-z0-9_]+[.]json",parts[-1])
    p = BASE.joinpath(*parts)
    assert p.resolve()==p and p.is_file()
    return p


def practical():
    root = Path(os.environ["CIRCUIT_WORK"]).resolve()
    assert BASE not in root.parents and root!=BASE
    items = sorted(root.glob("*_examples.json"),key=lambda p:p.name.lower())
    assert len(items)==TOTAL
    assert all(SOURCE.fullmatch(x.name) and x.is_file() and not x.is_symlink() for x in items)
    return items


def candidates():
    return sorted((p for parent in (BASE/"results",BASE/"checks")
                  for p in parent.rglob("*.json") if ARCHIVE not in p.parents),
                  key=lambda p:tuple(x.lower() for x in p.parts))


def export():
    old = candidates()
    results = {}
    samples = {}
    for path in old:
        if path.name.endswith("_result.json"):
            if path.name not in results or "results" in path.parts:
                results[path.name] = path
        if any(k in path.name for k in ("example","first","sample")):
            samples.setdefault(fingerprint(read(path)),path)
    buffer = StringIO(newline="")
    w = csv.writer(buffer,lineterminator="\n")
    w.writerow(("source","scored","example","digest"))
    seen = set()
    for path in practical():
        result = results[path.name.replace("_examples.json","_result.json")]
        data = read(path)
        valid(data)
        code = fingerprint(data)
        seen.add(code)
        if code not in samples:
            out = ARCHIVE/path.name.split("_")[0]/path.name
            samples[code] = out
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                out.write_text(encoded(data)+"\n",encoding="utf-8",newline="\n")
        target = samples[code]
        assert encoded(read(target))==encoded(data)
        w.writerow((path.name,relative(result),relative(target),code))
    assert len(seen)==UNIQUE
    INDEX.write_text(buffer.getvalue(),encoding="utf-8",newline="\n")


@lru_cache(None)
def checked(path):
    data = read(path)
    valid(data)
    return fingerprint(data)


def verify(compare):
    with INDEX.open("r",encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==TOTAL
    names = [r["source"] for r in rows]
    assert sorted(set(names),key=str.lower)==names
    maps = {}
    added = set()
    private = {f.name:f for f in practical()} if compare else {}
    counts = Counter()
    assert not compare or names==sorted(private,key=str.lower)
    for r in rows:
        name = r["source"]
        assert SOURCE.fullmatch(name)
        score = location(r["scored"])
        assert score.name==name.replace("_examples.json","_result.json")
        target = location(r["example"])
        code = checked(target)
        assert code==r["digest"]
        assert maps.setdefault(code,target)==target
        if ARCHIVE in target.parents:
            added.add(target)
            counts["extra"] += 1
        if compare:
            assert encoded(read(private[name]))==encoded(read(target))
    assert set(ARCHIVE.rglob("*.json"))==added
    assert len(maps)==UNIQUE
    print("Checked",len(rows),"samples with linked results,",len(maps),"distinct,",
          len(added),"additional files for",counts["extra"],"entries")
    if compare:
        print("Matched every field in all original example files.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--compare",action="store_true")
    options = p.parse_args()
    assert __debug__
    if options.export:
        export()
    verify(options.compare)
