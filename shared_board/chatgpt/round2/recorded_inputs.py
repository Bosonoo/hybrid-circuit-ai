"""Remaining synthetic prompts, answers and two saved CAB illustrations.

Read-only by default. Uses no training files unless --export or --compare
is requested. No live weights, states from the desktop or image data here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re

HERE = Path(__file__).resolve().parent
PUBLIC = HERE/"results"
OUT = HERE/"checks"/"streams"
TEXT = re.compile(r"[A-Za-z0-9',.? !\-]{1,96}")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def normalized(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"))


def record(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        file.write_text(normalized(data)+"\n",encoding="utf-8",newline="\n")
    assert normalized(read(file))==normalized(data)


def pair(name,origins,write):
    f = OUT/name
    if write:
        record(f,read(origins[0]))
    x = read(f)
    for src in origins:
        assert normalized(read(src))==normalized(x),name
    return x


def lessons(root,write):
    count = 0
    for group in ("day","N2f","N2Rn","B1new"):
        def need(suffix):
            file = group+"_"+suffix+".json"
            return pair(file,[root/file] if root else [],write)
        xs,answers = need("inputs"),need("labels")
        assert set(xs)==set(answers)=={f"{s}_{j}" for s in "123" for j in range(4)}
        for key,(a,b) in xs.items():
            assert a and b and all(TEXT.fullmatch(x) for x in a+b)
            lab = answers[key]
            assert set(lab)=={"first","one","two","changed","kept","correct"}|(
                {"made"} if group=="day" else set())
            assert set(lab["first"])==set(lab["one"])==set(lab["two"])==set("01234567")
            for k in ("first","one","two"):
                assert all(re.fullmatch("[A-Za-z]{1,16}",w) for w in lab[k].values())
            for start,end,col in (("first","one","correct"),("one","two","changed")):
                changed = {int(i) for i,value in lab[start].items() if lab[end][i]!=value}
                assert changed==set(lab[col])
            assert len(lab["changed"])==len(lab["kept"])==4
            assert set(lab["changed"])|set(lab["kept"])==set(range(8))
            count += 1
    print(count,"two-night histories with the later changes and unchanged values checked.")


def restart(root,write):
    tags = ["DW1","DW1R","PW1"]
    if (PUBLIC/"PW1R"/"digest.txt").is_file():
        tags.append("PW1R")
    inputs = pair("restart.json",[root/f"{tag}_after.json" for tag in tags] if root else [],write)
    assert len(inputs)==129 and all(v and all(TEXT.fullmatch(x) for x in v) for v in inputs)
    token = hashlib.blake2b(repr(inputs).encode(),digest_size=16).hexdigest()
    events = 0
    for tag in tags:
        names = [arm+seed for arm in ("CG" if tag.startswith("DW") else "CFGP")
                 for seed in "123"]
        for name in names:
            x = read(PUBLIC/tag/f"{tag}_{name}_morning.json")
            assert x["inputs"]==token
            events += 1
    print(len(inputs),"restart sequences confirmed against",events,"morning records.")


def pulses(root,write):
    for tag in ("CA1","CA1R"):
        f = tag+"_C1_pulses.json"
        source = [(root if tag=="CA1" else root/"exact")/f] if root else []
        obj = pair(f,source,write)
        assert set(obj)=={"tag","keys","gold","pred","frame","events"}
        assert obj["tag"]==tag and obj["keys"]==["AU","AV","BU"]
        assert len(obj["frame"])==len(obj["events"])==14
        assert all(re.fullmatch(r"[A-Za-z ·]{1,16}",x) for x in obj["events"])
        ref = read(PUBLIC/"CAB"/f"CAB_{tag}_C1_result.json")["panels"]["1"]
        assert obj["gold"]==list(map(int,ref["gold"][:3]))
        assert obj["pred"]==list(map(int,ref["answer"]["full"][:3]))
        for i,(a,b,c) in enumerate(obj["frame"]):
            if i<10:
                assert a==b
            if i<8:
                assert a==c
            for item in (a,b,c):
                assert set(item)=={"links","nodes","voltage","stored","scores"}
                assert len(item["links"])<=32 and len(item["nodes"])==80 and len(item["scores"])==3
                assert all(0<=j<80 and 0<=k<80 and math.isfinite(x) for j,k,x in item["links"])
                assert all(math.isfinite(x) for x in item["nodes"]+item["scores"])
                assert abs(sum(item["scores"])-1)<.0001
        assert [max(range(3),key=v["scores"].__getitem__) for v in obj["frame"][-1]]==obj["pred"]
    print("Checked both fixed first-three-case CAB illustrations against the saved outputs.")


def inputs(root,write):
    path = OUT/"source_digests.json"
    if root:
        for tag in ("CA1","CW1"):
            expected = read(PUBLIC/"CADx"/f"{tag}_starts_result.json")
            for original,field in ((root,"first"),(root/"native","second")):
                source = read(original/f"{tag}_hashes.json")
                assert {k:r[field] for k,r in expected.items()}==source
        values = {}
        for file in ("practice.json","panels.json"):
            value = normalized(read(root/file)).encode("utf-8")
            values[file] = hashlib.blake2b(value,digest_size=16).hexdigest()
        if write:
            record(path,values)
        assert read(path)==values
        print("Private corpus fingerprints and both original initialization lists matched.")
    value = read(path)
    assert set(value)=={"practice.json","panels.json"}
    assert all(re.fullmatch(r"[0-9a-f]{32}",v) for v in value.values())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--compare",action="store_true")
    opt = p.parse_args()
    assert __debug__
    work = Path(os.environ["CIRCUIT_WORK"]) if opt.compare or opt.export else None
    for check in (lessons,restart,pulses,inputs):
        check(work,opt.export)
