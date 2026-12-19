"""Compact reuse evidence. Full text and all lookup structures stay private."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def checked(record):
    name=record["run"]
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",name)
    assert set(record["audits"])==set(record["shards"]) and record["size"]==12
    parents=record["parents"]
    assert 1<=len(parents)<=3 and name==parents[0]["run"]
    for p in parents:
        src=list(report.DATA.glob("v2workspace*/"+p["run"]+".json"))
        assert len(src)==1 and sha256(src[0].read_bytes()).hexdigest()==p["source"]
    data=list(report.DATA.glob("v2workspace*/"+name+"_exam.json"))
    assert len(data)==1 and sha256(data[0].read_bytes()).hexdigest()==record["exam"]
    original=json.loads(data[0].read_bytes())
    assert original["sha256"]==record["output"]
    n=record["words"]
    assert n==len(re.findall(rb"[a-z]+",original["answers"][-1]["text"].encode().lower()))
    assert set(record["matches"])<=set(record["shards"])
    for k,d in record["audits"].items():
        assert re.fullmatch(r"[a-z]+_[0-9]{3}",k)
        source=report.DATA/"v2books"/"reuse12"/k/"manifest.json"
        assert sha256(source.read_bytes()).hexdigest()==d
    longest=0
    covered=set()
    for k,spans in record["matches"].items():
        for a,b in spans:
            assert 0<=a<b<=n and b-a>=12
            covered.update(range(a,b))
            longest=max(longest,b-a)
    return dict(run=name,windows=12,words=n,shards=len(record["shards"]),ended=record["ended"],
                longest_at_least_12=longest,covered=len(covered),fraction=len(covered)/max(1,n),
                manual=longest>24 or len(covered)>.10*n)


def emit():
    index={}
    for file in sorted(report.DATA.glob("v2reuse*/reuse.json")):
        record=report.read(file.relative_to(report.DATA))
        assert record["size"]==12
        for obs in record["items"]:
            row=checked(obs)
            assert index.setdefault(row["run"],row)==row
    if index:
        report.output("books_overlap.csv",list(index.values()))
        print("checked",len(index),"training overlap screens")


if __name__=="__main__":
    emit()
