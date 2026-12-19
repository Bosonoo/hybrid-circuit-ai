"""Whole-layout optical scores and separate raw key edges, each checked from currents."""
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def count(block,mode):
    n=block["n"]
    table={}
    wrong=missing=0
    smallest=1.
    largest=0.
    for r in block["rows"]:
        i,f=r["i"],r["focus"]
        assert i in range(n) and f in range(4)
        assert r["mode"]==block["mode"]
        want=0 if r["target"]<0 else 1+int(r["target"]==f)
        assert want==r["wanted"] and bool(want)==(block["mode"]==0)
        row=r[mode]
        v=row["currents"]
        assert len(v)==3 and abs(sum(v)-1.)<1.e-5 and all(0<=x<=1. for x in v)
        peaks=[k for k in (1,2) if v[k]>=.65]
        fired=peaks[0] if peaks else 0
        assert len(peaks)<=1 and fired==row["edge"]
        smallest=min(smallest,v[want])
        largest=max([largest]+[v[k] for k in (1,2) if k!=want])
        seq=table.setdefault(i,{})
        assert f not in seq
        seq[f]=(fired==want,r["target"],r["initial"])
        wrong+=int(fired>0 and fired!=want)
        missing+=int(fired==0 and want>0)
    assert len(table)==n
    for seq in table.values():
        assert len(seq)==4 and len({v[1:] for v in seq.values()})==1
    correct=sum(all(z[0] for z in seq.values()) for seq in table.values())
    required=math.ceil(n*(.95 if block["dim"] else .99)) if block["mode"]==0 else n
    return dict(n=n,complete=correct,correct=4*n-wrong-missing,wrong=wrong,missing=missing,
                minimum=smallest,undesired=largest,passed=wrong==0 and correct>=required)


def audit(path):
    name=path.parent.name
    data=report.read(path.relative_to(report.DATA))
    assert not (data["os_input"] or data["updates"] or data["usd"]) and data["minimum"]==.65
    assert data["sha256"]==hashlib.sha256((report.DATA/data["checkpoint"]).read_bytes()).hexdigest()
    assert len(data["scores"])==33
    for key,detail in data["scores"].items():
        panel=report.read(Path(name)/(key+".json"))
        assert panel["key"]==key
        if key.startswith("atlas"):
            assert panel["origin"]==21810197+20011*int(key[5:])+500608 and panel["n"]==8
            family="atlas"
        else:
            origin,condition,family=key.split("-")
            assert int(origin) in (23400011,23450057) and panel["origin"]==int(origin)
            assert panel["n"]==128 and panel["dim"]==(condition=="dim")
            assert panel["mode"]==("valid","absent","duplicate","no_border","two_borders").index(family)
        for k in ("fixed","spatial"):
            row=count(panel,k)
            assert row["wrong"]+row["missing"]==detail[k]
            yield dict(seed=data["seed"],kind=k,family=family,dim=panel["dim"],origin=panel["origin"],
                       condition=key,**row)


def emit():
    rows=[r for p in sorted(report.DATA.glob("v2outline?/outline.json")) for r in audit(p)]
    if not rows:
        return
    groups=defaultdict(list)
    for r in rows:
        groups[(r["seed"],r["kind"],r["family"],r["dim"])].append(r)
    summary=[]
    for (seed,part,test,dim),batch in sorted(groups.items()):
        assert len(batch)==(13 if test=="atlas" else 2)
        summary.append(dict(seed=seed,kind=part,family=test,dim=dim,passed=all(r["passed"] for r in batch),
            **{k:sum(r[k] for r in batch) for k in ("n","complete","correct","wrong","missing")},
            minimum=min(r["minimum"] for r in batch),undesired=max(r["undesired"] for r in batch)))
    report.output("outline.csv",summary)
    report.output("outline_panels.csv",rows)


if __name__=="__main__":
    emit()
