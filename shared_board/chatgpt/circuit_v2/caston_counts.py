"""CASTON. Recount the exact-contact intervention. No trained weights needed."""
from collections import defaultdict
from pathlib import Path
import csv
import io
import random
import sys
import hashlib
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as w

ROOT=Path(__file__).resolve().parent/"metrics"
DRAWS=(1,2,3)
LOADS=(2,4,8,12)
KINDS=("move","transfer")
N=128
METHODS=("hold","add","residual")
ALL=7     # holder, inferred destination and unaffected second item's inferred destination
DIRECT=8  # separate, examiner-supplied holder query


def worlds(i):
    assert i in DRAWS
    r=random.Random(2001221+179*i)
    rows=[tuple(r.sample(pool,len(pool)) for pool in w.VOCAB) for _ in range(N)]
    assert len({tuple(t for group in row for t in group[:2]) for row in rows})==N
    return rows


def signature(i):
    return hashlib.sha256(json.dumps(worlds(i),separators=(",",":")).encode()).hexdigest()


def dump(rows):
    buf=io.StringIO(newline="")
    wr=csv.DictWriter(buf,fieldnames=tuple(rows[0]),lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    return buf.getvalue().encode("ascii")


def path(k):
    assert k in ("items","summary","decision","runs")
    return ROOT/("caston_"+k+"_001.csv")


def export(data):
    payload={path(k):dump(rows) for k,rows in data.items()}
    for p,b in payload.items():
        if p.exists():assert p.read_bytes().replace(b"\r\n",b"\n")==b,p.name
    for p,b in payload.items():
        if not p.exists():
            with p.open("xb") as f:f.write(b)


def pairs(record,method):
    return int((record["before"] & record[method] & ALL)==ALL)


def summarize(rows):
    panels=defaultdict(list)
    for x in rows:
        key=x["draw"],x["people"],x["change"]
        assert key[0] in DRAWS and key[1] in LOADS and key[2] in KINDS
        assert x["j"]==len(panels[key])
        for a in ("before","wrong","blank",*METHODS):
            assert 0<=x[a]<=15
        assert x["blank"]==0
        assert not ((x["before"]&x["hold"])&2)
        for a in METHODS:
            assert x[a+"_stale"] in (0,1)
            assert not (x[a]&2 and x[a+"_stale"])
        assert x["hold_stale"]==int(bool(x["before"]&2))
        panels[key].append(x)
    result=[]
    for i in DRAWS:
        for size in LOADS:
            twin=None
            for kind in KINDS:
                group=panels[i,size,kind]
                assert len(group)==N
                snap=[(g["before"],g["wrong"],g["blank"]) for g in group]
                if twin is not None:assert snap==twin
                twin=snap
                def hit(a,bit):
                    return sum((x[a]&bit)==bit for x in group)
                for a in METHODS:
                    p=sum(pairs(x,a) for x in group)
                    baseline=sum(pairs(x,"add") for x in group)
                    repairs=sum(pairs(x,a)>pairs(x,"add") for x in group)
                    spoils=sum(pairs(x,a)<pairs(x,"add") for x in group)
                    lost=sum(bool(x["before"]&4) and not (x[a]&4) for x in group)
                    assert p==baseline+repairs-spoils
                    if a=="hold":assert p==0 and lost==0
                    result.append(dict(draw=i,people=size,change=kind,rule=a,n=N,initial=hit("before",2),
                        before_all=hit("before",ALL),swapped=hit("wrong",2),empty=hit("blank",2),
                        holder=hit(a,1),implied=hit(a,2),other=hit(a,4),direct=hit(a,DIRECT),
                        changed_all=hit(a,ALL),paired=p,stale=sum(x[a+"_stale"] for x in group),
                        repairs=repairs,spoils=spoils,net=p-baseline,damaged=lost))
    tests=[]
    for i in DRAWS:
        z=[x for x in result if x["draw"]==i and x["rule"]=="residual"]
        small=[r for r in z if r["people"]==2]
        assert len(small)==2
        ok=all(r["initial"]>=122 and r["paired"]>=116 and r["net"]>=26
               and r["damaged"]<=3 for r in small)
        stress=any(r["people"]>=8 and r["paired"]<116 for r in z)
        tests.append(dict(draw=i,pass_two=int(ok),decline=int(stress)))
    return dict(summary=result,decision=tests)


def verify():
    v=[]
    with path("items").open(encoding="ascii",newline="")as f:
        for r in csv.DictReader(f):
            v.append({k:s if k=="change" else int(s) for k,s in r.items()})
    assert len(v)==N*len(KINDS)*len(LOADS)*len(DRAWS)
    out=summarize(v)
    for k,rows in out.items():
        assert dump(rows)==path(k).read_bytes().replace(b"\r\n",b"\n")
    runs=list(csv.DictReader(path("runs").open(encoding="ascii",newline="")))
    assert [int(r["draw"])for r in runs]==list(DRAWS)
    for i,r in zip(DRAWS,runs):
        assert r["deck"]==signature(i)
        assert r["evidence"]==hashlib.sha256(dump([u for u in v if u["draw"]==i])).hexdigest()
        for k in ("caston","caston_counts","loom_cell","loom_world"):
            # Accept either checkout newline convention.
            data=Path(__file__).with_name(k+".py").read_bytes().replace(b"\r\n",b"\n")
            assert r[k]==hashlib.sha256(data).hexdigest()
    print("CASTON numerical trials",len(v),"rows, repeated worlds across loads and changes",out["decision"])


if __name__=="__main__":
    assert not sys.flags.optimize
    verify()
