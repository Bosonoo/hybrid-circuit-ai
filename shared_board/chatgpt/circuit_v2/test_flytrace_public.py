"""FLYTRACE. Partition order errors in already published predictions. Standard library only."""
from collections import defaultdict,Counter
from pathlib import Path
from itertools import combinations
import csv,hashlib,sys,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table,M
from test_flyswap_public import answer

OP=tuple(combinations(range(6),2))
FILE=M/"flytrace_modes_001.csv"


def move(p,changes):
    for k in changes:
        if k>=15:continue
        l,r=OP[k]
        if p==l:p=r
        elif p==r:p=l
    return p


def annotate(a,b,x,y):
    assert a[:-3]==b[:-3] and sorted(a[-3:])==sorted(b[-3:])
    assert len(x)==len(y)==6
    q=Counter()
    q["groups"]=1
    expected=[]
    for events,got in ((a,x),(b,y)):
        wanted=[move(j,events) for j in range(6)]
        assert wanted==[answer(j,events) for j in range(6)]
        assert sorted(wanted)==list(range(6))
        good=[i==j for i,j in zip(wanted,got)]
        q["right"]+=sum(good)
        if -1 in got:k="tied_map"
        elif len(set(got))<6:k="collision"
        elif got==wanted:k="exact"
        else:k="permutation"
        q[k]+=1
        expected.append(wanted)
    assert sum(j!=k for j,k in zip(*expected))==3
    for j,(u,v) in enumerate(zip(x,y)):
        prior=move(j,a[:-3])
        if min(u,v)<0:
            q["tied_pair"]+=1
            continue
        l=move(u,reversed(a[-3:]))
        r=move(v,reversed(b[-3:]))
        assert (l==prior)==(u==expected[0][j])
        assert (r==prior)==(v==expected[1][j])
        if l==r:
            if l==prior:q["both"]+=1
            elif u!=v:q["shared_change"]+=1
            else:q["shared_same"]+=1
        elif prior in (l,r):q["one"]+=1
        else:q["neither"]+=1
    q["whole"]=int(q["both"]==6)
    return q


def examine(study,panel,seed,arm,events,output):
    assert set(output)<=set("abcdefx")and len(output)==len(events)*6
    q=Counter()
    for j in range(0,len(events),2):
        begin=6*j
        values=list(map("abcdef".find,output[begin:begin+12]))
        q.update(annotate(events[j],events[j+1],values[:6],values[6:]))
    m=q["groups"]
    assert 2*m==sum(q[k] for k in ("exact","collision","permutation","tied_map"))
    assert 6*m==sum(q[k]for k in ("both","shared_change","shared_same","one","neither","tied_pair"))
    assert q["whole"]<=q["exact"]//2 and q["right"]>=q["both"]*2+q["one"]
    assert q["right"]<=q["both"]*2+q["one"]+q["tied_pair"]
    assert q["right"]==sum(v=="abcdef"[answer(j%6,events[j//6])]for j,v in enumerate(output))
    d=hashlib.sha256()
    for row in events:d.update(bytes(row))
    d.update(output.encode("ascii"))
    return dict(study=study,panel=panel,seed=seed,arm=arm,
        **{k:q[k] for k in ("groups","whole","right","exact","permutation","collision","tied_map",
                            "both","shared_change","shared_same","one","neither","tied_pair")},
        digest=d.hexdigest())


def collect():
    rows=[]
    seen={}
    for study,key in (("flypulse","trials"),("flyfold","outputs")):
        plans=defaultdict(list)
        for r in table(study,"events"):
            assert r.get("j",r.get("order"))==len(plans[r["panel"]])
            plans[r["panel"]].append([int(x) for x in r["changes"][1:].split("_")])
        for z in table(study,key):
            if z.get("condition","base")!="base":continue
            n=z["panel"]
            assert len(plans[n])==(128 if n=="long"else 256)
            row=examine(study,n,z["seed"],z["arm"],plans[n],z["answers"])
            k=n,z["seed"],z["arm"]
            if k in seen:
                assert study=="flyfold"and row["digest"]==seen[k]
                continue
            seen[k]=row["digest"]
            rows.append(row)
    assert sum(row["study"]=="flypulse" for row in rows)==45
    return rows


def pack():
    out=io.StringIO()
    rows=collect()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def emit():
    blob=pack()
    assert FILE.parent.resolve()==Path(__file__).resolve().parent/"metrics"
    if FILE.exists():
        prev=FILE.read_bytes()
        assert blob.startswith(prev)or set(prev.splitlines())<=set(blob.splitlines())
        if prev==blob:return
    FILE.write_bytes(blob)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["--build"]:emit()
    else:assert sys.argv[1:]==["--public"]
    blob=pack()
    assert FILE.read_bytes()==blob
    print("FLYTRACE",len(blob.splitlines())-1,hashlib.sha256(blob).hexdigest())
