"""Read the changed outputs alongside the opposing network, without a model.

The log of changes is evidence from the second forward pass. That evidence
is needed here. This recount does not certify that no changes were missed.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import sys

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import fourcorners_cases as first
import fourcornersr


def load(name):
    with (BASE/"metrics"/name).open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f))


def recount():
    records=load("paper_numerics_001.csv")
    changes=load("paper_numeric_changes_001.csv")
    endpoints={(r["panel"],r["arm"]):r for r in records}
    assert len(endpoints)==len(records)==72
    counts=Counter()
    trace={}
    for r in changes:
        if r["reverse"]=="1":
            continue
        k=(r["panel"],r["arm"],r["split"],int(r["i"]),int(r["j"]))
        assert k not in trace and r["out32"]!=r["out64"]
        trace[k]=int(r["out64"])
        counts[k[:2]]+=1
    assert all(counts[k]==int(rec["switches"]) for k,rec in endpoints.items())
    assert 2*len(trace)==len(changes)
    print("Endpoint digest",sha256("".join(r["digest"] for r in records).encode()).hexdigest())
    left={}
    for c,prefix,panels in [(first,"fourcorners","GHI"),(fourcornersr.design(),"fourcornersr","JKL")]:
        stems=sorted((BASE/"metrics").glob(f"factortable_{prefix}_letters_*.csv"))
        lookup={(str(t),str(s)):letter+str(1+k) for letter,t in zip(panels,c.TABLES,strict=True)
                for k,s in enumerate(c.STARTS)}
        chunks={}
        for path in stems:
            for r in load(path.name):
                panel=lookup[r["table"],r["seed"]]
                key=(panel,r["arm"],r["split"])
                slot=chunks.setdefault(key,{})
                stripe=int(r["stripe"])
                assert stripe not in slot and int(r["step"])==8000
                slot[stripe]=r["choices"]
        assert len(chunks)==396
        matrix={}
        for key,ch in chunks.items():
            seq="".join(ch[i] for i in range(len(ch))).replace(".","")
            assert len(seq)==115**2
            matrix[key]=seq
        for r in changes:
            panel,arm,split=r["panel"],r["arm"],r["split"]
            if panel[0] not in panels:
                continue
            t=c.TABLES[panels.index(panel[0])]
            assert str(t)==endpoints[panel,arm]["table"]
            cards=c.full(t)
            i,j=int(r["i"]),int(r["j"])
            a,b=(j,i) if int(r["reverse"]) else (i,j)
            address=cards[300+a][0],cards[300+b][1]
            assert address==(int(r["row"]),int(r["col"]))
            alt=arm.replace("left","right") if arm.startswith("left") else arm.replace("right","left")
            pair=[]
            for who in (arm,alt):
                target=next(z for deck in c.decks(t,who,True) for u,w,z in deck if (u,w)==address)
                y0=ord(matrix[panel,who,split][i*115+j])-97
                y1=trace.get((panel,who,split,i,j),y0)
                if who==arm:
                    assert (y0,y1,target)==tuple(int(r[k]) for k in ("out32","out64","goal"))
                    assert (y0==target,y1==target)==(bool(int(r["old"])),bool(int(r["new"])))
                pair.append((y0,y1,target))
            if r["old"]!=r["new"] or r["kind"]=="edited":
                print(panel,split,i,j,r["kind"],r["extensions"],pair)
            k=panel,arm,split,i,j,r["reverse"]
            assert k not in left
            left[k]=tuple(all(item[col]==item[2] for item in pair) for col in (0,1))
    assert len(left)==len(changes)
    print("Joint transitions",sorted(Counter(left.values()).items()))
    return left


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    recount()
