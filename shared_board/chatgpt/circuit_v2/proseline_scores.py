"""PROSELINE. Run with Python alone to recount the public ordinary SCRIPTORIUM trials."""
from collections import defaultdict,Counter
from pathlib import Path
import csv
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
ROOT=Path(__file__).resolve().parent/"metrics"
PARTS=("carry","fresh","return","single")
SKILL=("valid","first100","late","varied","share","separate")
CONTENT=("late_item","any_item","any_job")
ANSWERS=("name","object","role")
SCALE=60  # LCM of 1..6


def read(root,what):
    for p in sorted(root.glob("scriptorium_roll_"+what+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)


def tag(row):
    return row["actor"],int(row["seed"]),row["course"],row["engine"]


def grade(x):
    assert x["long"]==int(x["words"]>=1200)
    assert x["long_done"]==x["long"]*x["stopped"]
    assert x["over"]==int(20*x["name_count"]>x["words"])
    assert x["late_item"]<=x["any_item"] and x["late"]<=x["valid"]
    y=dict(x,share=1-x["over"],separate=1-x["twin"])
    bits=sum((1-y[k])<<j for j,k in enumerate(SKILL))
    assert 0<=bits<(1<<6)
    assert (int(not bits)*y["long_done"])==x["screen"]
    assert x["ready"]==x["screen"]*x["name"]*x["object"]
    could=x["screen"]*x["late_item"]*x["any_job"]*x["any_item"]
    assert x["complete"]==int(could and all(x[k] for k in ANSWERS))
    return dict(y,mask=bits,would=could)


def collect(root):
    items=defaultdict(dict)
    for r in read(root,"stories"):
        if r["part"] not in PARTS:
            continue
        k=tag(r)+(r["part"],)
        idx=int(r["j"]),int(r["draw"])
        assert idx not in items[k] and re.fullmatch("[0-9a-f]{64}",r["proof"])
        z={key:int(v) for key,v in r.items() if key not in ("actor","seed","course","engine","part","proof")}
        items[k][idx]=grade(z)
    verified=defaultdict(dict)
    proof=defaultdict(list)
    for p in read(root,"panels"):
        if p["part"] not in PARTS or p["restarted"]!="1":
            continue
        ident=tag(p)
        k=ident+(p["part"],)
        src=items[k]
        assert set(src)=={(j,d) for d in (0,1) for j in range(12)} and int(p["n"])==24
        assert re.fullmatch("[0-9a-f]{64}",p["restart"])
        for col in src[0,0]:
            if col in ("j","draw","mask","would","share","separate"):
                continue
            assert sum(z[col] for z in src.values())==int(p[col]),(k,col)
        for key,pair,gate in (("ready","both","gate"),("complete","strict_pairs","strict")):
            n=sum(src[j,0]["different"]*src[j,0][key]*src[j,1][key] for j in range(12))
            assert n==int(p[pair]) and int(p[gate])==int(n>=6 and int(p[key])>=16)
        assert p["part"] not in verified[ident]
        verified[ident][p["part"]]=list(src.values())
        proof[ident].append(p["restart"])
    for ident in sorted(verified):
        assert len(set(proof[ident]))==1 and set(verified[ident])==set(PARTS)
        yield ident,verified[ident],proof[ident][0]


def divide(items):
    cases=[x for x in items if x["long_done"]]
    failed=[x for x in cases if x["mask"]]
    masks=Counter(x["mask"] for x in failed)
    shared={}
    for b,k in enumerate(SKILL):
        affected=[x for x in failed if x["mask"]&(1<<b)]
        points=sum(SCALE//x["mask"].bit_count() for x in affected)
        shared[k]=dict(missed=len(affected),only=masks[1<<b],shared60=points,
                   failed=len(failed),ended=len(cases),of=len(items))
    assert sum(x["shared60"] for x in shared.values())==SCALE*len(failed)
    return masks,shared


def count(items):
    left=items
    drops={}
    for k in ("long","stopped",*SKILL,*CONTENT,*ANSWERS):
        left=[x for x in left if x[k]]
        drops["through_"+k]=len(left)
    total={k:sum(y[k] for y in items) for k in ("words","valid","stopped","long","long_done",
        "screen","ready","complete","would","any_item","any_job","late","late_item",*ANSWERS)}
    assert total["complete"]==len(left)
    assert total["would"]==drops["through_any_job"]
    assert total["screen"]==drops["through_separate"]
    assert total["long_done"]==drops["through_stopped"]
    overlaps={}
    for mention,answer in (("any_item","object"),("any_job","role"),("late","name"),("late_item","object")):
        overlaps[mention+"_answered"]=sum(z[mention]*z[answer] for z in items)
    return dict(n=len(items),**total,**overlaps,**drops)


def measure(root=ROOT):
    t=defaultdict(list)
    for ident,v,restart in collect(root):
        info=dict(zip(("actor","seed","course","engine"),ident,strict=True))
        blocks={**v,"earlier":v["carry"]+v["fresh"],"held":v["return"]+v["single"]}
        for name,items in blocks.items():
            group=dict(**info,block=name)
            stats=count(items)
            t["totals"].append(dict(**group,**stats,receipt=restart))
            masks,shared=divide(items)
            for b in sorted(masks):
                missing="-".join(k for i,k in enumerate(SKILL) if (1<<i)&b)
                t["patterns"].append(dict(**group,mask=b,missed=missing,count=masks[b]))
            for k,z in shared.items():
                ahead=int(all(z["shared60"]>x["shared60"] for label,x in shared.items() if label!=k))
                target=int(ahead and 4*z["shared60"]>=SCALE*z["failed"] and z["only"]>=2)
                t["costs"].append(dict(**group,term=k,**z,ahead=ahead,focus=target))
    return t


def tables(root=ROOT):
    for name,rows in measure(root).items():
        for j in range(0,len(rows),900):
            yield "proseline_"+name+"_%02d.csv"%(1+j//900),rows[j:j+900]


def emit():
    import report
    for name,rows in tables():
        report.output(name,rows)
        print(name,len(rows))


def check(root=ROOT):
    n=0
    expected=set()
    for name,rows in tables(root):
        expected.add(name)
        with (root/name).open(encoding="utf-8-sig",newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in z.items()} for z in rows],name
        n+=len(rows)
    assert expected=={p.name for p in root.glob("proseline_*.csv")} and n>0
    print("Verified",len(expected),"tables and",n,"rows from public story measurements.")


if __name__=="__main__":
    check()
