"""Compare BARTER's intact decisions against a bound on identical predictions across opposite transfers.

Retrospective. No new fitting. Only valid for the independent primary questions.
No inference about the swapped duplicates, serial histories or held performance.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_cases as b
from barter_partial import signed,digest
from barter_counts import pin,rows,buckets,PARTS
from report import output

PREFIX="barterbound"
SOURCE=("fork","swap")
GROUPS=("detail","answer")
BINS=tuple((k+1,k+80)for k in range(0,b.STEPS,80))+((1,b.STEPS),)


def primitive(rows):
    # 2 independent situations x 2 different questions, each with a reversed twin.
    assert len(rows)==4
    checked=set()
    for i,event in enumerate(rows):
        twin=event["twin"]
        assert twin!=i and rows[twin]["twin"]==i
        a,z=event["history"],rows[twin]["history"]
        assert len(a)==len(z)==9 and b.bag(a[0][0])==b.bag(z[0][0])
        assert all(a[j][0]==z[j][0] for j in range(1,7))
        for j in (1,2,5,6):
            assert a[j][1]!=z[j][1]
        assert all(a[j][1]==z[j][1] for j in (3,4))
        assert (a[5][1],a[6][1])==(z[6][1],z[5][1])
        assert (a[1][1],a[2][1])==(z[2][1],z[1][1])
        checked.add(tuple(sorted((i,twin))))
    assert len(checked)==2


def minimum(errors):
    """Each wrong piece can cover at most one question pair and one world."""
    assert isinstance(errors,int) and errors>=0
    return max(0,4-errors),max(0,2-errors)


def private(home,arm):
    assert home.resolve()==home and arm in SOURCE
    d=home/"v2barter30"/"1"/arm/"fit"
    assert d.resolve()==d
    check,warm,finish=[signed(d/(name+".json"))for name in ("check","pre","fit")]
    pre,last=[x["proof"]for x in (warm,finish)]
    cfg=check["proof"]["cfg"]
    assert cfg==pre["cfg"]==last["cfg"] and cfg["arm"]==arm and cfg["seed"]==1
    assert cfg["total"]==52775357 and cfg["adjust"]==1105920
    assert last["check"]==pre["check"]==check["digest"]
    assert pre["tape"]==last["tape"][:110]and len(last["tape"])==b.STEPS and last["replayed"]==10
    for n,fit in ((100,pre),(640,last)):
        path=d/f"step{n}.json"
        assert path.resolve()==path
        m=json.loads(path.read_bytes())
        assert m==fit["mark"]and m["at"]==n and m["file"]==digest(d/f"step{n}.pt")
        assert m["rows"]==pin(last["tape"][:n]) and m["model"]==last["tape"][n-1]["model"]
    tag=dict(seed=1,arm=arm)
    data=[]
    for row in last["tape"]:
        assert sum(row["hit_"+k]for k in PARTS)==row["correct"]
        assert sum(row[k]for k in PARTS)==row["pieces"]
        raw={k:row[k]for k in ("sample","pieces","live","detail","answer","hit_detail","hit_answer")}
        data.append(dict(**tag,step=row["j"],**raw,proof=pin(row)))
    return (dict(**tag,parent=cfg["parent"],course=cfg["source"]["course"],check=check["digest"],
          pre=warm["digest"],fit=finish["digest"],earlier=pre["mark"]["file"],later=last["mark"]["file"],
          model=last["author"],replayed=last["replayed"],data=pin(data)),data)


def reduce_group(seed,arm,series,k,start,end):
    assert k in GROUPS and 1<=start<=end<=b.STEPS
    window=series[start-1:end]
    n=end-start+1
    assert len(window)==n
    positions=sum(s[k]for s in window)
    errors=[s[k]-s["hit_"+k]for s in window]
    check=[minimum(x)for x in errors]
    return dict(seed=seed,arm=arm,group=k,lo=start,hi=end,updates=n,pieces=positions,errors=sum(errors),
                correct=positions-sum(errors),blind_max=positions-4*n,above=sum(e<4 for e in errors),
                equal=sum(e==4 for e in errors),below=sum(e>4 for e in errors),
                pairs=4*n,min_pairs=sum(u[0]for u in check),worlds=2*n,min_worlds=sum(u[1]for u in check),
                perfect_steps=errors.count(0),receipt=pin(window))


def assess(origins,tape):
    tasks=buckets(tape,"seed","arm")
    assert [(r["seed"],r["arm"])for r in origins]==list(tasks)==[(1,k) for k in SOURCE]
    course=b.audit(1)
    for step in range(1,b.STEPS+1):primitive(b.lesson(1,step))
    assert len({r["parent"]for r in origins})==1
    reference=[]
    out=[]
    for src in origins:
        arm=src["arm"]
        data=tasks[1,arm]
        assert src["course"]==course and len(data)==b.STEPS and src["replayed"]==10
        assert pin(data)==src["data"]
        assert sum(s["pieces"]for s in data)==132856 and sum(s["live"]for s in data)==848503
        for j,s in enumerate(data,1):
            assert s["step"]==j and all(0<=s["hit_"+k]<=s[k]for k in GROUPS)
        common=[(s["sample"],s["pieces"],s["live"],s["detail"],s["answer"])for s in data]
        if not reference:reference=common
        assert common==reference
        out.extend(reduce_group(1,arm,data,k,x,y)for x,y in BINS for k in GROUPS)
    # Optional cross-check once the full BARTER replays enter the main publication.
    parent={(q["seed"],q["arm"],q["step"]):q for q in rows("steps","barter")}
    if parent:
        for s in tape:
            if (s["seed"],s["arm"],1)in parent:
                t=parent[s["seed"],s["arm"],s["step"]]
                assert all(t[k]==v for k,v in s.items())
    return out


def main(paths):
    if paths:
        assert len(paths)==1
        origins=[]
        tape=[]
        for arm in SOURCE:
            info,data=private(Path(paths[0]),arm)
            origins.append(info)
            tape+=data
        summary=assess(origins,tape)
        for k,z in (("origins",origins),("tape",tape),("summary",summary)):
            old=list(rows(k,PREFIX))
            if old:assert old==z
            else:
                for i in range(0,len(z),480):output(f"{PREFIX}_{k}_{i//480+1:03d}.csv",z[i:i+480])
    data=assess(*[list(rows(k,PREFIX))for k in ("origins","tape")])
    assert data==list(rows("summary",PREFIX))
    for x in data:
        if x["hi"]==b.STEPS:
            print("BARTER bound",*[x[k]for k in ("arm","group","updates","correct","blind_max","pieces",
                                               "above","min_pairs","min_worlds","perfect_steps")])


if __name__=="__main__":main(sys.argv[1:])
