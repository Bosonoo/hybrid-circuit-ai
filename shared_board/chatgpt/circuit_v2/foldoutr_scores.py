"""Foldout revision. Summarise unlabelled adaptation, losses and paired controls."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

ARMS=("wide","prose","shuffled","shift","keys","keyshuffle","gone","swap","card")
CASES=(("common",384),("novel",384),("retained",96),("later",3))
PRIMARY=(("prose","shuffled"),("keys","keyshuffle"))


def stamp(data):return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def bits(values):
    assert set(values)<={0,1}and len(values)==867
    return format(sum(d<<i for i,d in enumerate(values)),"0217x")


def totals(rows,name):
    output=[x["results"][name]for x in rows]
    exact=[z[1]for z in output]
    ids=[z[2]for z in output]
    base=[x["results"]["wide"]for x in rows]
    assert len(output)==867 and len({(z["form"],z["j"],z["q"],z["d"])for z in rows})==867
    assert all(0<=t[0]<=r["size"]and t[1]==int(t[0]==r["size"])and len(t[3])==64 for t,r in zip(output,rows,strict=True))
    assert all(t[1]<=t[2]for t in output)
    edits=sum(a[3]!=b[3]for a,b in zip(base,output,strict=True))
    groups=defaultdict(dict)
    for case,z in zip(rows,output,strict=True):
        if case["form"]in ("common","novel"):groups[case["form"],case["j"],case["q"]][case["d"]]=z[3]
    assert len(groups)==192 and all(set(a)=={0,1,2,3} for a in groups.values())
    unique=[len(set(a.values())) for a in groups.values()]
    d=dict(n=len(rows),match=sum(exact),pieces=sum(ids),total=sum(x["size"] for x in rows),
        characters=sum(t[0]for t in output),quartets=len(groups),distinct=unique.count(4),merged=unique.count(1),
        device=sum(u[k]!=u[k^1]for u in groups.values() for k in (0,2)),
        job=sum(u[k]!=u[k^2]for u in groups.values() for k in (0,1)),different=edits,
        improved=sum(t[2]>b[2]for b,t in zip(base,output,strict=True)),
        damaged=sum(t[2]<b[2]for b,t in zip(base,output,strict=True)),
        unseen=sum(x["absent"] for x in rows),omissions=sum(x["absent"]>0 for x in rows),
        missed=sum(x["absent"]>0 and not y for x,y in zip(rows,ids,strict=True)),
        symbols=bits(exact),correct=bits(ids),order=stamp(output),controls=867)
    for task,n in CASES:
        batch=[y for x,y in zip(rows,ids,strict=True)if x["form"]==task]
        assert len(batch)==n
        d[task]=sum(batch)
    return d


def inspect(seed,face,data):
    root=Path("v2foldoutr"+str(seed))
    name=root/("support%d.json"%face)
    if not(report.DATA/name).exists():return
    support=report.read(name)
    mark=report.FILES[name.as_posix()]
    key=dict(seed=seed,face=face)
    assert support["seed"]==seed and support["face"]==face
    for arm,details in support["pairs"].items():
        assert details["size"]==(95*129+95)*4
        data["views"].append(dict(**key,arm=arm,**details,source=mark,modules=stamp(support["code"])))
    records={}
    for layout in (face,0,1):
        tag="%d_%d.json"%(face,layout)
        path=root/("answer"+tag)
        back=root/("verified"+tag)
        if not(report.DATA/back).exists():continue
        outcomes=report.read(path)
        proof=report.read(back)
        assert outcomes["seed"]==seed and outcomes["face"]==face and outcomes["layout"]==layout
        assert outcomes["support"]==mark and proof==dict(digest=report.FILES[path.as_posix()],order="reversed")
        data["runs"].append(dict(**key,layout=layout,from_view=mark,source=proof["digest"],
                           restored=report.FILES[back.as_posix()],n=len(outcomes["rows"])))
        for arm in ARMS:
            entry=totals(outcomes["rows"],arm)
            data["results"].append(dict(**key,layout=layout,arm=arm,**entry))
            records[layout,arm]=entry
        assert records[layout,"gone"]==records[layout,"wide"]
        assert records[layout,"card"]["pieces"]==867
    if len(records)!=27:return
    for arm,control in PRIMARY:
        new=records[face,arm]
        sham=records[face,control]["pieces"]
        net=new["pieces"]-sham
        old=sum(records[pos,arm]["damaged"]for pos in (0,1))
        ok=(new["match"]==new["pieces"]==867 and new["distinct"]==192 and
            old==0 and net>=.50*867 and all(records[pos,arm]["match"]==867 for pos in (0,1)))
        data["decision"].append(dict(**key,arm=arm,baseline=records[face,"wide"]["pieces"],
            new=new["pieces"],contrast=sham,gain=net,old_damage=old,
            shifted=records[face,"shift"]["pieces"],donor=records[face,"swap"]["pieces"],passed=int(ok)))


def emit():
    data=defaultdict(list)
    for seed in (1,2,3):
        for face in (2,3,4,5):inspect(seed,face,data)
    for name,items in data.items():
        report.output("foldoutr_"+name+".csv",items)
    print("FOLDOUTR",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
