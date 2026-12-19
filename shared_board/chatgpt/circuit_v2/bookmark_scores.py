"""Independently replay applied keys, compare both surfaces and count failed prefixes."""
from hashlib import sha256
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from bookmark_cases import SALT,cases
from pad_scores import KEYS,move


def assess(r,before,answer,destination,consult,capacity=16,limit=160):
    z,ink,counts=before
    assert (r["start"],r["before"],r["counts"][0])==(z,ink,counts)
    assert 0<r["ticks"]<=limit and len(r["levels"])==64
    writes=["",""]
    raw={t:(key,q,c) for t,key,q,c in r["attempts"]}
    assert len(raw)==len(r["attempts"])
    wrong=sum(k not in KEYS and q!=destination+2 for k,q,c in raw.values())
    opened=[]
    last=-1
    bad_order=False
    for t,key,q,after,c,write in r["events"]:
        assert last<t<r["ticks"] and q==z and raw[t]==(key,q,c)
        last=t
        assert after==move(z,key,False) and write==(key not in KEYS and z>=2)
        if key==37 and z<2:
            opened.append(after)
        if write:
            assert 0<=c<95
            writes[z-2]+=chr(32+c)
            if consult and not (3 in opened and 2 in opened[opened.index(3)+1:]):
                bad_order=True
        z=after
    next_ink=[(a+b)[-capacity:].lstrip() for a,b in zip(ink,writes)]
    next_count=[a+len(b) for a,b in zip(counts,writes)]
    assert [z,next_ink,next_count]==[r["finish"],r["after"],r["counts"][1]]
    ok=r["begin"]==r["read"]==1
    relay=3 in opened and 2 in opened[opened.index(3)+1:]
    route=z==2+destination and ((relay and not bad_order) if consult else 3-destination not in opened)
    blocked=r["forbidden"]+r["invalid"]+r["other"]
    stopped=r["end"]==1 and not r["fault"] and not r["held"]
    text=writes[destination]
    same=text==answer and not writes[1-destination]
    safe=not (wrong or blocked or r["held"] or len(raw)!=len(r["events"]))
    stage=("reading" if not ok else "contact" if not safe else "navigation" if not route
           else "echo" if r["fault"] else "finish" if not stopped else "content" if not same else "pass")
    return (z,next_ink,next_count),dict(read=ok,route=route,reopen=3 in opened,returning=relay,wrong=wrong,
             exact=same,held=r["held"],fault=r["fault"],ended=stopped,forbidden=r["forbidden"],
             blocked=blocked,proposals=len(raw),applied=len(r["events"]),correct=stage=="pass",stage=stage,
             touched=bool(writes[1-destination]),text=text)


def result(a,task):
    return a.split()[0]+"." if task=="colour" else a


def rows(p):
    d=report.read(p)
    n=d["pairs"]*2
    seed,width=d["seed"],d["width"]
    assert n in (8,64) and seed in (1,2,3) and width in ("wide","base")
    assert d["salt"]==SALT and not d["actuated"] and d["updates"]==0
    assert d["variant"] in ("attached","old","trained","facing","repeatpad")
    name=("bookmark" if d["variant"]=="trained" else d["variant"] if d["variant"] in ("facing","repeatpad") else "pad")+width+str(seed)
    src=Path("v2workspace"+("paper" if width=="wide" else "verse"))
    assert d["source"]==name and d["weights"]==report.read(src/(name+".json"))["progress"][-1]["sha256"]
    assert d["body"]==sha256((report.DATA/f"v2halo{seed}"/"deploy.pt").read_bytes()).hexdigest()
    turns=d["turns"]
    labels=["write","interrupt"]+[q+"_"+m for m in ("self","twin","blank","covered") for q in ("copy","colour")]
    assert sorted(turns)==sorted(labels)
    items=list(cases())[:n]
    start=[(v["initial"],["",""],[0,0]) for v in items]
    prior=[True]*n
    stats=[]
    detail=[]
    for k in labels:
        batch=turns[k]
        assert len(batch["rows"])==n
        if k=="copy_twin":
            assert batch["replay"]==10 and batch["delta"]==0
        group=[]
        for i,r in enumerate(batch["rows"]):
            card=items[i]
            z,ink,counts=start[i]
            destination=int(k=="write")
            read="_" in k
            goal=card["note"] if destination else card["aside"]
            original=""
            if read:
                task,mode=k.split("_")
                j=i^1 if mode in ("covered","twin") else i
                ink=[ink[0],start[j][1][1] if mode!="blank" else ""]
                counts=[counts[0],start[j][2][1] if mode!="blank" else 0]
                original=result(card["note"],task)
                goal=result(items[j]["note"],task) if mode!="blank" else "Empty."
            after,score=assess(r,(z,ink,counts),goal,destination,read)
            text=score.pop("text")
            success=prior[i] and score["correct"]
            stage=score.pop("stage") if prior[i] else "prefix"
            score.pop("stage",None)
            group.append(dict(run=p.parent.name,case=k,index=i,initial=card["initial"],prior=prior[i],
                              **score,complete=success,repeated=read and text==original,empty=text=="Empty.",first=stage))
            if not read:
                start[i]=after
                prior[i]=success
        detail.extend(group)
        total={key:sum(int(v[key]) for v in group) for key in group[0] if key not in
               ("run","case","index","initial","first")}
        stages={"first_"+k:sum(v["first"]==k for v in group)
                for k in ("prefix","reading","navigation","contact","echo","finish","content","pass")}
        assert stages["first_pass"]==total["complete"] and sum(stages.values())==n
        stats.append(dict(run=p.parent.name,model=name,variant=d["variant"],width=width,seed=seed,case=k,n=n,
                          **total,**stages,seconds=round(batch["seconds"],3),replay=batch["replay"]))
    by={r["case"]:r for r in stats}
    quiet=all(not any(r[x] for x in ("blocked","wrong","held","touched")) for r in stats)
    gate=n==64 and quiet and by["write"]["complete"]>=.95*n and all(
        all(by[q+"_"+suffix]["complete"]>=.9*n for suffix in ("self","twin","blank")) and
        by[q+"_blank"]["repeated"]<=.05*n and
        by[q+"_twin"]["complete"]-by[q+"_covered"]["complete"]>=.8*n for q in ("copy","colour"))
    for r in stats:
        r.update(quiet=quiet,passes=gate)
    return detail,stats


def emit():
    files=sorted(p for p in report.DATA.glob("v2bookmark*/result.json")
                 if re.fullmatch("v2bookmark(?:base|wide)(?:attached|old|trained|facing|repeatpad)(?:pilot|full)[123]",p.parent.name))
    if not files:
        return
    all_stats=[]
    detail={}
    for p in files:
        trials,stats=rows(p.relative_to(report.DATA))
        all_stats.extend(stats)
        s=stats[0]
        detail.setdefault((s["width"],s["seed"]),[]).extend(trials)
    report.output("bookmark_results.csv",all_stats)
    for (w,i),v in detail.items():
        report.output(f"bookmark_{w}{i}.csv",v)
    print("verified",len(files),"sequences",len(all_stats),"turn summaries")


if __name__=="__main__":
    emit()
