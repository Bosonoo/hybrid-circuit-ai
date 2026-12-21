"""Score SELFREAD from independent sight, action and examiner receipts."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from coda_scores import correct,viewed,flow,fetch,motor,ROOT
from lookback_scores import evidence
from relevance_fit import folder as parent
from selfread_run import MODELS,settings,VARIANT,digest,folder
from selfread_cases import ASK,EXAMS,SIZE,pairs,cases,sig


def start_result(home,r):
    title="open%02d"%r["index"]
    path=home/(title+".json")
    x=fetch(path)
    log=x["entries"]
    good=flow(log,"intro")*correct(log,"write",r["origin"])
    return digest(path),good,int(bool(x["saved"]))


def assess(p,step,roles,e,info):
    out=step["entries"]
    page=out["own"]
    trial=step["probe"]
    assert page["visible"]==trial["image"]==e["image"]
    assert page["initial"]==trial["route"] and page["first"]==trial["choice"]
    for label in ("direct","offered"):
        x=trial[label]
        if x:
            assert x["exact"]==int(x["stop"] and x["answer"]==sig(roles[0]["origin"]))
        assert e[label]==x.get("exact",0)
    if page["page_calls"]:
        n=page["appeared"]
        assert n>=0
        with np.load(p,allow_pickle=False) as w:
            for k in ("own_twin","own_empty"):
                assert out[k]["visible"]==page["visible"] and out[k]["appeared"]==n
                assert out[k]["first"]==page["first"] and out[k]["initial"]==page["initial"]
                assert np.array_equal(w["own"][:n],w[k][:n])
    eligible=e["eligible"]
    known=eligible*e["direct"]
    need=eligible*(1-e["direct"])*e["offered"]
    got=eligible*correct(out,"own",roles[0]["origin"],1)
    open_file=viewed(page)
    direct=int(page["first"]==1 and not page["page_calls"])
    right=need*got*open_file
    change=right*info*correct(out,"own_twin",roles[1]["origin"],1)*viewed(out.get("own_twin"))
    dark=right*correct(out,"own_empty","unknown",1)*viewed(out.get("own_empty"))
    user=(e["direct"] or e["offered"])
    score=dict(available=1,known=known,need=need,neither=eligible*(1-int(user)),
       chat=direct,file=open_file,proposed_file=int(page["first"]==3),
       wait=int(page["first"]==2),write=int(page["first"]==0),
       got=got,kept=known*got*direct,help=right,waste=known*open_file,seek=need*open_file,
       mistake=known*(1-got)*open_file,changed=change,unknown=dark,strict=change*dark,
       address=known*direct+need*open_file,always=eligible*e["offered"],
       edits=sum(int(0 in x["buttons"] or x["wrong"] or x["opened"]==0) for x in out.values()),
       stuck=sum(int(x["down"]) for x in out.values()))
    test=dict(choice=page["first"],confidence=trial["direct"]["least"],
              energy=sum(trial["strength"])/len(trial["strength"]),
              count=trial["direct"]["pieces"],answer=trial["direct"]["answer"],
              output=page["output"],ticks=page["ticks"])
    return score,test


def match(rows,left,right):
    original=rows[left]
    repaired=rows[right]
    assert original["known"] and repaired["need"]
    return dict(routed=original["chat"]*repaired["file"],
              paired=original["kept"]*repaired["help"],full=original["kept"]*repaired["strict"],
              contrast=repaired["strict"],fixed=repaired["help"])


def check(groups):
    n=len(groups)
    count={k:sum(r[k] for r in groups)
           for k in ("routed","paired","full","contrast","fixed","switched")}
    precise=int(n>=12 and count["paired"]*4>=3*n and count["full"]*4>=3*count["paired"]
                   and count["contrast"]*4>=3*count["fixed"])
    cause=int(n>=12 and count["switched"]*2>=n)
    return dict(matched=n,**count,selective=precise,influence=cause)


def panel(t,meta,source,base,rows,k,q,setup):
    p=base/(k+str(q))
    finished=p/"result.json"
    if not finished.exists():
        return
    tag=dict(**meta,panel=k,question=q)
    data=fetch(finished)
    assert data["setup"]==sig(setup)
    assert len(data["receipts"])==len(data["queue"])==SIZE
    first=[start_result(source/k,r) for r in rows]
    raw={}
    pairs0=[]
    for j,e in enumerate(data["queue"]):
        key=data["receipts"][j]
        a,b,c=first[j]
        peer,correct0,_=first[j^1]
        assert e["j"]==j and e["eligible"]==b and bool(key)==bool(c)
        if not c:
            assert not any((e["image"],e["direct"],e["offered"]))
            continue
        stem="v%02d"%j
        file=p/(stem+".json")
        assert key==digest(file)
        s=fetch(file)
        evidence(p,stem,s)
        assert s["setup"]==dict(old=a,twin=peer,settings=sig(setup),j=j,panel=k,question=q)
        raw[j],info=assess(p/(stem+".npz"),s,[rows[j],rows[j^1]],e,correct0)
        t["observed"].append(dict(**tag,case=j,**info,seconds=s["seconds"],receipt=key))
        t["strengths"].append(dict(**tag,case=j,**{"position"+str(n):x for n,x in
                                           enumerate(s["probe"]["strength"])}))
        motor(t,dict(**tag,case=j),s,key)
    empty=dict.fromkeys(next(iter(raw.values())),0) if raw else {}
    for j,e in enumerate(data["queue"]):
        t["cases"].append(dict(**tag,**e,**raw.get(j,empty)))
    assert pairs(data["queue"])==[(r["a"],r["b"]) for r in data["pairs"]]
    for u in data["pairs"]:
        a,b=u["a"],u["b"]
        assert data["queue"][a]["image"]==data["queue"][b]["image"]
        grade=match(raw,a,b)
        both=int(u["swap_a"]==3 and u["swap_b"]==1)
        group=dict(**tag,known=a,needs=b,**grade,from_direct=u["swap_a"],from_need=u["swap_b"],
             switched=both*grade["routed"],file_after=u["prob_a"][3],chat_after=u["prob_b"][1])
        t["pairs"].append(group)
        pairs0.append(group)
    totals={k:sum(r[k] for r in raw.values()) for k in empty}
    t["panels"].append(dict(**tag,assigned=SIZE,**totals,**check(pairs0)))
    return totals,pairs0,digest(finished)


def emit():
    test,stamp=cases()
    t=defaultdict(list)
    for arm in MODELS:
        for seed in (1,2,3):
            base=folder(ROOT,arm,seed)
            if not (base/"settings.json").exists():
                continue
            source=parent(ROOT,arm,seed)/VARIANT/"desk"
            cfg=settings(fetch(source/"settings.json"),stamp)
            assert fetch(base/"settings.json")==cfg
            meta=dict(arm=arm,seed=seed)
            totals={}
            all_pairs=[]
            proof={}
            ready=True
            for k in EXAMS:
                sums=defaultdict(int)
                for q in range(len(ASK)):
                    grade=panel(t,meta,source,base,test[k],k,q,cfg)
                    if not grade:
                        ready=False
                        continue
                    res,pairs0,identity=grade
                    proof[k+str(q)]=identity
                    all_pairs.extend(pairs0)
                    for item,v in res.items():
                        sums[item]+=v
                totals[k]=sums
            if not ready or not (base/"result.json").exists():
                continue
            assert fetch(base/"result.json")==dict(setup=sig(cfg),proofs=proof)
            okay=int(all((x["got"]*10>=9*len(ASK)*SIZE and not x["edits"]+x["stuck"])
                         for x in totals.values()))
            advantage=check(all_pairs)
            passed=okay*advantage["selective"]*advantage["influence"]
            mean=sum(x["known"] for x in totals.values())
            extra=sum(x["waste"] for x in totals.values())
            t["decisions"].append(dict(**meta,**advantage,covered=okay,known=mean,waste=extra,
               passed=passed,forecast=int(advantage["paired"]*2<advantage["matched"]
                                    and extra*2>mean and not passed)))
    print("SELFREAD",len(t["decisions"]),len(t["cases"]),len(t["pairs"]))
    for k,rows in t.items():
        for n in range(0,len(rows),1100):
            report.output("selfread_"+k+"_%02d.csv"%(1+n//1100),rows[n:n+1100])


if __name__=="__main__":
    emit()
