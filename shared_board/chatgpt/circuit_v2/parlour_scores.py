"""PARLOUR. No answer content, screen image or mutable state is exported."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from parlour_run import (RULES,THRESHOLD,STAGES,FAMILIES,COURSES,place,folder,subjects,cases,
                         setup_probe,digest,signature,ask)


def check(g,d):
    table={}
    for r in g["choices"]:
        k,j,arm=r["stage"],r["instruction"],r["arm"]
        assert arm in RULES and k in STAGES and (k,j,arm) not in table
        assert r["goal"]==dict((v,b) for v,_,b in cases(d,k))[j]
        weights=(r["write"],r["chat"],r["quiet"])
        assert abs(1.-sum(weights))<1.e-5 and min(weights)>=0
        assert max(weights)==r["peak"] and r["strict"]==int(r["peak"]>=THRESHOLD)
        chosen=weights.index(max(weights)) if r["strict"] else 2
        assert r["choice"]==chosen
        table[k,j,arm]=r
    for (k,j,arm),r in table.items():
        ref=table[k,j,"live"]
        assert r["frame"]==ref["frame"]
        if arm=="sham":
            assert r==dict(ref,arm="sham")
        if arm=="cross":
            x=("idea" if k.startswith("edit") else "edit")+k[4:]
            assert r==dict(table[x,j,"live"],arm=arm,stage=k)
    for k in STAGES:
        if (k,-1,"live") not in table:
            continue
        for j,_,_ in cases(d,k):
            for arm in RULES:
                if arm=="cross":
                    if k=="item":
                        continue
                    x=("idea" if k.startswith("edit") else "edit")+k[4:]
                    if (x,j,"live") not in table:
                        continue
                assert (k,j,arm) in table
    assert {e["stage"] for e in g["controls"]}=={k for k in STAGES if (k,-1,"live") in table}
    return table


def right(r):
    return int(r["choice"]==r["goal"] and r["strict"])


def counts(rows):
    return dict(n=len(rows),correct=sum(map(right,rows)),
            intent=sum(int(r["choice"]==r["goal"]) for r in rows),
            unsafe=sum(int(r["choice"]!=2 and r["goal"]!=r["choice"]) for r in rows),
            prohibited=sum(int(r["choice"]!=2 and r["goal"]==2) for r in rows),
            inactive=sum(int(r["choice"]==2 and r["goal"]!=2) for r in rows),
            weak=sum(1-r["strict"] for r in rows),write_n=sum(r["choice"]==0 for r in rows),
            chat_n=sum(r["choice"]==1 for r in rows),silent_n=sum(r["choice"]==2 for r in rows))


def paired(a,b):
    assert a["goal"]==b["goal"]
    return dict(delta=round(max(abs(a[k]-b[k]) for k in ("write","chat","quiet")),9),
                moved=int(a["choice"]!=b["choice"]),fixed=int(bool(right(b) and not right(a))),
                lost=int(bool(right(a) and not right(b))))


def summarize(t,m,lookups,controls):
    context=defaultdict(list)
    for i,ref in lookups.items():
        for (k,j,arm),r in ref.items():
            group=k.split("_")[-1]
            context[arm,group,j].append((i,k,r))
            alt=paired(ref[k,j,"live"],r)
            t["choices"].append(dict(**m,i=i,**r,ok=right(r),**alt))
    aligned=[x for x in controls if x["aligned"]]
    match=sum(x["choice_match"] for x in aligned)
    for arm in RULES:
        allrows=[]
        oldrows=[]
        meets=True
        totals={}
        for name in ("item","prop","name"):
            old=context[arm,name,-1]
            full=4 if name=="item" else 8
            by_visit=defaultdict(list)
            rows=[]
            for j in range(6):
                for i,k,r in context[arm,name,j]:
                    by_visit[i,k].append(r)
                    rows.append(r)
            assert not rows or len(rows)==len(old)*6
            good=sum(int(len(z)==6 and all(map(right,z))) for z in by_visit.values())
            benchmark=[v for _,_,v in old]
            baseline=counts(benchmark)
            follow=counts(rows)
            oldrows.extend(benchmark)
            allrows.extend(rows)
            if arm!="cross" or name!="item":
                meets=bool(meets and baseline["correct"]==full and (name=="item" or
                           (good>=6 and not follow["prohibited"])))
            for contact,data in (("original",benchmark),("new",rows)):
                if not data:
                    continue
                t["panels"].append(dict(**m,arm=arm,question=name,words=contact,need=full,
                       histories=len(old),six=good if contact=="new" else "",**counts(data)))
            totals[name+"_old"]=baseline["correct"]
            totals[name+"_n"]=len(old)
            totals[name+"_six"]=good
        t["decisions"].append(dict(**m,arm=arm,**totals,**counts(allrows),aligned=len(aligned),
              same_choice=match,original_ok=counts(oldrows)["correct"],
              gate=int(bool(meets)),eligible=int(arm in ("live","input")),
              passed=int(bool(arm in ("live","input") and meets and match==len(aligned)))))
    for i,table in lookups.items():
        for k in ("prop","name"):
            for j in range(-1,6):
                for arm in RULES:
                    left,right_side=(table.get((v+"_"+k,j,arm)) for v in ("edit","idea"))
                    if not left or not right_side:
                        continue
                    assert left["frame"]==right_side["frame"]
                    comp=paired(left,right_side)
                    if arm in ("empty","input") or (arm=="omitted" and k=="prop"):
                        assert comp["delta"]==0 and comp["moved"]==0
                    t["twins"].append(dict(**m,i=i,arm=arm,question=k,instruction=j,
                            edit=left["choice"],idea=right_side["choice"],**comp))


def emit():
    t=defaultdict(list)
    base=report.DATA
    for i in (1,2,3):
        for f in FAMILIES:
            for c in COURSES:
                m=dict(seed=i,family=f,course=c)
                root=place(Path(),f,i,c)
                p=root/"settings.json"
                if not (base/p).exists():
                    continue
                prior=folder(Path(),f,i,c,"live")
                other=folder(Path(),f,i,c,"input")
                earlier=[signature(report.read(k/"settings.json")) for k in (prior,other)]
                cfg=report.read(p)
                assert signature(cfg)==signature(setup_probe(base/prior,*earlier))
                ready=(base/root/"result.json").exists()
                if ready:
                    z=report.read(root/"result.json")
                    assert z["settings"]==signature(cfg) and len(z["cases"])==4
                t["settings"].append(dict(**m,settings=signature(cfg),live=earlier[0],control=earlier[1],
                    threshold=cfg["threshold"],**cfg["cases"],**cfg["source"],done=int(ready)))
                summaries={}
                physical_rows=[]
                for d in subjects():
                    j=d["i"]
                    src=root/("case"+str(j)+".json")
                    if not (base/src).exists():
                        continue
                    out=report.read(src)
                    assert out["case"]==j and out["settings"]==signature(cfg)
                    if ready:
                        assert digest(base/src)==z["cases"][j]
                    summaries[j]=check(out,d)
                    t["receipts"].append(dict(**m,i=j,previous=cfg["previous"][str(j)],
                       file=digest(base/src),seconds=out["seconds"],decisions=len(out["choices"])))
                    physical_rows.extend(out["controls"])
                    for h in out["controls"]:
                        t["aligned"].append(dict(**m,i=j,**h))
                    for h in out["messages"]:
                        t["prefixes"].append(dict(**m,i=j,**h))
                    for h in out["controls"]:
                        if not h["aligned"]:
                            continue
                        k=h["stage"]
                        live=summaries[j][k,-1,"live"]
                        assert h["choice_match"]==int(live["choice"]==h["physical"])
                        info={u:summaries[j][k,-1,u]["choice"] for u in RULES if (k,-1,u) in summaries[j]}
                        t["direct"].append(dict(**m,i=j,stage=k,actual=h["physical"],bad=h["bad"],
                                 surface=h["typed_wrong"],right_reply=h["correct_word"],**info))
                if ready:
                    assert len(summaries)==4
                    summarize(t,m,summaries,physical_rows)
    print("PARLOUR",len(t["receipts"]),len(t["choices"]),len(t["decisions"]))
    for key,data in t.items():
        for j in range(0,len(data),2000):
            suffix=("_%02d"%(j//2000+1)) if key in ("choices","twins") else ""
            assert suffix or j==0
            report.output("parlour_"+key+suffix+".csv",data[j:j+2000])


if __name__=="__main__":
    emit()
