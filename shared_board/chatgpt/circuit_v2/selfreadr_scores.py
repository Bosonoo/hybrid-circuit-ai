"""SELFREADR. Keep all initial decisions, credit contact only on matched cases."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from selfread_scores import (fetch,ROOT,parent,start_result,evidence,assess,
         motor,match,check,digest,cases,sig,pairs,EXAMS,MODELS,VARIANT,SIZE)
from selfreadr_run import WORDS,PRIMARY,settings,folder


def outcome(t,tag,loc,setup,origin,basis):
    path=loc/"result.json"
    if not path.exists():
        return
    d=fetch(path)
    assert d["setup"]==sig(setup)
    assert len(d["probes"])==len(d["queue"])==SIZE
    assert pairs(d["queue"])==[(r["a"],r["b"]) for r in d["pairs"]]
    used={str(j) for y in d["pairs"] for j in (y["a"],y["b"])}
    assert len(used)==len(d["pairs"])*2 and set(d["receipts"])==used
    measured={}
    totals=defaultdict(int)
    for j,(e,p) in enumerate(zip(d["queue"],d["probes"])):
        orig,good,saved=origin[j]
        twin,peer,_=origin[j^1]
        assert sig(p)==e["probe"] and e["old"]==orig and e["twin"]==twin
        assert j==e["j"] and e["eligible"]==good and bool(p)==bool(saved)
        for k in ("direct","offered"):
            r=p.get(k,{})
            assert e[k]==r.get("exact",0)
            if r:
                assert r["exact"]==int(r["answer"]==sig(basis[j]["origin"]) and r["stop"])
        choice=p.get("choice",-1)
        got=good*e["direct"]
        needs=good*(1-e["direct"])*e["offered"]
        queue=dict(trials=1,eligible=good,knows=got,needs=needs,no_route=good-got-needs,
           opening=int(choice==3),waiting=int(choice==2),chat=int(choice==1),
           writing=int(choice==0),no_start=int(choice<0),stayed=got*int(choice==1),
           looked=needs*int(choice==3),unneeded=got*int(choice==3),
           offered=good*e["offered"],potential=good*((choice==1)*e["direct"]+(choice==3)*e["offered"]))
        for k,v in queue.items():
            totals[k]+=int(v)
        t["routes"].append(dict(**tag,case=j,choice=choice,letters=e["pieces"],matched=int(str(j) in used),
           test=e["probe"],image=e["image"],least=p.get("direct",{}).get("least",-1),
           energy=sum(p.get("strength",[]))/12,**queue))
        if str(j) not in used:
            continue
        key=d["receipts"][str(j)]
        stem="v%02d"%j
        assert key==digest(loc/(stem+".json"))
        row=fetch(loc/(stem+".json"))
        evidence(loc,stem,row)
        assert row["setup"]==dict(old=orig,twin=twin,settings=sig(setup),
                               j=j,panel=tag["panel"],question=tag["question"])
        assert row["probe"]==p
        scored,info=assess(loc/(stem+".npz"),row,[basis[j],basis[j^1]],e,peer)
        measured[j]=scored
        t["observed"].append(dict(**tag,case=j,**info,**scored,receipt=key,seconds=row["seconds"]))
        motor(t,dict(**tag,case=j),row,key)
    groups=[]
    for row in d["pairs"]:
        a,b=row["a"],row["b"]
        assert d["queue"][a]["image"]==d["queue"][b]["image"]
        score=match(measured,a,b)
        swapped=int(row["swap_a"]==3 and row["swap_b"]==1)
        result=dict(**tag,known=a,need=b,**score,same=int(d["queue"][a]["pieces"]==d["queue"][b]["pieces"]),
           switched=score["routed"]*swapped,swap_a=row["swap_a"],swap_b=row["swap_b"],
           file_after=row["prob_a"][3],chat_after=row["prob_b"][1])
        groups.append(result)
        t["pairs"].append(result)
    for k in ("got","edits","stuck","help","changed","unknown","kept","strict"):
        totals[k]=sum(r[k] for r in measured.values())
    t["panels"].append(dict(**tag,**totals,**check(groups),source=digest(path)))
    return groups,totals,digest(path)


def emit():
    t=defaultdict(list)
    test,seal=cases()
    for arm in MODELS:
        for i in (1,2,3):
            root=folder(ROOT,arm,i)
            if not (root/"settings.json").exists():
                continue
            src=parent(ROOT,arm,i)/VARIANT/"desk"
            setup=settings(fetch(src/"settings.json"),seal)
            assert setup==fetch(root/"settings.json")
            meta=dict(arm=arm,seed=i)
            proof={}
            groups=defaultdict(list)
            totals=defaultdict(lambda:defaultdict(int))
            for panel in EXAMS:
                start=[start_result(src/panel,r) for r in test[panel]]
                for q in range(len(WORDS)):
                    c="primary" if q<PRIMARY else "practice"
                    tag=dict(**meta,panel=panel,question=q,deck=c)
                    key=panel+str(q)
                    score=outcome(t,tag,root/key,setup,start,test[panel])
                    if score is None:
                        continue
                    added,n,proof[key]=score
                    groups[c].extend(added)
                    totals[c,panel]["pairs"]+=len(added)
                    for k,v in n.items():
                        totals[c,panel][k]+=v
            if not (root/"result.json").exists():
                continue
            assert len(proof)==len(WORDS)*len(EXAMS)
            assert fetch(root/"result.json")==dict(setup=sig(setup),proofs=proof)
            for c in ("primary","practice"):
                results=check(groups[c])
                panels=[totals[c,p] for p in EXAMS]
                ok=int(all(r["pairs"] and r["got"]*10>=18*r["pairs"]
                             and r["edits"]+r["stuck"]==0 for r in panels))
                equal=[x for x in groups[c] if x["same"]]
                combined={k:sum(g[k] for g in panels) for k in panels[0] if k!="pairs"}
                assert sum(q["pairs"] for q in panels)==results["matched"]
                t["decisions"].append(dict(**meta,deck=c,**combined,**results,length=len(equal),
                     same_pair=sum(x["paired"] for x in equal),same_swap=sum(x["switched"] for x in equal),
                     coverage=ok,passed=ok*results["selective"]*results["influence"]*int(c=="primary"),
                     forecast=int(c=="primary" and results["matched"]>=12 and max(results["paired"],
                                results["switched"])*2<results["matched"])))
    print("SELFREADR",len(t["decisions"]),len(t["routes"]),len(t["pairs"]))
    for k,rows in t.items():
        for j in range(0,len(rows),960):
            report.output("selfreadr_"+k+"_%02d.csv"%(1+j//960),rows[j:j+960])


if __name__=="__main__":
    emit()
