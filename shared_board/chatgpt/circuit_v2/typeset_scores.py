"""Recount typed visits against the direct-reader outputs. No prose exports."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from desk_words import development
from book_exam import normal
import report


def collect(folder):
    rec=report.read(folder/"result.json")
    seed=rec["seed"]
    assert 1<=seed<=3 and not rec["os_input"] and rec["updates"]==0
    assert rec["kind"]=="draftwide" and rec["count"]==24454980
    assert rec["base"]==0 and rec["n"] in (8,64)
    n=rec["n"]
    group=rec["group"]
    assert group in ("echo","resume")
    direct=report.read(Path("v2workspacepaper")/f"draftwide{seed}_exam.json")
    inherited=report.read(Path(f"v2halo{seed}")/"halo.json")
    assert inherited["sha256"]==rec["legacy"] and direct["sha256"]==rec["lexical"]
    ref=next(v for v,k in zip(direct["details"],direct["scores"],strict=True)
             if k["task"]==group and k["history"]=="own")
    aims=[v for k,i,v in development() if k==group]
    cases=defaultdict(dict)
    progress=rec["restore"]
    for row in rec["rows"]:
        k,j,t=row["mode"],row["case"],row["turn"]
        assert row["group"]==group and k in ("clean","swap","delay","wrong","missing","drop","cut",
               "lag2","lag8","lag16","wrongletter","persistent")
        assert 0<=j<n and (j,t) not in cases[k]
        origin=(j-1)%n if k=="swap" else j
        assert origin==row["source"] and re.fullmatch("[0-9a-f]{64}",row["actions"])
        given=ref[origin]
        target=given if t+1==len(aims[origin])//2 else given["actual"][t]
        assert row["direct"]==target["text"] and row["stopped"]==(target["reason"]=="end")
        assert row["raw"]>=row["applied"]>=row["missing"]>=0
        value=row["output"]
        assert row["applied"]-row["missing"]==len(value)
        assert row["finished"]==(row["end"] and not (row["fault"] or row["held"] or row["blocked"]))
        assert row["precise"]==(row["finished"] and row["stopped"] and value==target["text"])
        assert row["response"]==(row["finished"] and normal(value)==normal(aims[origin][2*t+1][1]))
        assert 0<row["ticks"]<=260
        cases[k][j,t]=row
    rows=[]
    for mode,deck in cases.items():
        turns=1 if mode in ("wrong","missing","cut") else len(aims[0])//2
        assert set(deck)=={(k,t) for k in range(n) for t in range(turns)}
        def total(key):
            return sum(v.get(key,0) for v in deck.values())
        def all_steps(j,key):
            return all(deck[j,t][key] for t in range(turns))
        matched=sum(all_steps(j,"precise") for j in range(n))
        right=sum(all_steps(j,"finished") and deck[j,turns-1]["response"] for j in range(n))
        silent=sum(not any(deck[j,t]["discrete"] for t in range(turns)) for j in range(n))
        ident=sum(all(deck[j,t]["output"]==cases["clean"][j,t]["output"] for t in range(turns))
                  for j in range(n)) if "clean" in cases else None
        success=not any(total(k) for k in ("held","invalid","blocked","other","prohibited"))
        if mode in ("wrong","missing","cut"):
            success=success and silent==n
        elif mode=="persistent":
            success=success and total("applied")==2*n and total("missing")==2*n and total("fault")==n
        elif mode=="wrongletter":
            success=success and total("applied")==n and total("fault")==n
        else:
            success=success and matched==n and total("read")==n*turns
        rows.append(dict(run=folder.name,seed=seed,group=group,revision=int(rec.get("retry",False)),mode=mode,
                   n=n,turns=n*turns,read=total("read"),ended=total("end"),exact_visits=matched,
                   right_last=right,raw=total("raw"),applied=total("applied"),missing=total("missing"),
                   feedback=total("confirm"),retry=total("retry"),faults=total("fault"),silent=silent,
                   blocked=total("blocked"),held=total("held"),other=total("other"),same_as_clean=ident,
                   mechanical_pass=success))
    if "clean" in cases:
        assert progress["replayed"]==10*n and progress["gap"]<=1.e-6
    settings=dict(run=folder.name,seed=seed,group=group,n=n,weights=rec["count"],
                  legacy=rec["legacy"],lexical=rec["lexical"],loading=rec["loading"],
                  seconds=rec["seconds"],os_input=False,**progress)
    return settings,rows


def emit():
    runs=[]
    items=[]
    for p in sorted(report.DATA.glob("v2typeset*/result.json")):
        if not re.fullmatch("v2typeset(?:b|echo|plan|r|rfull|rplan)[123]",p.parent.name):
            continue
        setup,values=collect(Path(p.parent.name))
        runs.append(setup)
        items.extend(values)
    if runs:
        report.output("typeset_runs.csv",runs)
        report.output("typeset.csv",items)
    print("verified",len(runs),"typing runs",len(items),"conditions")


if __name__=="__main__":
    emit()
