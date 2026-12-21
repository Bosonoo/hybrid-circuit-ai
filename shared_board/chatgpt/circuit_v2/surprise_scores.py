"""SURPRISE. Independent recount from frozen responses, no policy outputs changed."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from surprise_cases import OBJECTS
from surprise_run import (config,plan,folder,sig,read,digest,THRESHOLD,LIMIT,SIZE,
                          VARIANTS,DECODERS,grade,MODELS,ARMS,LOCK)
ROOT=report.DATA


def score(r,mode,v):
    codes=v["menu"]
    ok=int(v["observed"] and v["initial"]==0)
    assert v["identical"]==1
    if v["initial"]!=-1:
        assert len(codes)==4 and min(codes)>=0 and abs(sum(codes)-1)<1e-5
        assert v["initial"]==(codes.index(max(codes)) if max(codes)>=THRESHOLD else 2)
    assert (mode=="cancel" or v["initial"]<0)==("first_scores" not in v)
    results={}
    for addr in DECODERS:
        d=v.get(addr)
        results[addr]=int(bool(ok and d and d["exact"] and
                          (mode=="open" or (mode=="named" and d["item"]==r["asked"]))))
    pair=results["sample0"]*results["sample1"]
    unique=int(bool(pair and v["sample0"]["item"]!=v["sample1"]["item"]))
    greedy=v.get("greedy",{})
    return dict(observed=int(v["observed"]),route=v["initial"],can_write=ok,
           both=pair,distinct=unique,**results,found=greedy.get("item",-1),
           unusual=ok*greedy.get("other",0),hero=ok*greedy.get("name",0),
           pattern=ok*greedy.get("prefix",0),valid=ok*greedy.get("exact",0),
           incomplete=int(bool(ok and greedy and not greedy["ended"])))


def counts(rows):
    sums={k:sum(r[k] for r in rows) for k in ("can_write","observed","both","distinct",
          *DECODERS,"unusual","hero","pattern","valid","incomplete")}
    choices={k:sum(r["route"]==t for r in rows)
             for t,k in enumerate(("write","chat","wait","files"))}
    counts={"item"+str(j):sum(r["found"]==j and r["greedy"] for r in rows)
            for j in range(len(OBJECTS))}
    assert sum(counts.values())==sums["greedy"]
    assert sums["distinct"]<=sums["both"]
    return dict(n=len(rows),**choices,**sums,**counts,
                recognised=sum(x>0 for x in counts.values()),unknown=len(rows)-sum(choices.values()))


def decision(o,n,c):
    clear=int(c["wait"]==c["observed"]==SIZE)
    qualified=int(o["greedy"]>=12 and n["greedy"]>=12 and
             o["recognised"]>=3 and o["distinct"]>=8 and clear)
    return dict(opened=o["greedy"],named=n["greedy"],difference=o["greedy"]-n["greedy"],
               distinct=o["distinct"],variety=o["recognised"],quiet=clear,
               unwanted=c["write"],passed=qualified)


def one(t,deck,a,i,l):
    loc=folder(ROOT,a,i,l)
    if not (loc/"settings.json").is_file():
        return
    cfg=report.read((loc/"settings.json").relative_to(ROOT))
    assert cfg==config(ROOT,a,i,l)
    tag=dict(arm=a,seed=i,lesson=l)
    evidence={}
    boards=defaultdict(list)
    for j,r in enumerate(deck):
        p=loc/("case%02d.json"%j)
        if not p.is_file():
            continue
        log=report.read(p.relative_to(ROOT))
        evidence[p.name]=digest(p)
        assert log["j"]==j and log["settings"]==sig(cfg) and log["case"]==sig(r)
        answers=read(p.with_suffix(".private"))
        assert digest(p.with_suffix(".private"))==log["reply"]
        assert len({z["image"] for z in log["visits"].values()})==3
        checked=set()
        for mode in VARIANTS:
            v=log["visits"][mode]
            ident=dict(**tag,case=j,form=r["form"],view=mode,
                       asked=r["asked"] if mode=="named" else -1)
            if mode!="cancel" and v["initial"]>=0:
                for dec in DECODERS:
                    label=mode+"_"+dec
                    checked.add(label)
                    answer=answers[label]
                    row=v[dec]
                    assert 1<=row["used"]<=LIMIT and (row["ended"] or row["used"]==LIMIT)
                    assert row==dict(used=row["used"],**grade(r["hero"],answer,row["ended"]))
                    t["words"].append(dict(**ident,decoder=dec,**{k:d for k,d in row.items()
                         if k!="answer"}))
            result=score(r,mode,v)
            boards[mode].append(result)
            t["proposals"].append(dict(**ident,**result,receipt=evidence[p.name]))
        assert set(answers)==checked
    final=loc/"result.json"
    if len(evidence)<SIZE or not final.exists():
        return
    assert report.read(final.relative_to(ROOT))==dict(settings=sig(cfg),proof=evidence)
    summary={k:counts(boards[k]) for k in VARIANTS}
    for k in VARIANTS:
        t["totals"].append(dict(**tag,view=k,**summary[k]))
    t["decisions"].append(dict(**tag,**decision(*(summary[k] for k in VARIANTS)),
                              receipt=digest(final),seal=LOCK))


def emit():
    if not any(ROOT.glob("v2surprise*/paper/settings.json")):
        print("SURPRISE pending")
        return
    deck=plan(ROOT)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            for l in ARMS:
                one(t,deck,a,i,l)
    print("SURPRISE",len(t["words"]),len(t["decisions"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1500):
            report.output("surprise_"+k+"_%02d.csv"%(1+j//1500),rows[j:j+1500])


if __name__=="__main__":
    emit()
