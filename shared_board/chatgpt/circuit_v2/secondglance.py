"""SECONDGLANCE. Reconstruct frozen checking choices. Public CSVs and Python only."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import product
from math import fsum,isfinite
import csv
import sys
import io

ROOT=Path(__file__).resolve().parent/"metrics"
SIGNALS=("printed","permit","peak","gap","stop","collision","entropy")
STORY=("next","more")
TRIALS=tuple(product(("return","single"),range(12),range(2),(*STORY,"job","object")))
ARMS=("own","copy","other_memory","other_prob","both","other_request","other_vote",
      "lowest_peak","lowest_match","deny","force")


def rows(root,key):
    for p in sorted(root.glob(key+"_*.csv")):
        with p.open(newline="",encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)


def subject(row):
    return row["writer"],int(row["seed"]),row["course"]


def case(r):
    return r["panel"],int(r["j"]),int(r["draw"]),r.get("question",r.get("kind"))


def opposite(k):
    return k[0],k[1],1-k[2],k[3]


def subset(root,key,ready,new=False):
    for r in rows(root,key):
        if subject(r) not in ready or r.get("panel","return") not in ("return","single"):
            continue
        if new and r["test"]!="new":
            continue
        assert int(r["replayed" if new else "restored"])
        yield r


def collect(root,new):
    tag="storyglassr_" if new else "storyglass_"
    ready={subject(r) for r in rows(root,tag+("outcomes" if new else "paired"))
           if int(r["replayed" if new else "restored"])}
    weights={}
    for r in subset(root,"storyglass_coefficients",ready):
        if r["contact"]=="choose":
            assert int(r["width"])==16 and subject(r) not in weights
            weights[subject(r)]=[float(r["w%02d"%j]) for j in range(16)]
    assert set(weights)==ready
    facts={a:{} for a in ready}
    for r in subset(root,tag+"evidence",ready,new):
        k=case(r)
        t=facts[subject(r)]
        assert k not in t and int(r["held"])==1
        t[k]=dict(x=[float(r[w]) for w in SIGNALS],match=float(r["match"]),
             opposite=float(r["opposite"]),answers={},levels={},legible=int(r["legible"]),
             peer=int(r["other_paper"]),distinct=int(r["distinct"]),long=int(r["long"]),
             valid=int(r["valid"]))
    for r in subset(root,tag+"answers",ready,new):
        item=facts[subject(r)][case(r)]["answers"]
        name=r["mode" if new else "method"]
        assert name not in item
        item[name]={k:int(r[k]) for k in ("hit","other","name","mentioned","fresh")}
        item[name]["proof"]=r["reply"]
    for r in subset(root,tag+("trials" if new else "choices"),ready,new):
        item=facts[subject(r)][case(r)]
        name=r["rule"]
        if name in ("choose","exchange","all","never","request","raw"):
            assert name not in item["levels"]
            item["levels"][name]=float(r["current" if new else "level"])
            if name=="choose":
                item["score"]={k:int(r[k]) for k in ("go","hit","repaired","spoiled","strict","value10")}
                item["proof"]=r["reply"]
    for a in sorted(facts):
        assert set(facts[a])==set(TRIALS)
        yield a,weights[a],facts[a]


def drive(w,x,y):
    assert len(x)==7 and len(w)==16
    value=fsum(a*b for a,b in zip(w,(*x,y,*(v*y for v in x),1.),strict=True))
    assert isfinite(value)
    return value


def perturb(w,a,b):
    x,u=a["x"],b["x"]
    assert x[:2]==u[:2]  # identical visible question and reader
    assert abs(drive(w,x,a["match"])-a["levels"].get("raw",a["levels"]["choose"]))<1e-9
    assert abs(drive(w,x,a["opposite"])-a["levels"]["exchange"])<1e-9
    veto=a["levels"].get("request",float("inf"))
    assert veto==b["levels"].get("request",float("inf"))
    def go(v,y):
        return int(min(drive(w,v,y),veto)>0.)
    confidence=x[:2]+u[2:]
    own=go(x,a["match"])
    choices=dict(own=own,copy=go(x.copy(),a["match"]),
        other_memory=go(x,a["opposite"]),other_prob=go(confidence,a["match"]),
        both=go(confidence,a["opposite"]),other_request=go(u[:2]+x[2:],a["match"]),
        other_vote=go(u,b["match"]),deny=0,force=1)
    assert choices["copy"]==own==choices["other_request"]
    assert choices["other_vote"]==b["score"]["go"]
    assert abs(min(drive(w,x,a["match"]),veto)-a["levels"]["choose"])<1e-9
    assert own==a["score"]["go"] and a["answers"]["none"]==a["answers"]["blank"]
    assert a["proof"]==a["answers"]["paper" if own else "none"]["proof"]
    return choices


def effect(row,go):
    saved=row["answers"]
    chosen=saved["paper" if go else "none"]
    hit=chosen["hit"]
    now=hit-saved["none"]["hit"]
    strict=int(bool(now>0 and row["distinct"] and row["legible"] and row["peer"]
              and saved["rival"]["other"] and not saved["blank"]["hit"]))
    return dict(go=go,hit=hit,repaired=int(now>0),spoiled=int(now<0),
               strict=strict,value10=10*hit-go)


def selections(w,table):
    plan={k:perturb(w,r,table[opposite(k)]) for k,r in table.items()}
    buckets=defaultdict(list)
    for k,r in table.items():
        assert effect(r,plan[k]["own"])==r["score"]
        buckets[k[0],k[3]].append(k)
    for group in buckets.values():
        assert len(group)==24
        n=sum(plan[k]["own"] for k in group)
        for arm,val in (("lowest_peak",lambda r:r["x"][2]),("lowest_match",lambda r:r["match"])):
            chosen=sorted(group,key=lambda k:(val(table[k]),k[1],k[2]))[:n]
            for k in group:
                plan[k][arm]=int(k in chosen)
    assert all(set(z)==set(ARMS) for z in plan.values())
    return plan


def tail(gaps):
    assert len(gaps)==12
    bins=Counter({0:1})
    for q in gaps:
        values=Counter()
        for prior,total in bins.items():
            values[prior+q]+=total
            values[prior-q]+=total
        bins=values
    observed=sum(gaps)
    return sum(n for x,n in bins.items() if x>=observed)


def compare(table,plan,keep,arm):
    counts=Counter()
    gaps=[0]*12
    for k in keep:
        r=table[k]
        source=r["score"]
        choice=effect(r,plan[k][arm])
        counts.update(choice)
        counts["n"]+=1
        counts["disagree"]+=int(source["go"]!=choice["go"])
        counts["loss"]+=int(source["hit"]>choice["hit"])
        counts["gain"]+=int(source["hit"]<choice["hit"])
        counts["net"]+=choice["repaired"]-choice["spoiled"]
        counts["long_strict"]+=r["long"]*choice["strict"]
        counts["wrong_other"]+=r["answers"]["none"]["other"]
        counts["wrong_other_fixed"]+=r["answers"]["none"]["other"]*choice["repaired"]
        counts["risk"]+=1-r["answers"]["none"]["hit"]
        counts["wrong_seen"]+=(1-r["answers"]["none"]["hit"])*choice["go"]
        gaps[k[1]]+=source["hit"]-choice["hit"]
    summary={k:counts[k] for k in ("n","go","hit","repaired","spoiled","net","strict","long_strict",
             "value10","disagree","loss","gain","risk","wrong_seen","wrong_other","wrong_other_fixed")}
    assert sum(gaps)==counts["loss"]-counts["gain"]
    return summary,gaps


def examine(root=ROOT):
    for new in (False,True):
        for (a,i,c),w,table in collect(root,new):
            fit=dict(writer=a,seed=i,course=c,exam="new" if new else "ordinary")
            plan=selections(w,table)
            for name in ("plain","high","job","object"):
                keep=[k for k in TRIALS if (k[3] in STORY and (name=="plain" or
                      (name=="high" and table[k]["x"][2]>=.8))) or k[3]==name]
                for arm in ARMS:
                    out,gaps=compare(table,plan,keep,arm)
                    primary=name=="plain" and arm in ("other_memory","other_prob")
                    extreme=tail(gaps) if primary else None
                    passed=int(out["disagree"]>=4 and sum(gaps)>=4 and 40*extreme<=4096) if primary else None
                    yield dict(**fit,part=name,arm=arm,**out,delta=sum(gaps),extreme=extreme,
                               flips=4096 if primary else None,passed=passed,
                               **{"group_%02d"%j:v for j,v in enumerate(gaps)})


def public(build=False):
    result=list(examine())
    assert result
    dst=ROOT/"secondglance.csv"
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(result[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    text=out.getvalue()
    if build and (not dst.exists() or dst.read_text(encoding="utf8")!=text):
        dst.write_text(text,encoding="utf8",newline="\n")
    assert dst.read_text(encoding="utf8")==text
    for r in result:
        if r["part"]=="plain" and r["arm"] in ("own","other_memory","other_prob","lowest_peak","lowest_match"):
            print(*(r[k] for k in ("writer","seed","course","exam","arm","go","hit","strict","disagree","delta","extreme")))
    return len(result)


if __name__=="__main__":
    assert not sys.flags.optimize
    print(public("--build" in sys.argv))
