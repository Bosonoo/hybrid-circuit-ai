"""CARGO. Confirm earlier baseline and paired visits from the compact receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from switchplate_counts import changed
from lacquer_counts import verify as verify_prior,UPDATE
from cargo_cases import (MODES,EXTRA,ADD,SCENES,PANELS,TAGS,seal,plan,deck,pin,old)

PRIMARY=("four","early","scatter","crowded")
REVISED=("transfer","revise4","relocate4")
FIELDS=("runs","items","contacts")
SIGNALS=("held","primary","secondary","norm","trace")


def total(runs,items,contacts):
    assert len(runs)==3
    history={r["seed"]:r for r in rows("runs","lacquer")}
    past={(r["seed"],r["mode"],r["panel"],r["j"]):r for r in rows("items","lacquer")
          if r["mode"]in ("normal","balance")}
    score=buckets(items,"seed","mode","panel")
    edges=buckets(contacts,"seed","mode","panel","edge")
    trials=buckets(items,"seed")
    voltages=buckets(contacts,"seed")
    pos=[];report=[];cost=[];panel_pairs=[];accept=[];trades=[]
    schedule=seal()
    for doc in runs:
        i=doc["seed"]
        assert doc["deck"]==schedule and doc["model"]==history[i]["model"]
        assert doc["reference"]==history[i]["exam"]and doc["source"]==history[i]["source"]
        assert pin(trials[i,])==doc["items"]and pin(voltages[i,])==doc["contacts"]
        assert len(trials[i,])==48*len(MODES)*len(SCENES)
        def fetch(m,keys):
            return [v for p in keys for v in score[i,m,p]]
        for m in MODES:
            head=dict(seed=i,mode=m)
            for p in SCENES:
                key=dict(**head,panel=p)
                group=score[i,m,p]
                assert [v["j"]for v in group]==list(range(48,96))
                for r in group:
                    j=r["j"]
                    lines,_=plan(deck()[j],p)
                    assert r["prompt"]==pin(lines[1:])
                    assert r["internal"]==r["tool"]*r["actor"]*r["site"]
                    assert r["both"]==r["internal"]*r["swap"]
                    assert r["whole"]==r["internal"]*r["later"]*(1-r["bad"])
                    if m in ("normal","balance")and p in EXTRA:
                        known=past[i,m,p,j]
                        assert all(r[k]==known[k]for k in (*TAGS,"answer","prompt","before","anchor","after","final"))
                row={k:sum(v[k]for v in group)for k in TAGS}
                row["quartets"]=sum(all(v["whole"]for v in group[j:j+4])for j in range(0,48,4))
                report.append(dict(**key,n=len(group),**row))
                for edge in range(len(lines)-1):
                    act=edges[i,m,p,edge]
                    assert [v["j"]for v in act]==list(range(48,96))
                    assert all(u["receipt"]==v["receipt"]for u,v in zip(group,act))
                    if m in ("normal","balance","source"):assert not any(row["trace"]for row in act)
                    cost.append(dict(**key,edge=edge,**{k:round(sum(z[k]for z in act)/len(act))for k in SIGNALS}))
                ref=score[i,"balance",p]
                for k in ("internal","address","both","later","whole","bad"):
                    panel_pairs.append(dict(**key,test=k,**changed(ref,group,k)))
            for p in ("scatter","crowded","transfer","relocate4"):
                for n in range(5):
                    chunk=[v for v in score[i,m,p]if (v["j"]//4-12)%5==n]
                    pos.append(dict(**head,panel=p,at=n,n=len(chunk),**{k:sum(r[k]for r in chunk)for k in TAGS}))
            for ref in ("normal","balance","source","scramble"):
                for k in ("internal","address","later","whole","both"):
                    trades.append(dict(**head,control=ref,key=k,**changed(fetch(ref,PRIMARY),fetch(m,PRIMARY),k)))
            older=[r for r in report if r["seed"]==i and r["mode"]==m]
            a=[r for r in older if r["panel"]in PANELS]
            b=[r for r in older if r["panel"]in UPDATE]
            x=[r for r in older if r["panel"]in PRIMARY]
            y=[r for r in older if r["panel"]in REVISED]
            def over(g,ref="balance"):
                return sum(r["whole"]for r in fetch(m,g))-sum(r["whole"]for r in fetch(ref,g))
            def lost(g,ref="balance",tags=("internal","later")):
                return max(changed(fetch(ref,g),fetch(m,g),k)["spoils"]for k in tags)
            def bad(g,m):
                return sum(v["bad"]for v in fetch(m,g))
            prior_ok=all(bad(g,m)<=bad(g,"normal")for g in (old.PREVIOUS,*[(p,)for p in old.FRESH]))
            intact=min(v["both"]for v in a)>=40 and sum(v["both"]for v in a)>=648 and lost(PANELS,"normal")<=6
            intact=intact and min(v["whole"]for v in b)>=44 and min(v["both"]for v in b)>=40
            intact=intact and max(lost((p,),"normal",("whole",))for p in UPDATE)<=2 and prior_ok
            regress=max(lost((p,),"balance",("whole",))for p in EXTRA)
            clean=regress<=2 and lost(EXTRA)<=6 and bad(SCENES,m)<=bad(SCENES,"balance")
            low=min(v["whole"]for v in x)
            switch=min(v["both"]for v in x)
            revised=min(v["whole"]for v in y)
            added=over(PRIMARY)
            versus=over(PRIMARY,"scramble")
            gain=min(added,versus)>=24 and low>=32 and switch>=12 and revised>=24
            accept.append(dict(**head,n=192,primary=sum(v["whole"]for v in x),
                joint=sum(v["quartets"]for v in x),read=sum(v["internal"]for v in x),
                direct=sum(v["address"]for v in x),late=sum(v["later"]for v in x),
                low=low,switch=switch,update=revised,gain=added,sham=versus,original=int(intact),
                losses=lost(EXTRA),worst=regress,false=bad(SCENES,m),safe=int(clean),
                improved=int(gain),passed=int(clean and intact and gain)))
    return dict(summary=report,signals=cost,pairs=panel_pairs,position=pos,change=trades,gate=accept)


def verify():
    groups=total(*(list(rows(k,"cargo"))for k in FIELDS))
    for k,v in groups.items():assert list(rows(k,"cargo"))==v,k
    for r in groups["gate"]:
        if r["mode"]in ("balance","register"):print("CARGO",r)


if __name__=="__main__":verify()
