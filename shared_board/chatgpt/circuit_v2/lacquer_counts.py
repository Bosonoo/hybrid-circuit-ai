"""LACQUER. Audit every restored contact against printed decisions and state receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lacquer_cases import pin,PANELS,UPDATE as EARLIER,PREVIOUS,FRESH,EXTRA,MODES,TAGS,deck,plan,seal
from loom_counts import buckets,rows
from switchplate_counts import changed

UPDATE=(*EARLIER,*FRESH)
KEYS=("support","primary","retained","first","proposed","secondary","second","inhibit","hold","familiar")
FIELDS=("runs","items","contacts")
MATCH=tuple((k,"chain")for k in MODES if k!="chain")


def total(runs,items,contacts):
    old={v["seed"]:v for v in rows("runs","placardr")}
    prior={(v["seed"],v["panel"],v["j"]):v for v in rows("items","placardr")if v["mode"]=="knee"and v["panel"]in PANELS}
    earlier_cases={(x["seed"],x["panel"],x["mode"],x["j"]):x for x in rows("items","laminate")if x["mode"]in ("joint","normal")}
    signals=buckets(contacts,"seed")
    data=buckets(items,"seed")
    assert len(runs)==len(signals)==len(data)>0
    schedule=seal()
    series=[];choices=[];effects=[];diff=[];status=[]
    for h in runs:
        i=h["seed"];base=old[i]
        assert h["reference"]==base["exam"]and h["model"]==base["model"]and h["deck"]==schedule
        assert pin(data[i,])==h["items"]and pin(signals[i,])==h["contacts"]
        assert len(data[i,])==1200*len(MODES)
        score=buckets(data[i,],"mode","panel")
        trace=buckets(signals[i,],"mode","panel","edge")
        ready={}
        for m in MODES:
            prefix=dict(seed=i,mode=m)
            assert sum(len(g)for k,g in trace.items()if k[0]==m)==sum(48*(len(plan(deck()[48],p)[0])-1)for p in EXTRA)
            for p in EXTRA:
                g=score[m,p];ref=score["normal",p]
                header=dict(**prefix,panel=p)
                assert [v["j"]for v in g]==list(range(48,96))
                for v in g:
                    j=v["j"]
                    cues,_=plan(deck()[j],p)
                    assert v["prompt"]==pin(cues[1:])
                    assert all(v[k]in (0,1)for k in TAGS)
                    assert v["internal"]==v["tool"]*v["actor"]*v["site"]
                    assert v["whole"]==v["internal"]*v["later"]*(1-v["bad"])and v["both"]==v["internal"]*v["swap"]
                    if m in ("joint","normal")and p in PREVIOUS:
                        original=earlier_cases[i,p,m,j]
                        assert all(original[k]==v[k]for k in ("before","anchor","after","final","prompt","answer",*TAGS))
                    if m=="normal"and p in PANELS:
                        known=prior[i,p,j]
                        assert all(known[k]==v[k]for k in ("before","anchor","after","final","prompt","answer","internal","whole","swap","later"))
                for n in range(len(cues)-1):
                    group=trace[m,p,n]
                    assert [v["j"]for v in group]==list(range(48,96))
                    assert all(u["receipt"]==v["receipt"]and 0<=u["retained"]<=u["primary"]+2 and
                               0<=u["secondary"]<=u["proposed"]+2 for u,v in zip(group,g,strict=True))
                    choices.append(dict(**header,edge=n,**{k:round(sum(x[k]for x in group)/48)for k in KEYS}))
                for k in ("whole","internal","both","address","later","bad"):
                    diff.append(dict(**header,key=k,**changed(ref,g,k)))
                series.append(dict(**header,n=len(g),**{k:sum(v[k]for v in g)for k in TAGS}))
            def ordered(mode,keys):return [v for p in keys for v in score[mode,p]]
            g=ordered(m,PANELS);all0=ordered(m,EXTRA);ref=ordered("normal",PANELS)
            regular=changed(ref,g,"internal")
            more=changed(ref,g,"later")
            safe=all(sum(v["bad"]for v in ordered(m,u))<=sum(v["bad"]for v in ordered("normal",u))
                     for u in (PREVIOUS,*[(p,)for p in FRESH]))
            rows0=[v for v in series if v["seed"]==i and v["mode"]==m]
            core=[v for v in rows0 if v["panel"]in PANELS]
            new=[v for v in rows0 if v["panel"]in UPDATE]
            n=sum(v["both"]for v in core)
            low=min(v["both"]for v in core)
            seen=min(v["whole"]for v in new)
            alters=min(v["both"]for v in new)
            lost=max(changed(score["normal",p],score[m,p],"whole")["spoils"]for p in UPDATE)
            old_seen=min(v["whole"]for v in new if v["panel"]in EARLIER)
            additions=sum(v["whole"]for v in new if v["panel"]in FRESH)
            passed=int(safe and n>=648 and low>=40 and max(regular["spoils"],more["spoils"])<=6 and
                       seen>=44 and alters>=40 and lost<=2)
            ready[m]=dict(**prefix,**regular,joint=n,lowest=low,late_loss=more["spoils"],fresh=seen,
                          changed=alters,lost=lost,wrong=sum(v["bad"]for v in all0),safe=int(safe),
                          complete=sum(v["whole"]for v in all0),held=additions,old_min=old_seen,passed=passed)
            status.append(ready[m])
        for l,r in MATCH:
            z=changed(ordered(l,UPDATE),ordered(r,UPDATE),"whole")
            limit=max(changed(score[l,p],score[r,p],"whole")["spoils"]for p in UPDATE)
            earlier=max(changed(ordered(l,PANELS),ordered(r,PANELS),k)["spoils"]for k in ("internal","later"))
            effects.append(dict(seed=i,control=l,mode=r,**z,old_loss=earlier,new_loss=limit,
                            passed=int(z["after"]-z["before"]>=12 and (l!="joint"or earlier<=6)and ready[r]["passed"])))
    return dict(writes=choices,summary=series,changes=diff,contrasts=effects,gate=status)


def verify():
    data=total(*(list(rows(k,"lacquer"))for k in FIELDS))
    for k,g in data.items():assert list(rows(k,"lacquer"))==g,k
    for r in data["gate"]:print("LACQUER",r)


if __name__=="__main__":verify()
